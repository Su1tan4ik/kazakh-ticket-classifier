#!/usr/bin/env python3
"""
run_experiments.py - honest before/after comparison for Kazakh ticket classification.

Conditions (see the protocol document, Section 8)
    OLD the frozen original model (--before-model), the exact "before" you reported
    B0  old word TF-IDF retrained on the given synthetic train, selected on synthetic validation
    B1  old word TF-IDF, synthetic train, selected by CV on real dev
    E1  new cleaned word+char TF-IDF, synthetic train, CV on real dev
    E2  old word TF-IDF, synthetic + real dev, CV on real dev
    E3  new word+char TF-IDF, synthetic + real dev, CV on real dev       ("after")
    E4  new word+char TF-IDF, real dev only, CV on real dev

Development mode (default) - selection + diagnostics, NO test sets are read:
    python run_experiments.py --synth-train data/synth_train.csv \
        --synth-val data/synth_val.csv --real-dev data/real/real_dev.csv \
        --outdir results/dev --probe "Тапсырысым қайда?"

Final mode - run ONCE after all decisions are frozen:
    python run_experiments.py ...same args... --final \
        --synth-test data/synth_test.csv --real-test data/real/real_test.csv \
        --external mangi=data/mangi_verified.csv \
        --expect-test-hash <sha256 from split_info.json> --outdir results/final

If you still have the exact model you reported earlier, B0 here should give
the same validation score; if not, use your original code for B0.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

LABELS = ["ORDER", "DELIVERY", "PAYMENT", "REFUND", "ACCOUNT"]
LAB2ID = {l: i for i, l in enumerate(LABELS)}

CONDITIONS = {
    "B0": dict(features="old", synth=True, real=False, select="synth_val"),
    "B1": dict(features="old", synth=True, real=False, select="real_cv"),
    "E1": dict(features="new", synth=True, real=False, select="real_cv"),
    "E2": dict(features="old", synth=True, real=True, select="real_cv"),
    "E3": dict(features="new", synth=True, real=True, select="real_cv"),
    "E4": dict(features="new", synth=False, real=True, select="real_cv"),
}

# ---------------------------------------------------------------- preprocessing
PLACEHOLDER_RE = re.compile(
    r"\{\{[^}]*\}\}|\[(?:NAME|PHONE|EMAIL|ORDER_ID|CARD|IIN|ADDRESS)\]", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
DIGITS_RE = re.compile(r"\d+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")
# Kazakh letters -> the plain Cyrillic letters people type instead on a Russian keyboard.
# і and ы are both mapped to и, because users write «менын», «менин» for «менің».
KK_FOLD = str.maketrans("әғқңөұүһіыё", "агкноуухиие")
ENT = " "   # placeholders, masked personal data, numbers and URLs are REMOVED: in the translated
            # Bitext data 62% of ORDER items contain {{...}} vs 9% of other classes, so any
            # token left in their place becomes a strong ORDER shortcut that real texts lack


class Cleaner:
    """Preprocessor for the NEW pipeline. A class (not a lambda) so it can be pickled."""

    def __init__(self, fold_letters=False):
        self.fold_letters = fold_letters

    def __call__(self, text):
        t = PLACEHOLDER_RE.sub(ENT, str(text))
        t = t.lower()
        t = URL_RE.sub(ENT, t)
        t = DIGITS_RE.sub(ENT, t)
        t = REPEAT_RE.sub(r"\1", t)
        if self.fold_letters:
            t = t.translate(KK_FOLD)
        return SPACE_RE.sub(" ", t).strip()


# ---------------------------------------------------------------- search space
def feature_grid(kind, quick):
    if kind == "old":   # reproduces the original word 1-2-gram pipeline
        return [dict(kind="old", min_df=m, sublinear=s)
                for m in ((1,) if quick else (1, 2))
                for s in ((True,) if quick else (False, True))]
    return [dict(kind="new", char_ngram=cn, min_df=m, fold=f)
            for cn in (((2, 5),) if quick else ((2, 5), (3, 5)))
            for m in ((1,) if quick else (1, 2))
            for f in (False, True)]


def make_vectorizer(fc):
    if fc["kind"] == "old":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                               min_df=fc["min_df"], sublinear_tf=fc["sublinear"])
    clean = Cleaner(fc["fold"])
    word = TfidfVectorizer(analyzer="word", preprocessor=clean, ngram_range=(1, 2),
                           min_df=fc["min_df"], sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", preprocessor=clean, ngram_range=fc["char_ngram"],
                           min_df=fc["min_df"], sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", char)])


def model_grid(name, quick):
    cws = (None, "balanced")
    if name == "lr":
        return [dict(C=c, class_weight=w) for c in ((10,) if quick else (1, 10, 100)) for w in cws]
    if name == "svm":
        return [dict(C=c, class_weight=w) for c in ((1,) if quick else (0.1, 1, 10)) for w in cws]
    if name == "nb":
        return [dict(alpha=a) for a in ((0.5,) if quick else (0.1, 0.5, 1.0))]
    if name == "rf":
        return [dict(min_samples_leaf=l, class_weight=w)
                for l in ((1,) if quick else (1, 2)) for w in (None, "balanced_subsample")]
    raise ValueError(name)


def make_model(name, p, seed):
    if name == "lr":
        return LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=3000)
    if name == "svm":
        return LinearSVC(C=p["C"], class_weight=p["class_weight"])
    if name == "nb":
        return MultinomialNB(alpha=p["alpha"])
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=p["min_samples_leaf"],
                                      class_weight=p["class_weight"], random_state=seed, n_jobs=-1)
    raise ValueError(name)


# ---------------------------------------------------------------- data
def load(path, text_col, label_col, clear_only=True):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if text_col not in df.columns or label_col not in df.columns:
        sys.exit(f"ERROR: {path} needs columns '{text_col}' and '{label_col}'")
    if clear_only and "status" in df.columns:
        df = df[df["status"].astype(str).str.upper() == "CLEAR"]
    df = df.rename(columns={text_col: "text", label_col: "label"})
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    bad = ~df["label"].isin(LABELS)
    if bad.any():
        print(f"WARNING: {path}: dropping {int(bad.sum())} rows with unknown labels")
    return df[~bad].reset_index(drop=True)


def ensure_cv_folds(dev, n_folds, seed):
    if "cv_fold" in dev.columns and (dev["cv_fold"] >= 0).all():
        return dev
    groups = dev["group_id"] if "group_id" in dev.columns else dev.index
    n = max(2, min(n_folds, int(dev["label"].value_counts().min())))
    dev = dev.copy()
    dev["cv_fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(sgkf.split(dev["text"], dev["label"], groups)):
        dev.iloc[idx, dev.columns.get_loc("cv_fold")] = k
    return dev


def training_parts(cond, synth, dev, exclude_fold=None):
    """Texts, labels and an is_real flag for one training set."""
    parts = []
    if cond["synth"]:
        parts.append(synth.assign(is_real=False))
    if cond["real"]:
        d = dev if exclude_fold is None else dev[dev["cv_fold"] != exclude_fold]
        parts.append(d.assign(is_real=True))
    tr = pd.concat(parts, ignore_index=True)
    return tr["text"].tolist(), tr["label"].values, tr["is_real"].values


# ---------------------------------------------------------------- selection
def select_config(cond_name, model_name, synth, synth_val, dev, args):
    cond = CONDITIONS[cond_name]
    if cond["select"] == "synth_val":
        X, y, r = training_parts(cond, synth, dev)
        splits = [(X, y, r, synth_val["text"].tolist(), synth_val["label"].values)]
    else:
        splits = []
        for k in sorted(dev["cv_fold"].unique()):
            X, y, r = training_parts(cond, synth, dev, exclude_fold=k)
            va = dev[dev["cv_fold"] == k]
            splits.append((X, y, r, va["text"].tolist(), va["label"].values))

    weights = (1, 3, 5) if (cond["synth"] and cond["real"] and not args.quick) else (1,)
    rows = []
    for fc in feature_grid(cond["features"], args.quick):
        cached = []
        for X, y, r, Xv, yv in splits:          # vectorise once per split
            vec = make_vectorizer(fc)
            cached.append((vec.fit_transform(X), y, r, vec.transform(Xv), yv))
        for mp in model_grid(model_name, args.quick):
            for w in weights:
                scores = []
                for Xtr, ytr, rtr, Xva, yva in cached:
                    m = make_model(model_name, mp, args.seed)
                    m.fit(Xtr, ytr, sample_weight=np.where(rtr, w, 1.0))
                    scores.append(f1_score(yva, m.predict(Xva), average="macro",
                                           labels=sorted(set(yva)), zero_division=0))
                rows.append(dict(condition=cond_name, model=model_name,
                                 features=json.dumps(fc), model_params=json.dumps(mp),
                                 real_weight=w, mean_macro_f1=float(np.mean(scores)),
                                 std_macro_f1=float(np.std(scores)), n_splits=len(scores)))
    res = pd.DataFrame(rows)
    best = res.sort_values("mean_macro_f1", ascending=False, kind="stable").iloc[0]
    return best, res


def fit_final(cond_name, model_name, best, synth, dev, seed):
    cond = CONDITIONS[cond_name]
    X, y, r = training_parts(cond, synth, dev)
    vec = make_vectorizer(json.loads(best["features"], object_hook=_tuplify))
    clf = make_model(model_name, json.loads(best["model_params"]), seed)
    clf.fit(vec.fit_transform(X), y, sample_weight=np.where(r, best["real_weight"], 1.0))
    return vec, clf


def _tuplify(d):
    if "char_ngram" in d:
        d["char_ngram"] = tuple(d["char_ngram"])
    return d


# ---------------------------------------------------------------- evaluation
def fast_macro_f1(y, p, present):
    k = len(LABELS)
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return f1[present].mean()


def evaluate_set(set_name, df, preds, n_boot, seed, ref_key=None):
    """preds: {(cond, model): array of label strings}. Returns summary + per-class rows.
    Each row is compared with ref_key (the frozen original model, if given) or with B0."""
    y = df["label"].map(LAB2ID).values
    present = np.unique(y)                       # macro-F1 over classes present in gold
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    pid = {key: pd.Series(p).map(LAB2ID).values for key, p in preds.items()}

    summary, per_class = [], []
    for (cond, model), p in pid.items():
        correct = p == y
        f1s = np.array([fast_macro_f1(y[b], p[b], present) for b in boot_idx])
        accs = correct[boot_idx].mean(axis=1)
        row = dict(set=set_name, condition=cond, model=model, n=len(y),
                   macro_f1=fast_macro_f1(y, p, present),
                   macro_f1_lo=np.percentile(f1s, 2.5), macro_f1_hi=np.percentile(f1s, 97.5),
                   accuracy=correct.mean(),
                   accuracy_lo=np.percentile(accs, 2.5), accuracy_hi=np.percentile(accs, 97.5))
        rkey = ref_key or ("B0", model)
        ref = pid.get(rkey)
        if ref is not None and (cond, model) != rkey:
            d = np.array([fast_macro_f1(y[b], p[b], present) - fast_macro_f1(y[b], ref[b], present)
                          for b in boot_idx])
            ref_ok = ref == y
            b_ = int((ref_ok & ~correct).sum())      # reference right, this wrong
            c_ = int((~ref_ok & correct).sum())      # reference wrong, this right
            row.update(ref=f"{rkey[0]}/{rkey[1]}",
                       delta_vs_ref=row["macro_f1"] - fast_macro_f1(y, ref, present),
                       delta_lo=np.percentile(d, 2.5), delta_hi=np.percentile(d, 97.5),
                       mcnemar_ref_only=b_, mcnemar_new_only=c_,
                       mcnemar_p=binomtest(c_, b_ + c_, 0.5).pvalue if b_ + c_ else 1.0)
        summary.append(row)
        f1_each = f1_score(y, p, labels=list(range(len(LABELS))), average=None, zero_division=0)
        for i, lab in enumerate(LABELS):
            per_class.append(dict(set=set_name, condition=cond, model=model, label=lab,
                                  support=int((y == i).sum()), f1=f1_each[i]))
    return summary, per_class


def confusion_rows(set_name, df, preds):
    rows = []
    for (cond, model), p in preds.items():
        cm = confusion_matrix(df["label"], p, labels=LABELS)
        for i, t in enumerate(LABELS):
            rows.append(dict(set=set_name, condition=cond, model=model, true=t,
                             **{f"pred_{l}": int(cm[i, j]) for j, l in enumerate(LABELS)}))
    return rows


# ---------------------------------------------------------------- diagnostics
def diagnostics(synth, eval_sets):
    """Cheap checks of the suspected causes. eval_sets: {name: df} allowed in this mode."""
    out = {}
    has_ph = synth["text"].str.contains(PLACEHOLDER_RE)
    out["placeholder_rows_by_label_synth_train"] = synth[has_ph]["label"].value_counts().to_dict()
    has_shot = synth["text"].str.lower().str.contains(r"\bшот", regex=True)
    out["rows_with_shot_by_label_synth_train"] = synth[has_shot]["label"].value_counts().to_dict()

    word_an = TfidfVectorizer(analyzer="word").build_analyzer()
    vocab = {t for s in synth["text"] for t in word_an(s)}
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    S = char_vec.fit_transform(synth["text"])
    for name, df in eval_sets.items():
        toks = [t for s in df["text"] for t in word_an(s)]
        sim = (char_vec.transform(df["text"]) @ S.T).toarray().max(axis=1)
        out[name] = dict(
            word_oov_rate=float(np.mean([t not in vocab for t in toks])) if toks else None,
            nn_similarity_to_synth_train_mean=float(sim.mean()),
            nn_similarity_to_synth_train_median=float(np.median(sim)))
    return out


def oov_words(vec, text):
    word_vec = vec if isinstance(vec, TfidfVectorizer) else dict(vec.transformer_list)["word"]
    toks = word_vec.build_analyzer()(text)
    return [t for t in toks if " " not in t and t not in word_vec.vocabulary_]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-train", required=True)
    ap.add_argument("--synth-val", required=True)
    ap.add_argument("--real-dev", required=True)
    ap.add_argument("--synth-test")
    ap.add_argument("--real-test")
    ap.add_argument("--external", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--text-col", default="text_kk")
    ap.add_argument("--label-col", default="category")
    ap.add_argument("--conditions", default="B0,B1,E1,E2,E3,E4")
    ap.add_argument("--models", default="lr,svm,nb,rf")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--final", action="store_true", help="evaluate on test sets (run once!)")
    ap.add_argument("--expect-test-hash", help="SHA-256 from split_info.json")
    ap.add_argument("--probe", action="append", default=[], help="sentence to inspect")
    ap.add_argument("--before-model", help="frozen original pipeline (.joblib), e.g. "
                    "../NLP_External_Evaluation/models/linear_svm.joblib; reported as OLD/svm "
                    "and used as the reference for all comparisons")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    conds = args.conditions.split(",")
    models = args.models.split(",")

    synth = load(args.synth_train, args.text_col, args.label_col)
    synth_val = load(args.synth_val, args.text_col, args.label_col)
    dev = ensure_cv_folds(load(args.real_dev, args.text_col, args.label_col), args.cv_folds, args.seed)
    print(f"synthetic train {len(synth)}, synthetic val {len(synth_val)}, real dev {len(dev)} "
          f"({dev['cv_fold'].nunique()} CV folds)")

    eval_sets = {}
    if args.final:
        if not args.real_test:
            sys.exit("ERROR: --final needs --real-test")
        if args.expect_test_hash and sha256(args.real_test) != args.expect_test_hash:
            sys.exit("ERROR: real_test.csv hash differs from split_info.json - test set changed!")
        eval_sets["real_test"] = load(args.real_test, args.text_col, args.label_col)
        if args.synth_test:
            eval_sets["synth_test"] = load(args.synth_test, args.text_col, args.label_col)
        for spec in args.external:
            name, path = spec.split("=", 1)
            eval_sets[name] = load(path, args.text_col, args.label_col)
        print("FINAL MODE: evaluating on " + ", ".join(f"{k} ({len(v)})" for k, v in eval_sets.items()))
    else:
        print("Development mode: test and external sets are not read.")

    before = None
    if args.before_model:
        import joblib
        obj = joblib.load(args.before_model)
        before = obj["pipeline"] if isinstance(obj, dict) else obj
        p_dev = before.predict(dev["text"])
        print(f"Frozen original model on real dev (never trained on it): macro-F1 "
              f"{f1_score(dev['label'], p_dev, average='macro', labels=sorted(set(dev['label'])), zero_division=0):.4f}")

    diag = diagnostics(synth, {"synth_val": synth_val, "real_dev": dev, **eval_sets})
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print("Diagnostics:", json.dumps(diag, indent=2, ensure_ascii=False))

    all_cv, best_cfg, fitted = [], {}, {}
    for c in conds:
        for m in models:
            t0 = time.time()
            best, res = select_config(c, m, synth, synth_val, dev, args)
            all_cv.append(res)
            best_cfg[f"{c}/{m}"] = best.to_dict()
            fitted[(c, m)] = fit_final(c, m, best, synth, dev, args.seed)
            where = "synthetic val" if CONDITIONS[c]["select"] == "synth_val" else "real-dev CV"
            print(f"{c}/{m}: selection macro-F1 on {where} = {best['mean_macro_f1']:.4f} "
                  f"(±{best['std_macro_f1']:.4f}), {len(res)} configs, {time.time() - t0:.1f}s")

    pd.concat(all_cv).to_csv(out / "cv_results.csv", index=False, encoding="utf-8-sig")
    (out / "best_configs.json").write_text(json.dumps(best_cfg, indent=2, default=str))

    for text in args.probe:          # diagnostics only - NOT an evaluation
        print(f"\nPROBE: {text}")
        for (c, m), (vec, clf) in fitted.items():
            print(f"  {c}/{m}: {clf.predict(vec.transform([text]))[0]:9s} "
                  f"unseen words: {oov_words(vec, text)}")

    if not args.final:
        print(f"\nDone (development). Results in {out}/")
        return

    summary, per_class, conf, pred_tables = [], [], [], []
    for name, df in eval_sets.items():
        preds = {key: clf.predict(vec.transform(df["text"])) for key, (vec, clf) in fitted.items()}
        ref_key = None
        if before is not None:
            preds[("OLD", "svm")] = before.predict(df["text"])
            ref_key = ("OLD", "svm")
        s, pc = evaluate_set(name, df, preds, args.n_boot, args.seed, ref_key)
        summary += s
        per_class += pc
        conf += confusion_rows(name, df, preds)
        pt = df[[c for c in ("id", "text", "label") if c in df.columns]].copy()
        for (c, m), p in preds.items():
            pt[f"{c}/{m}"] = p
        pt.to_csv(out / f"predictions_{name}.csv", index=False, encoding="utf-8-sig")

    res = pd.DataFrame(summary).round(4)
    res.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class).round(4).to_csv(out / "per_class_f1.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(conf).to_csv(out / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    cols = ["set", "condition", "model", "n", "macro_f1", "macro_f1_lo", "macro_f1_hi",
            "accuracy", "ref", "delta_vs_ref", "delta_lo", "delta_hi", "mcnemar_p"]
    print("\n" + res[[c for c in cols if c in res.columns]].to_string(index=False))
    print(f"\nDone (final). Results in {out}/ - do not re-tune after looking at these numbers.")


if __name__ == "__main__":
    main()
