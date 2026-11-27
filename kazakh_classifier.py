#!/usr/bin/env python3
"""
kazakh_classifier.py - the classifier itself:
Kazakh customer message -> ORDER / DELIVERY / PAYMENT / REFUND / ACCOUNT.

Model: word 1-2-gram + character 2-5-gram TF-IDF (handles Kazakh word endings,
typos and missing Kazakh letters better than words alone) + Logistic Regression
(gives a confidence score) or Linear SVM. By default Kazakh letters are folded
(ә->а, қ->к, ө->о, і/ы->и ...) so «төлем өтпей» and «толем отпей» look the same;
--keep-kk-letters switches this off.

1) Train once (CSV with columns text_kk, category):
    python kazakh_classifier.py train --train data/synth_train.csv --model model.joblib
    # later, with real labelled messages added (each counted 3x):
    python kazakh_classifier.py train --train data/synth_train.csv \
        --real data/real/real_dev.csv --real-weight 3 --model model.joblib

2) Use:
    python kazakh_classifier.py predict --model model.joblib "Тапсырысым қайда?"
    python kazakh_classifier.py predict --model model.joblib --interactive
    # interactive + feedback: confirm or correct each answer; corrections are saved
    # to feedback.csv and the model is retrained right away
    python kazakh_classifier.py predict --model model.joblib --interactive --feedback
    python kazakh_classifier.py predict --model model.joblib --input msgs.csv --output pred.csv
    python kazakh_classifier.py predict --model model.joblib --explain "Тапсырысым қайда?"

3) From your own Python code (keep this file next to it):
    from kazakh_classifier import load_model
    model = load_model("model.joblib")
    print(model.predict(["Ақшамды қашан қайтарасыздар?"]))
"""
import argparse
import os
import re
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABELS = ["ORDER", "DELIVERY", "PAYMENT", "REFUND", "ACCOUNT"]

# ------------------------------------------------------------------ preprocessing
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
    """Lowercase, remove placeholders/numbers/URLs, shorten 'кеееремет',
    optionally fold Kazakh letters (ә->а, қ->к ...) for users who type without them."""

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


def build_pipeline(algo="lr", C=None, fold_letters=True, char_ngram=(2, 5), min_df=1,
                   class_weight="balanced"):
    clean = Cleaner(fold_letters)
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", preprocessor=clean, ngram_range=(1, 2),
                                 min_df=min_df, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", preprocessor=clean, ngram_range=char_ngram,
                                 min_df=min_df, sublinear_tf=True)),
    ])
    if algo == "lr":
        clf = LogisticRegression(C=C or 10.0, class_weight=class_weight, max_iter=3000)
    else:
        clf = LinearSVC(C=C or 1.0, class_weight=class_weight)
    return Pipeline([("features", features), ("clf", clf)])


# ------------------------------------------------------------------ data
def read_labeled(paths, text_col, label_col, verbose=True, optional=False, dedup=False):
    texts, labels = [], []
    for p in paths or []:
        if optional and not os.path.exists(p):
            continue
        df = pd.read_csv(p, encoding="utf-8-sig")
        if text_col not in df.columns or label_col not in df.columns:
            sys.exit(f"ERROR: {p} needs columns '{text_col}' and '{label_col}'")
        if "status" in df.columns:                        # only CLEAR items are trainable
            df = df[df["status"].astype(str).str.upper() == "CLEAR"]
        if dedup:                                         # feedback: last answer wins
            df = df.drop_duplicates(subset=text_col, keep="last")
        lab = df[label_col].astype(str).str.strip().str.upper()
        ok = lab.isin(LABELS)
        if verbose and (~ok).any():
            print(f"  {p}: skipped {int((~ok).sum())} rows with unknown labels")
        texts += df.loc[ok, text_col].fillna("").astype(str).tolist()
        labels += lab[ok].tolist()
        if verbose:
            print(f"  {p}: {int(ok.sum())} messages")
    return texts, labels


# ------------------------------------------------------------------ train
def fit_model(cfg, verbose=True):
    """Train from a config dict (also stored in the model file, used for retraining)."""
    tc, lc = cfg["text_col"], cfg["label_col"]
    if verbose:
        print("Training data:")
    X_s, y_s = read_labeled(cfg["train_files"], tc, lc, verbose)
    X_r, y_r = read_labeled(cfg["real_files"], tc, lc, verbose)
    X_f, y_f = read_labeled(cfg["feedback_files"], tc, lc, verbose, optional=True, dedup=True)
    X, y = X_s + X_r + X_f, y_s + y_r + y_f
    if not X:
        sys.exit("ERROR: no training messages.")
    w = np.array([1.0] * len(X_s) + [cfg["real_weight"]] * len(X_r)
                 + [cfg["feedback_weight"]] * len(X_f))
    if verbose:
        print("Class counts:", pd.Series(y).value_counts().reindex(LABELS, fill_value=0).to_dict())
    pipe = build_pipeline(cfg["algo"], cfg["C"], cfg["fold_letters"], tuple(cfg["char_ngram"]), cfg["min_df"])
    pipe.fit(X, y, clf__sample_weight=w)
    meta = dict(cfg, trained_on=date.today().isoformat(), n_messages=len(X),
                n_feedback=len(X_f), sklearn_version=sklearn.__version__)
    return pipe, meta


def cmd_train(args):
    absall = lambda ps: [os.path.abspath(p) for p in (ps or [])]
    cfg = dict(train_files=absall(args.train), real_files=absall(args.real),
               feedback_files=absall(args.feedback), real_weight=args.real_weight,
               feedback_weight=args.feedback_weight, algo=args.algo, C=args.C,
               fold_letters=not args.keep_kk_letters, char_ngram=args.char_ngram,
               min_df=args.min_df, text_col=args.text_col, label_col=args.label_col)
    pipe, meta = fit_model(cfg)
    joblib.dump({"pipeline": pipe, "meta": meta}, args.model)
    print(f"Model saved to {args.model}")

    if args.eval:
        print("\nEvaluation (use the frozen real test only once, at the very end):")
        Xt, yt = read_labeled(args.eval, args.text_col, args.label_col)
        pred = pipe.predict(Xt)
        print(classification_report(yt, pred, labels=LABELS, digits=3, zero_division=0))
        cm = pd.DataFrame(confusion_matrix(yt, pred, labels=LABELS),
                          index=[f"true {l}" for l in LABELS], columns=LABELS)
        print(cm.to_string())


# ------------------------------------------------------------------ predict
def load_model(path):
    obj = joblib.load(path)
    return obj["pipeline"] if isinstance(obj, dict) else obj


def classify(pipe, texts):
    """Return a list of dicts: label, confidence, second label, second confidence."""
    out = []
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(texts)
        classes = pipe.classes_
        for p in probs:
            order = np.argsort(p)[::-1]
            out.append(dict(label=classes[order[0]], confidence=float(p[order[0]]),
                            second=classes[order[1]], second_confidence=float(p[order[1]])))
    else:                                                  # Linear SVM: no probabilities
        for lab in pipe.predict(texts):
            out.append(dict(label=lab, confidence=None, second=None, second_confidence=None))
    return out


def format_result(text, r, threshold):
    if r["confidence"] is None:
        return f"{text}\n  -> {r['label']}"
    line = f"{text}\n  -> {r['label']} ({r['confidence']:.2f})   2-й вариант: {r['second']} ({r['second_confidence']:.2f})"
    if threshold and r["confidence"] < threshold:
        line += "\n  !! уверенность ниже порога - лучше передать оператору"
    return line


def explain(pipe, text, k=8):
    """Which n-grams pushed the prediction, and which words the model has never seen."""
    feats, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
    x = feats.transform([text])
    names = feats.get_feature_names_out()
    pred = clf.predict(x)[0]
    coef = clf.coef_[list(clf.classes_).index(pred)]
    idx = x.nonzero()[1]
    contrib = sorted(((x[0, j] * coef[j], names[j]) for j in idx), reverse=True)
    word_vec = dict(feats.transformer_list)["word"]
    unseen = [t for t in word_vec.build_analyzer()(text)
              if " " not in t and t not in word_vec.vocabulary_]
    print(f"  предсказание: {pred}")
    print(f"  слова, которых не было в обучении: {unseen or 'нет'}")
    print(f"  признаки ЗА {pred}:")
    for v, n in contrib[:k]:
        print(f"     {v:+.3f}  {n!r}")
    print(f"  признаки ПРОТИВ {pred}:")
    for v, n in contrib[-3:]:
        print(f"     {v:+.3f}  {n!r}")


FB_KEYS = {"1": "ORDER", "2": "DELIVERY", "3": "PAYMENT", "4": "REFUND", "5": "ACCOUNT"}
FB_HELP = ("  Enter - верно | 1 ORDER  2 DELIVERY  3 PAYMENT  4 REFUND  5 ACCOUNT - правильная "
           "категория | 0 - вне пяти тем | s - не сохранять")


def save_feedback(path, text, label, status, r, model_path):
    row = pd.DataFrame([dict(text_kk=text, category=label, status=status,
                             predicted=r["label"], confidence=r["confidence"],
                             was_correct="yes" if label == r["label"] else "no",
                             source="feedback_authored", collected_on=date.today().isoformat(),
                             model=os.path.basename(model_path))])
    new = not os.path.exists(path)
    row.to_csv(path, mode="a", header=new, index=False, encoding="utf-8-sig" if new else "utf-8")


def retrain(args, fb_path):
    obj = joblib.load(args.model)
    cfg = dict(obj["meta"])                           # older model files lack some keys
    cfg.setdefault("text_col", "text_kk")
    cfg.setdefault("label_col", "category")
    cfg.setdefault("real_weight", 3.0)
    cfg.setdefault("feedback_weight", 3.0)
    cfg["train_files"] = [os.path.abspath(p) for p in cfg.get("train_files") or []]
    cfg["real_files"] = [os.path.abspath(p) for p in cfg.get("real_files") or []]
    cfg["feedback_files"] = sorted({os.path.abspath(p) for p in cfg.get("feedback_files") or []}
                                   | {os.path.abspath(fb_path)})
    if args.feedback_weight is not None:
        cfg["feedback_weight"] = args.feedback_weight
    missing = [p for p in cfg["train_files"] + cfg.get("real_files", []) if not os.path.exists(p)]
    if missing:
        print(f"  !! не нашёл обучающие файлы {missing} - дообучение пропущено")
        return None
    bak = args.model + ".bak"
    if not os.path.exists(bak):                       # keep the model you started with
        joblib.dump(obj, bak)
    pipe, meta = fit_model(cfg, verbose=False)
    joblib.dump({"pipeline": pipe, "meta": meta}, args.model)
    return pipe, meta


def interactive(args, pipe):
    fb = args.feedback
    print("Введите сообщение на казахском (пустая строка или q - выход).")
    if fb:
        print(f"Режим обратной связи: ответы сохраняются в {fb}.")
        print(FB_HELP)
    while True:
        t = input("\nсообщение> ").strip()
        if "\ufffd" in t:
            t = t.replace("\ufffd", "").strip()
            print("  (часть символов не прочиталась - проверьте текст ниже или введите заново)")
        if not t or t.lower() == "q":
            break
        r = classify(pipe, [t])[0]
        print(format_result(t, r, args.threshold))
        if args.explain:
            explain(pipe, t)
        if not fb:
            continue
        a = input("верно? > ").strip().lower()
        if a == "s":
            continue
        if a == "":
            save_feedback(fb, t, r["label"], "CLEAR", r, args.model)
            print("  сохранено как верное")
            continue
        if a == "0":
            save_feedback(fb, t, "", "OUT_OF_SCOPE", r, args.model)
            print("  сохранено как «вне тем» (в обучение не идёт)")
            continue
        if a not in FB_KEYS:
            print("  не понял ответ, не сохранено. " + FB_HELP)
            continue
        save_feedback(fb, t, FB_KEYS[a], "CLEAR", r, args.model)
        print(f"  сохранено: правильная категория {FB_KEYS[a]}")
        if FB_KEYS[a] != r["label"] and not args.no_retrain:
            print("  дообучаю модель...")
            out = retrain(args, fb)
            if out:
                pipe, meta = out
                r2 = classify(pipe, [t])[0]
                print(f"  готово ({meta['n_feedback']} примеров обратной связи в обучении). "
                      f"Теперь эта фраза -> {r2['label']}")


def cmd_predict(args):
    pipe = load_model(args.model)
    if args.input:
        df = pd.read_csv(args.input, encoding="utf-8-sig")
        res = pd.DataFrame(classify(pipe, df[args.text_col].fillna("").astype(str).tolist()))
        df[["predicted", "confidence", "second", "second_confidence"]] = res.values
        if args.threshold:
            df["needs_human"] = df["confidence"].astype(float) < args.threshold
        out = args.output or "predictions.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{len(df)} messages classified -> {out}")
        print(df["predicted"].value_counts().to_string())
        return

    texts = list(args.texts)
    if args.interactive:
        interactive(args, pipe)
        return
    if not texts:
        sys.exit("Give a message, --interactive or --input file.csv")
    for t, r in zip(texts, classify(pipe, texts)):
        print(format_result(t, r, args.threshold))
        if args.explain:
            explain(pipe, t)


def main():
    for stream in (sys.stdout, sys.stdin):
        try:
            # errors="replace": a half-deleted Cyrillic letter (Backspace in some
            # terminals removes only one byte) must not crash the program
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True, help="CSV(s) with text_kk, category")
    t.add_argument("--real", nargs="*", help="real labelled CSV(s), weighted by --real-weight")
    t.add_argument("--real-weight", type=float, default=3.0)
    t.add_argument("--model", default="model.joblib")
    t.add_argument("--algo", choices=["lr", "svm"], default="lr")
    t.add_argument("--C", type=float, default=None, help="default 10 (lr) / 1 (svm)")
    t.add_argument("--keep-kk-letters", action="store_true",
                   help="do NOT fold ә->а, қ->к, і/ы->и ... (folding is on by default)")
    t.add_argument("--feedback", nargs="*", help="feedback CSV(s) from predict --feedback")
    t.add_argument("--feedback-weight", type=float, default=3.0)
    t.add_argument("--char-ngram", type=int, nargs=2, default=[2, 5])
    t.add_argument("--min-df", type=int, default=1)
    t.add_argument("--eval", nargs="*", help="labelled CSV(s) to evaluate on after training")
    t.add_argument("--text-col", default="text_kk")
    t.add_argument("--label-col", default="category")

    p = sub.add_parser("predict")
    p.add_argument("texts", nargs="*")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--input", help="CSV with a text column")
    p.add_argument("--output")
    p.add_argument("--text-col", default="text_kk")
    p.add_argument("--threshold", type=float, default=None, help="e.g. 0.5 -> flag low confidence")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--feedback", nargs="?", const="feedback.csv", default=None,
                   help="interactive: confirm/correct answers, save to this CSV (default feedback.csv)")
    p.add_argument("--no-retrain", action="store_true", help="save corrections but do not retrain")
    p.add_argument("--feedback-weight", type=float, default=None)

    args = ap.parse_args()
    cmd_train(args) if args.cmd == "train" else cmd_predict(args)


if __name__ == "__main__":
    # Re-import this file as a module, so the saved model refers to
    # kazakh_classifier.Cleaner (not __main__.Cleaner) and loads from any script.
    import kazakh_classifier
    kazakh_classifier.main()
