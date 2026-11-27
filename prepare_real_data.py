#!/usr/bin/env python3
"""
prepare_real_data.py - validate, mask PII, deduplicate, group and split
the real Kazakh customer messages.

Usage
-----
    python prepare_real_data.py --input candidates_random.csv candidates_kw.csv --outdir data/real
    # optional:
    #   --test-eligible-regex "^random"    only items whose found_via matches may enter
    #                                      test (keyword-found items go to dev only)
    #   --synthetic data/synth_train.csv   check overlap with the synthetic train set
    #   --sim-threshold 0.8                near-duplicate threshold (char TF-IDF cosine)
    #   --n-splits 5 --test-folds 2        5 grouped folds, 2 of them -> test (~40 %)
    #   --val-folds 0                      >0 creates a fixed validation set
    #                                      (e.g. --n-splits 4 --test-folds 1 --val-folds 1
    #                                       reproduces the 100 / 50 / 50 plan for 200 items)

Outputs (in --outdir)
---------------------
    real_clean.csv                 all rows after validation, masking and grouping
    exact_duplicates_removed.csv   rows dropped as exact duplicates (check labels!)
    near_duplicates.csv            candidate near-duplicate pairs -> REVIEW MANUALLY
    real_vs_synthetic_overlap.csv  real items very similar to synthetic train items
    real_dev.csv                   CLEAR items for training / CV (column cv_fold)
    real_val.csv                   only if --val-folds > 0
    real_test.csv                  frozen test set - never tune on it
    split_info.json                class counts per split + SHA-256 of real_test.csv

Notes
-----
* Regex masking only catches e-mails, phones, card numbers, IIN and long
  numbers. Names and addresses must be masked by hand.
* The script never edits spelling: typos and missing Kazakh letters stay.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold

LABELS = ["ORDER", "DELIVERY", "PAYMENT", "REFUND", "ACCOUNT"]
STATUSES = ["CLEAR", "MULTI", "AMBIGUOUS", "OUT_OF_SCOPE"]
REQUIRED = ["text_kk", "category", "source", "source_url"]

# Order matters: longer / more specific patterns first.
PII_PATTERNS = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("[CARD]", re.compile(r"(?<!\d)(?:\d[ -]?){15,18}\d(?!\d)")),      # 16-19 digits
    ("[IIN]", re.compile(r"(?<!\d)\d{12}(?!\d)")),                       # Kazakhstan IIN
    ("[PHONE]", re.compile(
        r"(?<!\d)(?:\+?7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")),
    ("[ORDER_ID]", re.compile(r"(?<!\d)\d{8,}(?!\d)")),                  # long numbers
]


def mask_pii(text):
    """Return (masked_text, list_of_applied_tokens)."""
    applied = []
    for token, pattern in PII_PATTERNS:
        text, n = pattern.subn(token, text)
        if n:
            applied.append(f"{token}x{n}")
    return text, applied


def norm_for_compare(text):
    """Normalisation used ONLY for duplicate detection; stored text is unchanged."""
    t = text.lower()
    t = re.sub(r"(.)\1{2,}", r"\1", t)          # "өтееее" -> "өте"
    t = re.sub(r"[^\w\s\[\]]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: missing required columns: {missing}")

    df = df.copy()
    df["text_kk"] = df["text_kk"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("").astype(str).str.strip().str.upper()

    if "id" not in df.columns:
        df["id"] = [f"r{i + 1:04d}" for i in range(len(df))]
    df["id"] = df["id"].astype(str)
    dup = df["id"].duplicated(keep="first")
    if dup.any():
        same = df[df["id"].isin(df.loc[dup, "id"])].groupby("id")["text_kk"].nunique().eq(1).all()
        if not same:
            sys.exit(f"ERROR: same id with different texts: {sorted(set(df.loc[dup, 'id']))[:20]}")
        print(f"WARNING: {int(dup.sum())} repeated ids with identical text - keeping the first copy.")
        df = df.loc[~dup].reset_index(drop=True)

    if "status" not in df.columns:
        print("WARNING: no 'status' column - treating every row as CLEAR.")
        df["status"] = "CLEAR"
    df["status"] = df["status"].fillna("").astype(str).str.strip().str.upper()
    unlabeled = df["status"] == ""
    if unlabeled.any():
        print(f"NOTE: {int(unlabeled.sum())} rows have no status yet (not adjudicated) - skipped.")
        df = df.loc[~unlabeled].reset_index(drop=True)

    if "group_id" not in df.columns:
        print("WARNING: no 'group_id' column - each row starts in its own group.")
        df["group_id"] = df["id"]
    df["group_id"] = df["group_id"].fillna(df["id"]).astype(str)

    problems = []
    for _, r in df.iterrows():
        if not r["text_kk"]:
            problems.append((r["id"], "empty text"))
        if r["status"] not in STATUSES:
            problems.append((r["id"], f"unknown status '{r['status']}'"))
        if r["status"] in ("CLEAR", "MULTI") and r["category"] not in LABELS:
            problems.append((r["id"], f"unknown category '{r['category']}'"))
        if r["status"] == "MULTI":
            sec = str(r.get("secondary_category", "")).strip().upper()
            if sec not in LABELS:
                problems.append((r["id"], "MULTI without valid secondary_category"))
    if problems:
        print("ERROR: fix these rows and run again:")
        for pid, msg in problems:
            print(f"  {pid}: {msg}")
        sys.exit(1)
    return df


def report_agreement(df):
    """Cohen's kappa if both annotator columns are filled."""
    if not {"label_a1", "label_a2"} <= set(df.columns):
        print("Agreement: columns label_a1 / label_a2 not found - skipped.")
        return None
    sub = df.dropna(subset=["label_a1", "label_a2"])
    if len(sub) < 10:
        print("Agreement: fewer than 10 double-labelled rows - skipped.")
        return None
    a1 = sub["label_a1"].astype(str).str.strip().str.upper()
    a2 = sub["label_a2"].astype(str).str.strip().str.upper()
    kappa = cohen_kappa_score(a1, a2)
    raw = float((a1 == a2).mean())
    print(f"Agreement on {len(sub)} items: raw {raw:.1%}, Cohen's kappa {kappa:.3f}")
    print("Disagreements by pair (annotator 1 -> annotator 2):")
    print(pd.crosstab(a1, a2).to_string())
    return {"n": int(len(sub)), "raw_agreement": raw, "cohen_kappa": float(kappa)}


def find_near_duplicates(df, threshold):
    norm = df["text_kk"].map(norm_for_compare)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X = vec.fit_transform(norm)
    sim = (X @ X.T).toarray()                     # rows are L2-normalised
    i, j = np.where(np.triu(sim, k=1) >= threshold)
    pairs = pd.DataFrame({
        "id_a": df["id"].values[i], "id_b": df["id"].values[j],
        "similarity": sim[i, j].round(3),
        "cat_a": df["category"].values[i], "cat_b": df["category"].values[j],
        "text_a": df["text_kk"].values[i], "text_b": df["text_kk"].values[j],
    }).sort_values("similarity", ascending=False)
    return pairs


def overlap_with_synthetic(df, synth_path, threshold):
    synth = pd.read_csv(synth_path, encoding="utf-8-sig")
    col = "text_kk" if "text_kk" in synth.columns else synth.columns[0]
    real_norm = df["text_kk"].map(norm_for_compare)
    syn_norm = synth[col].fillna("").astype(str).map(norm_for_compare)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(pd.concat([real_norm, syn_norm]))
    sim = (vec.transform(real_norm) @ vec.transform(syn_norm).T).toarray()
    best = sim.argmax(axis=1)
    out = pd.DataFrame({
        "id": df["id"], "text_kk": df["text_kk"],
        "max_similarity": sim.max(axis=1).round(3),
        "closest_synthetic": synth[col].values[best],
    })
    return out[out["max_similarity"] >= threshold].sort_values("max_similarity", ascending=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="one or more labelled CSV files")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--synthetic", help="synthetic train CSV for overlap check")
    ap.add_argument("--sim-threshold", type=float, default=0.8)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--test-folds", type=int, default=2)
    ap.add_argument("--val-folds", type=int, default=0)
    ap.add_argument("--cv-folds", type=int, default=5, help="CV folds inside real dev")
    ap.add_argument("--test-eligible-regex", default=None,
                    help='e.g. "^random": only matching found_via values may enter test')
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(p, encoding="utf-8-sig") for p in args.input]
    df = validate(pd.concat(frames, ignore_index=True))
    print(f"Loaded {len(df)} rows. Status counts:\n{df['status'].value_counts().to_string()}\n")

    # 1. PII masking (regex part; names / addresses by hand)
    masked = df["text_kk"].map(mask_pii)
    df["text_kk"] = masked.map(lambda x: x[0])
    df["pii_auto_masked"] = masked.map(lambda x: ";".join(x[1]))
    n_masked = (df["pii_auto_masked"] != "").sum()
    print(f"PII: regex masking changed {n_masked} rows (see column pii_auto_masked). "
          "Names and addresses still need a manual pass.\n")

    # 2. Exact duplicates (after comparison-normalisation)
    norm = df["text_kk"].map(norm_for_compare)
    dup_mask = norm.duplicated(keep="first")
    df.loc[dup_mask].to_csv(out / "exact_duplicates_removed.csv", index=False, encoding="utf-8-sig")
    df = df.loc[~dup_mask].reset_index(drop=True)
    print(f"Exact duplicates removed: {int(dup_mask.sum())}")

    # 3. Near duplicates -> merged into groups; pairs saved for manual review
    pairs = find_near_duplicates(df, args.sim_threshold)
    pairs.to_csv(out / "near_duplicates.csv", index=False, encoding="utf-8-sig")
    uf = UnionFind(df["id"])
    for gid, ids in df.groupby("group_id")["id"]:            # existing groups
        ids = list(ids)
        for other in ids[1:]:
            uf.union(ids[0], other)
    for a, b in zip(pairs["id_a"], pairs["id_b"]):            # near-duplicate pairs
        uf.union(a, b)
    df["group_id"] = df["id"].map(uf.find)
    print(f"Near-duplicate pairs (cos >= {args.sim_threshold}): {len(pairs)} "
          f"-> near_duplicates.csv. Groups now: {df['group_id'].nunique()}")
    if (pairs["cat_a"] != pairs["cat_b"]).any():
        print("  NOTE: some near-duplicate pairs have DIFFERENT labels - check them.")

    # 4. Overlap with synthetic data (report only)
    if args.synthetic:
        ov = overlap_with_synthetic(df, args.synthetic, args.sim_threshold)
        ov.to_csv(out / "real_vs_synthetic_overlap.csv", index=False, encoding="utf-8-sig")
        print(f"Real items with cos >= {args.sim_threshold} to a synthetic item: {len(ov)}")

    agreement = report_agreement(df)
    df.to_csv(out / "real_clean.csv", index=False, encoding="utf-8-sig")

    # 5. Grouped, stratified split of CLEAR items
    clear = df[df["status"] == "CLEAR"].reset_index(drop=True)
    print(f"\nCLEAR items: {len(clear)}\n{clear['category'].value_counts().to_string()}")
    if args.test_eligible_regex:
        fv = (clear["found_via"].fillna("").astype(str) if "found_via" in clear.columns
              else pd.Series("", index=clear.index))
        row_ok = fv.str.contains(args.test_eligible_regex, regex=True)
        grp_ok = row_ok.groupby(clear["group_id"]).transform("all")   # whole group must qualify
        print(f"Test-eligible items (found_via ~ '{args.test_eligible_regex}'): {int(grp_ok.sum())}; "
              f"the other {int((~grp_ok).sum())} can only go to dev.")
    else:
        grp_ok = pd.Series(True, index=clear.index)
    pool = clear[grp_ok]
    if pool["category"].value_counts().reindex(LABELS, fill_value=0).min() < args.n_splits:
        print("WARNING: some class has fewer test-eligible items than --n-splits; "
              "the test split will be uneven for that class.")

    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    fold = pd.Series(-1, index=clear.index)
    for k, (_, idx) in enumerate(sgkf.split(pool["text_kk"], pool["category"], pool["group_id"])):
        fold.loc[pool.index[idx]] = k
    is_test = (fold >= 0) & (fold < args.test_folds)
    is_val = (fold >= args.test_folds) & (fold < args.test_folds + args.val_folds)
    is_dev = ~is_test & ~is_val

    test, val, dev = clear[is_test].copy(), clear[is_val].copy(), clear[is_dev].copy()

    # sanity: no group crosses sets
    for a_name, a in (("dev", dev), ("val", val)):
        assert not set(a["group_id"]) & set(test["group_id"]), f"group leak {a_name}/test"
    assert not set(dev["group_id"]) & set(val["group_id"]), "group leak dev/val"

    # fixed CV folds inside dev, so every experiment uses the same folds
    smallest = int(dev["category"].value_counts().min())
    n_cv = max(2, min(args.cv_folds, smallest))       # CV needs at least 2 folds
    if smallest < args.cv_folds:
        print(f"WARNING: smallest dev class has {smallest} item(s) -> using {n_cv} CV folds; "
              "classes with fewer items than folds will be missing from some folds.")
    dev["cv_fold"] = -1
    inner = StratifiedGroupKFold(n_splits=n_cv, shuffle=True, random_state=args.seed)
    for k, (_, idx) in enumerate(inner.split(dev["text_kk"], dev["category"], dev["group_id"])):
        dev.iloc[idx, dev.columns.get_loc("cv_fold")] = k

    dev.to_csv(out / "real_dev.csv", index=False, encoding="utf-8-sig")
    test.to_csv(out / "real_test.csv", index=False, encoding="utf-8-sig")
    if len(val):
        val.to_csv(out / "real_val.csv", index=False, encoding="utf-8-sig")

    info = {
        "created": date.today().isoformat(),
        "input": args.input, "seed": args.seed,
        "n_splits": args.n_splits, "test_folds": args.test_folds,
        "val_folds": args.val_folds, "cv_folds_in_dev": n_cv,
        "sim_threshold": args.sim_threshold,
        "test_eligible_regex": args.test_eligible_regex,
        "counts": {
            name: part["category"].value_counts().reindex(LABELS, fill_value=0).to_dict()
            for name, part in (("dev", dev), ("val", val), ("test", test))
        },
        "status_counts_all": df["status"].value_counts().to_dict(),
        "agreement": agreement,
        "real_test_sha256": sha256(out / "real_test.csv"),
    }
    (out / "split_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\nSplit sizes: dev {len(dev)}, val {len(val)}, test {len(test)}")
    print(f"real_test.csv SHA-256: {info['real_test_sha256']}")
    print("Record this hash in the report. Do not edit real_test.csv from now on.")


if __name__ == "__main__":
    main()
