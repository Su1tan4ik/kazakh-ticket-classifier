#!/usr/bin/env python3
"""
check_prefilter.py - how good was the AI prefilter?

The 1500 KazSAnDRA candidates were split by Claude into:
  keep_kw      matched a broad support-related word list (kept for human labelling)
  keep_manual  read by Claude and kept as possibly relevant
  drop_check   a random 100 of the dropped reviews, mixed in BLIND for human labelling
  drop         the other dropped reviews (dropped_by_ai.csv, not labelled)

After human labelling + adjudication, this script reports how many drop_check reviews
humans found to be about one of the five topics. That is the prefilter's miss rate,
with a 95% interval and the estimated number of missed reviews among all dropped ones.
Put these numbers in the report.

    python check_prefilter.py --file data/cand_a1.csv --dropped dropped_by_ai.csv
"""
import argparse
import math

import pandas as pd

IN_TOPIC = {"CLEAR", "MULTI", "AMBIGUOUS"}           # about one of the five topics
LABEL_TO_STATUS = {"ORDER": "CLEAR", "DELIVERY": "CLEAR", "PAYMENT": "CLEAR",
                   "REFUND": "CLEAR", "ACCOUNT": "CLEAR", "MULTI": "MULTI",
                   "AMBIGUOUS": "AMBIGUOUS", "OUT_OF_SCOPE": "OUT_OF_SCOPE"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True, help="labelled candidates_prefiltered copy")
    ap.add_argument("--dropped", default="dropped_by_ai.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "status" in df.columns and (df["status"] != "").any():
        status = df["status"]
        print("Using adjudicated status.")
    else:
        status = df.get("label_a1", pd.Series("", index=df.index)).map(LABEL_TO_STATUS).fillna("")
        print("No adjudicated status yet - using annotator 1 labels.")
    df["_status"] = status

    labelled = df[df["_status"] != ""]
    print(f"\nLabelled: {len(labelled)} of {len(df)}")
    tab = pd.crosstab(labelled["prefilter"], labelled["_status"])
    print(tab.to_string())

    chk = labelled[labelled["prefilter"] == "drop_check"]
    k, n = int(chk["_status"].isin(IN_TOPIC).sum()), len(chk)
    lo, hi = wilson(k, n)
    try:
        n_drop = len(pd.read_csv(args.dropped, encoding="utf-8-sig")) + n
    except FileNotFoundError:
        n_drop = None
    print(f"\nBlind check of dropped reviews: {k} of {n} were about the five topics "
          f"(miss rate {k / n:.1%}, 95% CI {lo:.1%}-{hi:.1%})." if n else "\nNo drop_check items labelled yet.")
    if n and n_drop:
        print(f"Estimated missed in-topic reviews among all {n_drop} dropped: "
              f"about {k / n * n_drop:.0f} (95% CI {lo * n_drop:.0f}-{hi * n_drop:.0f}).")
    if k:
        print("\nMissed examples (they are kept in the dataset with their human labels):")
        for t in chk.loc[chk["_status"].isin(IN_TOPIC), "text_kk"].head(10):
            print("  -", t[:120])


if __name__ == "__main__":
    main()
