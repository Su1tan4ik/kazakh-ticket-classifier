#!/usr/bin/env python3
"""
make_mangi_eval.py - turn annotations_all_406.csv (AI pre-labels of the mangi-llm questions)
into a file for HUMAN labelling with label_tool.py. The result, after adjudication, is the
external evaluation set (run_experiments.py --external mangi=data/mangi_to_label.csv).

The AI label is kept in a hidden column ai_category (label_tool.py never shows it), so you
can later report how often humans agreed with the AI pre-labels.

    python make_mangi_eval.py --annotations ../NLP_External_Evaluation/annotations_all_406.csv \
        --out data/mangi_to_label.csv
    # only the 61 items the AI marked IN_SCOPE or REVIEW (faster, but trusts the AI filter):
    python make_mangi_eval.py ... --candidates-only
"""
import argparse
from pathlib import Path

import pandas as pd

URL = "https://huggingface.co/datasets/mangi-llm/kazakh-customer-support-qa"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates-only", action="store_true", help="only AI IN_SCOPE + REVIEW items")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a = pd.read_csv(args.annotations, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if args.candidates_only:
        a = a[a["scope_status"].isin(["IN_SCOPE", "REVIEW"])]
    a = a.sample(frac=1, random_state=args.seed)          # mix order so AI groups are not visible

    out = pd.DataFrame({
        "text_kk": a["text_kk"].values,
        "category": "", "source": "mangi-llm", "source_url": URL,
        "id": a["source_id"].values, "status": "", "secondary_category": "",
        "group_id": a["source_id"].values,
        "found_via": "mangi_all" if not args.candidates_only else "mangi_ai_prefilter",
        "genre": "prepared_question", "label_a1": "", "label_a2": "", "notes": "",
        "pii_flag": "",
        "ai_scope_status": a["scope_status"].values,
        "ai_category": a["category"].values,
        "orig_meta": (a["source_domain"] + "/" + a["source_subdomain"] + "/" + a["source_intent"]).values,
    })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} questions -> {args.out}")
    print("AI pre-labels (hidden from annotators):", out["ai_scope_status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
