#!/usr/bin/env python3
"""
fix_training_data.py - fix two known problems in the translated Bitext data and log every change.

1) ACCOUNT items where the translation used «шот» (bank account) for the user's profile,
   e.g. «алтын шотымды», «премиум-шотты». «шот» -> «аккаунт» (same vowel harmony, so the
   endings stay correct: шотымды -> аккаунтымды, шотқа -> аккаунтқа).
2) delivery_period items that ask when the customer's OWN order will arrive
   ("when will my order arrive"). By the project guideline this is ORDER, not DELIVERY.
   Detected from the English source text; every relabel is written to fix_log.csv so it
   can be checked and reverted by hand.

The original files are never modified. Usage:
    python fix_training_data.py --indir ../NLP_External_Evaluation/prior_data --outdir data/synthetic_fixed
"""
import argparse
import re
from pathlib import Path

import pandas as pd

KK_LETTERS = "А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"
SHOT_RE = re.compile(rf"(?<![{KK_LETTERS}])([Шш])от")
OWN_ORDER_RE = re.compile(
    r"\bmy (order|package|item|purchase|parcel|delivery|product)|order number|\{\{order",
    re.IGNORECASE)


def replace_shot(text):
    return SHOT_RE.sub(lambda m: "Аккаунт" if m.group(1) == "Ш" else "аккаунт", text)


def fix_file(path, log):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["fix_applied"] = ""
    for i, r in df.iterrows():
        changes = []
        if r["category"] == "ACCOUNT" and SHOT_RE.search(str(r["text_kk"])):
            new_text = replace_shot(str(r["text_kk"]))
            log.append(dict(file=path.name, example_id=r.get("example_id", i), change="shot_to_akkaunt",
                            category_before=r["category"], category_after=r["category"],
                            text_en=r.get("text_en", ""), text_kk_before=r["text_kk"], text_kk_after=new_text))
            df.at[i, "text_kk"] = new_text
            changes.append("shot_to_akkaunt")
        if r.get("intent") == "delivery_period" and r["category"] == "DELIVERY" \
                and OWN_ORDER_RE.search(str(r.get("text_en", ""))):
            log.append(dict(file=path.name, example_id=r.get("example_id", i), change="own_order_eta_to_ORDER",
                            category_before="DELIVERY", category_after="ORDER",
                            text_en=r.get("text_en", ""), text_kk_before=df.at[i, "text_kk"],
                            text_kk_after=df.at[i, "text_kk"]))
            df.at[i, "category"] = "ORDER"
            changes.append("own_order_eta_to_ORDER")
        df.at[i, "fix_applied"] = ";".join(changes)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", required=True, help="folder with train_kk.csv, validation_kk.csv, test_kk.csv")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    indir, outdir = Path(args.indir), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    log = []
    for name in ("train_kk.csv", "validation_kk.csv", "test_kk.csv"):
        src = indir / name
        if not src.exists():
            print(f"skip: {src} not found")
            continue
        before = pd.read_csv(src, encoding="utf-8-sig")["category"].value_counts()
        df = fix_file(src, log)
        df.to_csv(outdir / name, index=False, encoding="utf-8-sig")
        after = df["category"].value_counts()
        print(f"{name}: {len(df)} rows, changed {int((df['fix_applied'] != '').sum())}")
        print("   before:", before.to_dict())
        print("   after: ", after.to_dict())

    log_df = pd.DataFrame(log)
    log_df.to_csv(outdir / "fix_log.csv", index=False, encoding="utf-8-sig")
    if len(log_df):
        print("\nChanges by type:", log_df["change"].value_counts().to_dict())
    print(f"Every change is listed in {outdir / 'fix_log.csv'} - skim it and revert any you disagree with "
          f"by editing the category in {outdir}.")


if __name__ == "__main__":
    main()
