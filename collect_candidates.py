#!/usr/bin/env python3
"""
collect_candidates.py - draw candidate messages for annotation from public Kazakh datasets.

Sources
-------
kazsandra  KazSAnDRA (ISSAI, Nazarbayev University; CC BY 4.0, cite Yeshpanov & Varol, 2024):
           180,064 real Kazakh reviews from four domains (appstore, market, mapping,
           bookstore) with 1-5 ratings; includes code-switching and Latin script.
           Gated on Hugging Face: open https://huggingface.co/datasets/issai/kazsandra,
           accept the conditions, then log in once:  hf auth login
           (older huggingface_hub versions:  huggingface-cli login).
           Alternative without Hugging Face: --local with the CSV/ZIP files from
           https://github.com/IS2AI/KazSAnDRA (score-classification files, labels 0-4,
           so add --label-offset 1).
mangi      mangi-llm/kazakh-customer-support-qa (CC BY 4.0): 406 prepared questions.
           NOT real customer messages -> external evaluation set only, never mixed
           into the real dev/test data.

Modes (kazsandra)
-----------------
random     category-neutral sampling: only domain, rating and length filters.
           Use this for everything that may end up in the test set.
keywords   balanced keyword search over all five categories, to find more examples
           of rare categories for TRAINING. found_via records the matched keyword;
           prepare_real_data.py --test-eligible-regex "^random" keeps these out of test.

Examples
--------
  python collect_candidates.py kazsandra --mode random --domains market,appstore \
      --max-rating 3 --min-words 5 --n 1500 --out candidates_random.csv
  python collect_candidates.py kazsandra --mode keywords --per-category 80 \
      --exclude candidates_random.csv --out candidates_kw.csv
  python collect_candidates.py mangi --out mangi_candidates.csv

The output has the annotation schema (text_kk, category, source, source_url, id, status,
...). Annotate it with label_tool.py; the tool never shows found_via, domain or rating.
"""
import argparse
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

COLUMNS = ["text_kk", "category", "source", "source_url", "id", "status",
           "secondary_category", "group_id", "found_via", "script", "code_switch",
           "genre", "collected_on", "label_a1", "label_a2", "notes", "pii_flag"]
KAZSANDRA_URL = "https://huggingface.co/datasets/issai/kazsandra"
MANGI_URL = "https://huggingface.co/datasets/mangi-llm/kazakh-customer-support-qa"

KK_FOLD = str.maketrans("әғқңөұүһі", "агкноуухи")

# Stems matched after lowercasing and folding Kazakh letters (so «жеткіз» also
# matches «жеткиз»). Deliberately broad and roughly equal in size per category.
# Edit freely - these only steer what annotators look at; they are NOT labels.
KEYWORDS = {
    "ORDER": ["тапсырыс", "заказ", "болдырма", "отмен"],
    "DELIVERY": ["жеткіз", "доставк", "курьер", "пункт выдач", "постамат"],
    "PAYMENT": ["төле", "оплат", "екі рет", "списа", "транзакц"],
    "REFUND": ["қайтар", "возврат", "вернит", "ақшамды"],
    "ACCOUNT": ["аккаунт", "кіре алмай", "пароль", "құпия сөз", "құпиясөз", "тіркел", "код келмей"],
}


def fold(text):
    return str(text).lower().translate(KK_FOLD)


def norm(text):
    t = fold(text)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def detect_script(text):
    has_kk = bool(re.search(r"[әғқңөұүһіӘҒҚҢӨҰҮҺІ]", text))
    has_cyr = bool(re.search(r"[а-яА-ЯёЁ]", text)) or has_kk
    has_lat = bool(re.search(r"[a-zA-Z]", text))
    if has_cyr and has_lat:
        return "mixed"
    if has_lat:
        return "latin"
    if has_cyr:
        return "cyrillic" if has_kk else "cyrillic_no_kk_letters"
    return ""


def load_kazsandra(args):
    if args.local:
        frames = [pd.read_csv(p) for p in args.local]          # pandas reads single-file ZIPs
        df = pd.concat(frames, ignore_index=True)
        df["label"] = pd.to_numeric(df["label"], errors="coerce") + args.label_offset
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset("issai/kazsandra", "full")
        except Exception as e:                                  # gated / not logged in / offline
            sys.exit(
                f"Could not load issai/kazsandra from Hugging Face:\n  {e}\n"
                f"1) open {KAZSANDRA_URL} and accept the conditions;\n"
                "2) run `hf auth login` (or `huggingface-cli login`) with a read token;\n"
                "or download the files from https://github.com/IS2AI/KazSAnDRA and use --local.")
        df = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)

    missing = {"custom_id", "text", "label", "domain"} - set(df.columns)
    if missing:
        sys.exit(f"Unexpected KazSAnDRA format, missing columns: {missing}")
    df = df.drop_duplicates("custom_id").copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["domain"] = df["domain"].astype(str).str.strip().str.lower()
    df["rating"] = pd.to_numeric(df["label"], errors="coerce")
    print(f"KazSAnDRA loaded: {len(df)} reviews. Domains: {df['domain'].value_counts().to_dict()}")
    return df


def excluded(paths):
    ids, texts = set(), set()
    for p in paths or []:
        e = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        ids |= set(e.get("id", []))
        texts |= set(e["text_kk"].map(norm)) if "text_kk" in e.columns else set()
    return ids, texts


def to_schema(df, source, source_url, found_via, genre, id_prefix, id_col):
    out = pd.DataFrame({
        "text_kk": df["text"].values,
        "category": "", "source": source, "source_url": source_url,
        "id": [f"{id_prefix}{x}" for x in df[id_col].values],
        "status": "", "secondary_category": "",
        "group_id": "", "found_via": found_via,
        "script": [detect_script(t) for t in df["text"].values],
        "code_switch": "", "genre": genre,
        "collected_on": date.today().isoformat(),
        "label_a1": "", "label_a2": "", "notes": "", "pii_flag": "",
    })
    out["group_id"] = out["id"]
    extra = [c for c in ("domain", "rating", "orig_meta") if c in df.columns]
    for c in extra:
        out[c] = df[c].values
    return out[COLUMNS + extra]


def cmd_kazsandra(args):
    df = load_kazsandra(args)
    domains = [d.strip().lower() for d in args.domains.split(",")]
    df = df[df["domain"].isin(domains)]
    if args.max_rating:
        df = df[df["rating"] <= args.max_rating]
    df = df[df["text"].str.split().str.len() >= args.min_words]
    df = df.assign(_norm=df["text"].map(norm)).drop_duplicates("_norm")

    ex_ids, ex_texts = excluded(args.exclude)
    df = df[~("ks_" + df["custom_id"].astype(str)).isin(ex_ids) & ~df["_norm"].isin(ex_texts)]
    print(f"After filters (domains={domains}, max_rating={args.max_rating}, "
          f"min_words={args.min_words}, exclusions): {len(df)} reviews")

    filt = f"domains={'+'.join(domains)};max_rating={args.max_rating};min_words={args.min_words}"
    if args.mode == "random":
        pick = df.sample(n=min(args.n, len(df)), random_state=args.seed)
        found = f"random:seed={args.seed};{filt}"
        out = to_schema(pick, "", KAZSANDRA_URL, found, "review", "ks_", "custom_id")
        out["source"] = "kazsandra_" + pick["domain"].values
    else:
        folded = df["text"].map(fold)
        chosen, rows = set(), []
        for cat, stems in KEYWORDS.items():
            fstems = [fold(s) for s in stems]
            hit = folded.apply(lambda t: next((s for s in fstems if s in t), None))
            cand = df[hit.notna() & ~df["custom_id"].isin(chosen)]
            cand = cand.sample(n=min(args.per_category, len(cand)), random_state=args.seed)
            chosen |= set(cand["custom_id"])
            part = to_schema(cand, "", KAZSANDRA_URL, "", "review", "ks_", "custom_id")
            part["source"] = "kazsandra_" + cand["domain"].values
            part["found_via"] = [f"kw:{cat}:{hit[i]};{filt}" for i in cand.index]
            rows.append(part)
            print(f"  keywords {cat}: {int(hit.notna().sum())} matches, took {len(cand)}")
        out = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=args.seed)
    write(out, args.out)


def cmd_mangi(args):
    try:
        from datasets import load_dataset
        df = load_dataset("mangi-llm/kazakh-customer-support-qa", split="train").to_pandas()
    except Exception as e:
        sys.exit(f"Could not load mangi-llm/kazakh-customer-support-qa: {e}")
    df = df.rename(columns={"question": "text"})
    df["orig_meta"] = df["domain"] + "/" + df["subdomain"] + "/" + df["intent"]
    out = to_schema(df, "mangi-llm", MANGI_URL, "mangi_all", "prepared_question", "mg_", "id")
    write(out, args.out)


def write(out, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} candidates -> {path}")
    print(out["script"].value_counts().to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="source", required=True)

    k = sub.add_parser("kazsandra")
    k.add_argument("--mode", choices=["random", "keywords"], default="random")
    k.add_argument("--domains", default="market,appstore")
    k.add_argument("--max-rating", type=int, default=None, help="e.g. 3 keeps ratings 1-3")
    k.add_argument("--min-words", type=int, default=4)
    k.add_argument("--n", type=int, default=1000, help="random mode: number of candidates")
    k.add_argument("--per-category", type=int, default=60, help="keywords mode")
    k.add_argument("--exclude", nargs="*", help="candidate CSVs already drawn (avoid repeats)")
    k.add_argument("--local", nargs="*", help="local KazSAnDRA CSV/ZIP files instead of HF")
    k.add_argument("--label-offset", type=int, default=0, help="1 for GitHub SC files (0-4)")
    k.add_argument("--seed", type=int, default=42)
    k.add_argument("--out", required=True)

    m = sub.add_parser("mangi")
    m.add_argument("--out", required=True)

    args = ap.parse_args()
    cmd_kazsandra(args) if args.source == "kazsandra" else cmd_mangi(args)


if __name__ == "__main__":
    main()
