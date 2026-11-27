#!/usr/bin/env python3
"""
label_tool.py - minimal terminal annotation tool (pandas only).

Workflow
--------
  # each annotator labels their OWN copy of the candidates file
  cp candidates_random.csv cand_a1.csv;  cp candidates_random.csv cand_a2.csv
  python label_tool.py annotate   --file cand_a1.csv --annotator a1
  python label_tool.py annotate   --file cand_a2.csv --annotator a2
  # bring annotator 2's labels into annotator 1's file
  python label_tool.py merge      --file cand_a1.csv --other cand_a2.csv --annotator a2
  python label_tool.py stats      --file cand_a1.csv
  python label_tool.py adjudicate --file cand_a1.csv            # sets status / category

The annotator sees only the id and the text - never the source, rating, found_via
or the other annotator's label. Progress is saved after every answer; quit any time
with q and continue later with the same command.
"""
import argparse
import os
import sys
import textwrap

import pandas as pd

LABELS = ["ORDER", "DELIVERY", "PAYMENT", "REFUND", "ACCOUNT"]
KEYS = {"1": "ORDER", "2": "DELIVERY", "3": "PAYMENT", "4": "REFUND", "5": "ACCOUNT",
        "6": "MULTI", "7": "AMBIGUOUS", "0": "OUT_OF_SCOPE"}

HELP = """
  1 ORDER     оформление/изменение/отмена заказа; статус, задержка, «где мой заказ»
              (речь о КОНКРЕТНОМ своём заказе)
  2 DELIVERY  способы, зоны, стоимость, общие сроки доставки, пункты выдачи
              (общий вопрос, без конкретного заказа)
  3 PAYMENT   способы оплаты, оплата не проходит, двойное списание,
              деньги списали, а заказа нет (даже если просят вернуть деньги)
  4 REFUND    вернуть деньги за отменённый/возвращённый заказ, условия и статус возврата
  5 ACCOUNT   регистрация, вход, СМС-код, пароль, изменение/удаление профиля
              (НЕ банковский счёт)
  6 MULTI     несколько разных запросов из этих пяти тем
  7 AMBIGUOUS тема из пяти, но категорию по тексту не определить
  0 OUT_OF_SCOPE  качество товара, брак, грубый курьер, похвала, бонусы, не по теме,
              не казахский текст
  ---------------------------------------------------------------------------
  p  пометить «есть персональные данные» (замаскировать потом)    n  заметка
  s  пропустить (вернуться позже)    b  назад    h  эта справка    q  выход
"""


def setup_console():
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def load(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def save(df, path):
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)                       # atomic: no half-written file on crash


def ensure(df, *cols):
    for c in cols:
        if c not in df.columns:
            df[c] = ""


def show(i, df, extra=""):
    print("\n" + "=" * 78)
    print(f"id: {df.at[i, 'id']}   {extra}")
    print("-" * 78)
    for line in str(df.at[i, "text_kk"]).splitlines() or [""]:
        print(textwrap.fill(line, width=78) if line else "")
    print("-" * 78)


# ---------------------------------------------------------------- annotate
def cmd_annotate(args):
    df = load(args.file)
    col, note_col = f"label_{args.annotator}", f"note_{args.annotator}"
    ensure(df, col, note_col, "pii_flag")
    todo = [i for i in df.index if df.at[i, col] == ""]
    if args.only_ai_candidates:
        # only what matters: items the other annotator (e.g. the AI) put into one of the
        # five topics, plus the blind prefilter check sample. The other label stays hidden.
        other = "label_a2" if args.annotator == "a1" else "label_a1"
        ensure(df, other, "prefilter")
        todo = [i for i in todo
                if df.at[i, other] not in ("", "OUT_OF_SCOPE") or df.at[i, "prefilter"] == "drop_check"]
        print(f"Режим --only-ai-candidates: к разметке {len(todo)} отзывов.")
    if args.shuffle:
        todo = list(pd.Series(todo).sample(frac=1, random_state=args.seed))
    total = len(df)
    print(HELP)
    pos = 0
    while pos < len(todo):
        i = todo[pos]
        done = int((df[col] != "").sum())
        flag = "  [PII]" if df.at[i, "pii_flag"] == "yes" else ""
        show(i, df, f"[{done}/{total} размечено]{flag}")
        ans = input("метка (1-7, 0, p n s b h q): ").strip().lower()
        if ans in KEYS:
            df.at[i, col] = KEYS[ans]
            save(df, args.file)
            pos += 1
        elif ans == "b":
            if pos > 0:
                pos -= 1
                df.at[todo[pos], col] = ""
                save(df, args.file)
        elif ans == "s":
            pos += 1
        elif ans == "p":
            df.at[i, "pii_flag"] = "" if df.at[i, "pii_flag"] == "yes" else "yes"
            save(df, args.file)
        elif ans == "n":
            df.at[i, note_col] = input("заметка: ").strip()
            save(df, args.file)
        elif ans == "h":
            print(HELP)
        elif ans == "q":
            break
        else:
            print("Неизвестная команда, h - справка.")
    left = int((df[col] == "").sum())
    print(f"\nСохранено в {args.file}. Не размечено: {left}.")


# ---------------------------------------------------------------- merge
def cmd_merge(args):
    main, other = load(args.file), load(args.other)
    col, note_col = f"label_{args.annotator}", f"note_{args.annotator}"
    ensure(main, col, note_col, "pii_flag")
    ensure(other, col, note_col, "pii_flag")
    o = other.set_index("id")
    n = 0
    for i in main.index:
        rid = main.at[i, "id"]
        if rid in o.index and o.at[rid, col] != "":
            main.at[i, col] = o.at[rid, col]
            main.at[i, note_col] = o.at[rid, note_col]
            if o.at[rid, "pii_flag"] == "yes":
                main.at[i, "pii_flag"] = "yes"
            n += 1
    save(main, args.file)
    print(f"Merged {n} labels of {args.annotator} from {args.other} into {args.file}.")


# ---------------------------------------------------------------- stats
def kappa_report(df):
    both = df[(df["label_a1"] != "") & (df["label_a2"] != "")]
    if len(both) < 10:
        print("Двойная разметка: меньше 10 строк, kappa не считается.")
        return
    from sklearn.metrics import cohen_kappa_score
    a1, a2 = both["label_a1"], both["label_a2"]
    print(f"Двойная разметка: {len(both)} строк, совпадение {(a1 == a2).mean():.1%}, "
          f"Cohen's kappa (все метки) {cohen_kappa_score(a1, a2):.3f}")
    clear = both[a1.isin(LABELS) & a2.isin(LABELS)]
    if len(clear) >= 10:
        print(f"  только где оба выбрали одну из пяти категорий: {len(clear)} строк, "
              f"kappa {cohen_kappa_score(clear['label_a1'], clear['label_a2']):.3f}")
    print(pd.crosstab(a1, a2, rownames=["a1"], colnames=["a2"]).to_string())


def cmd_stats(args):
    df = load(args.file)
    ensure(df, "label_a1", "label_a2", "status", "category")
    print(f"Строк: {len(df)}")
    for c in ("label_a1", "label_a2"):
        print(f"\n{c}: размечено {int((df[c] != '').sum())}")
        print(df.loc[df[c] != "", c].value_counts().to_string())
    if (df["status"] != "").any():
        print("\nПосле согласования (status):")
        print(df.loc[df["status"] != "", "status"].value_counts().to_string())
        print("CLEAR по категориям:")
        print(df.loc[df["status"] == "CLEAR", "category"].value_counts()
              .reindex(LABELS, fill_value=0).to_string())
    print()
    kappa_report(df)


# ---------------------------------------------------------------- adjudicate
def ask(prompt, allowed):
    while True:
        a = input(prompt).strip().lower()
        if a in allowed:
            return a
        print("  Такой клавиши нет. 1 ORDER  2 DELIVERY  3 PAYMENT  4 REFUND  5 ACCOUNT  "
              "6 MULTI  7 AMBIGUOUS  0 вне тем  (q - выход)")


def cmd_adjudicate(args):
    df = load(args.file)
    ensure(df, "label_a1", "label_a2", "status", "category", "secondary_category", "adjudicated")
    kappa_report(df)
    cat_keys = {k: v for k, v in KEYS.items() if v in LABELS}
    for i in df.index:
        if df.at[i, "adjudicated"] and not args.redo:
            continue
        a1, a2 = df.at[i, "label_a1"], df.at[i, "label_a2"]
        if a1 and a2:
            if a1 == a2:
                final, how = a1, "agree"
            else:
                show(i, df, "РАСХОЖДЕНИЕ")
                print(f"  a1: {a1}    a2: {a2}")
                for k in ("note_a1", "note_a2"):
                    if k in df.columns and df.at[i, k]:
                        print(f"  {k}: {df.at[i, k]}")
                key = ask("итоговая метка (1-7, 0; q - выход): ", set(KEYS) | {"q"})
                if key == "q":
                    break
                final, how = KEYS[key], "resolved"
        elif (a1 or a2) and args.allow_single:
            final, how = a1 or a2, "single"
        else:
            continue

        df.at[i, "secondary_category"] = ""
        if final in LABELS:
            df.at[i, "status"], df.at[i, "category"] = "CLEAR", final
        elif final == "MULTI":
            show(i, df, "MULTI: укажите основную и вторую категорию")
            for k in ("note_a1", "note_a2"):
                if k in df.columns and df.at[i, k]:
                    print(f"  {k}: {df.at[i, k]}")
            p = ask("основная (1-5): ", set(cat_keys))
            s = ask("вторая   (1-5): ", set(cat_keys) - {p})
            df.at[i, "status"], df.at[i, "category"] = "MULTI", cat_keys[p]
            df.at[i, "secondary_category"] = cat_keys[s]
        else:
            df.at[i, "status"], df.at[i, "category"] = final, ""
        df.at[i, "adjudicated"] = how
        save(df, args.file)

    print(f"\nСохранено в {args.file}.")
    print(df.loc[df["status"] != "", "status"].value_counts().to_string())
    waiting = int(((df["label_a1"] == "") ^ (df["label_a2"] == "")).sum())
    if waiting and not args.allow_single:
        print(f"{waiting} строк размечены только одним человеком - пропущены "
              "(добавьте --allow-single, если так и задумано).")


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("annotate")
    a.add_argument("--file", required=True)
    a.add_argument("--annotator", required=True, choices=["a1", "a2"])
    a.add_argument("--shuffle", action="store_true")
    a.add_argument("--only-ai-candidates", action="store_true",
                   help="label only items the other annotator marked in-topic + the drop_check sample")
    a.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--file", required=True)
    m.add_argument("--other", required=True)
    m.add_argument("--annotator", required=True, choices=["a1", "a2"])
    s = sub.add_parser("stats")
    s.add_argument("--file", required=True)
    j = sub.add_parser("adjudicate")
    j.add_argument("--file", required=True)
    j.add_argument("--allow-single", action="store_true")
    j.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    {"annotate": cmd_annotate, "merge": cmd_merge, "stats": cmd_stats,
     "adjudicate": cmd_adjudicate}[args.cmd](args)


if __name__ == "__main__":
    main()
