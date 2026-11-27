import sys, pandas as pd
sys.path.insert(0, "/Users/sultan/Downloads/kazakh_ticket_project")
from kazakh_classifier import load_model
from sklearn.metrics import accuracy_score, f1_score
P="/Users/sultan/Downloads/kazakh_ticket_project/"

fb=set(pd.read_csv(P+"feedback.csv")["text_kk"].str.strip().str.lower())
sets={
 "Шала (новые 50 фраз)": pd.read_csv(P+"report/eval/codeswitch_test_50.csv"),
 "Чистый: синтетика test_kk": pd.read_csv(P+"data/synthetic_fixed/test_kk.csv"),
 "Чистый: реальные отзывы real_test": pd.read_csv(P+"data/real/real_test.csv"),
}
models={"ДО (.bak)":load_model(P+"model_final.joblib.bak"),"ПОСЛЕ":load_model(P+"model_final.joblib")}
for name,d in sets.items():
    leak=d["text_kk"].str.strip().str.lower().isin(fb).sum()
    labels=sorted(d.category.unique())
    print(f"\n=== {name}  (n={len(d)}, пересечений с feedback: {leak})")
    preds={}
    for mn,m in models.items():
        p=m.predict(d.text_kk.tolist()); preds[mn]=p
        print(f"  {mn:10s} accuracy={accuracy_score(d.category,p):.3f}  macro-F1={f1_score(d.category,p,labels=labels,average='macro',zero_division=0):.3f}")
    per=pd.DataFrame({"true":d.category,"до":preds["ДО (.bak)"],"после":preds["ПОСЛЕ"]})
    print("  по классам (верно до / после / всего):")
    for c,g in per.groupby("true"):
        print(f"    {c:9s} {(g['до']==c).sum():3d} / {(g['после']==c).sum():3d} / {len(g)}")
    if name.startswith("Шала"):
        print("  ошибки модели ПОСЛЕ:")
        for t,y,p in zip(d.text_kk,d.category,preds["ПОСЛЕ"]):
            if y!=p: print(f"    [{y} -> {p}] {t}")
    ch=per[per["до"]!=per["после"]]
    print(f"  изменилось ответов: {len(ch)} (стало верно {((ch['после']==ch['true'])).sum()}, стало неверно {((ch['до']==ch['true'])).sum()})")
