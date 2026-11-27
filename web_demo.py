"""
web_demo.py - веб-демо классификатора (без дополнительных библиотек).

Запуск (из папки проекта):
    source .venv/bin/activate
    python web_demo.py                       # http://127.0.0.1:8000
    python web_demo.py --model model_final.joblib --port 8000
    python web_demo.py --no-retrain          # исправления сохраняются, но модель не дообучается

На странице: ввести сообщение -> модель показывает категорию и уверенность по всем
пяти классам -> «Верно» или выбрать правильную категорию. Исправления пишутся в
feedback.csv (как в режиме --feedback), и модель сразу дообучается.
"""
import argparse
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kazakh_classifier as kc  # noqa: E402

LOCK = threading.Lock()
STATE = {}


def explain_data(pipe, text, k=6):
    feats, clf = pipe.named_steps["features"], pipe.named_steps["clf"]
    x = feats.transform([text])
    names = feats.get_feature_names_out()
    pred = clf.predict(x)[0]
    coef = clf.coef_[list(clf.classes_).index(pred)]
    idx = x.nonzero()[1]
    contrib = sorted(((float(x[0, j] * coef[j]), names[j]) for j in idx), reverse=True)
    words = [(n.split("__", 1)[1], round(v, 3)) for v, n in contrib if n.startswith("word__") and v > 0][:k]
    chars = [(n.split("__", 1)[1], round(v, 3)) for v, n in contrib if n.startswith("char__") and v > 0][:k]
    word_vec = dict(feats.transformer_list)["word"]
    unseen = [t for t in word_vec.build_analyzer()(text) if " " not in t and t not in word_vec.vocabulary_]
    return dict(words=words, chars=chars, unseen=unseen)


def predict(text):
    pipe = STATE["pipe"]
    probs = pipe.predict_proba([text])[0]
    order = np.argsort(probs)[::-1]
    return dict(
        label=pipe.classes_[order[0]],
        confidence=float(probs[order[0]]),
        probs={c: float(p) for c, p in zip(pipe.classes_, probs)},
        explain=explain_data(pipe, text),
    )


def feedback(text, correct):
    args = STATE["args"]
    pipe = STATE["pipe"]
    r = kc.classify(pipe, [text])[0]
    if correct == "OUT_OF_SCOPE":
        kc.save_feedback(args.feedback, text, "", "OUT_OF_SCOPE", r, args.model)
        return dict(saved=True, retrained=False, message="Сохранено как «вне тем» (в обучение не идёт).")
    kc.save_feedback(args.feedback, text, correct, "CLEAR", r, args.model)
    if correct == r["label"]:
        return dict(saved=True, retrained=False, message="Сохранено как верный ответ.")
    if args.no_retrain:
        return dict(saved=True, retrained=False, message=f"Сохранено: правильно {correct}. Дообучение выключено.")
    out = kc.retrain(SimpleNamespace(model=args.model, feedback_weight=None), args.feedback)
    if not out:
        return dict(saved=True, retrained=False, message="Сохранено, но обучающие файлы не найдены - дообучение пропущено.")
    STATE["pipe"], meta = out
    after = predict(text)
    return dict(saved=True, retrained=True, after=after, n_feedback=meta.get("n_feedback"),
                message=f"Модель дообучена ({meta.get('n_feedback')} примеров обратной связи). "
                        f"Теперь эта фраза -> {after['label']} ({after['confidence']:.0%}).")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            text = (req.get("text") or "").strip()
            if not text:
                return self._send(400, json.dumps({"error": "пустое сообщение"}), "application/json")
            with LOCK:
                if self.path == "/api/predict":
                    res = predict(text)
                elif self.path == "/api/feedback":
                    label = req.get("label")
                    if label not in kc.FB_KEYS.values() and label != "OUT_OF_SCOPE":
                        return self._send(400, json.dumps({"error": "неизвестная категория"}), "application/json")
                    res = feedback(text, label)
                else:
                    return self._send(404, json.dumps({"error": "not found"}), "application/json")
            self._send(200, json.dumps(res, ensure_ascii=False), "application/json")
        except Exception as e:  # show the error on the page instead of a silent failure
            self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False), "application/json")

    def log_message(self, fmt, *a):
        pass


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Классификатор обращений</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e4e2dc;--accent:#0f6e5c;--accent-soft:#e3f1ed;
--ORDER:#3b6fd4;--DELIVERY:#c77a12;--PAYMENT:#7a4cc2;--REFUND:#c2414b;--ACCOUNT:#2f8a5b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:860px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin-bottom:16px}
textarea{width:100%;min-height:90px;resize:vertical;font:inherit;font-size:18px;padding:12px 14px;border:1px solid var(--line);border-radius:10px;outline:none}
textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:12px}
button{font:inherit;cursor:pointer;border-radius:10px;border:1px solid var(--line);background:#fff;padding:9px 16px}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
button:disabled{opacity:.5;cursor:default}
.hint{color:var(--muted);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{font-size:13px;padding:4px 10px;border-radius:999px;background:var(--bg);border:1px solid var(--line)}
.result-head{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.badge{font-size:22px;font-weight:700;color:#fff;padding:6px 14px;border-radius:10px}
.conf{font-size:15px;color:var(--muted)}
.low{color:#b3541e;font-weight:600}
.bars{margin-top:16px;display:grid;gap:6px}
.bar{display:grid;grid-template-columns:150px 1fr 48px;gap:10px;align-items:center;font-size:14px}
.track{height:10px;background:var(--bg);border-radius:6px;overflow:hidden}
.fill{height:100%;border-radius:6px;transition:width .4s}
.num{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}
h3{font-size:15px;margin:18px 0 8px}
.fb{display:flex;flex-wrap:wrap;gap:8px}
.fb button{border-width:2px}
.ok{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600}
.msg{margin-top:12px;padding:10px 12px;border-radius:10px;background:var(--accent-soft);color:#0b4f42}
.msg.err{background:#fbe9e9;color:#8a1f1f}
.why{font-size:14px;color:var(--muted)}
.why code{background:var(--bg);padding:1px 6px;border-radius:6px;color:var(--ink)}
table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:7px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:500}
.tag{font-size:12px;font-weight:600;color:#fff;padding:2px 8px;border-radius:6px;white-space:nowrap}
.stats{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;color:var(--muted);margin-bottom:8px}
.stats b{color:var(--ink);font-size:18px}
@media (max-width:560px){.bar{grid-template-columns:100px 1fr 40px}}
</style></head><body><div class="wrap">
<h1>Классификатор обращений на казахском</h1>
<p class="sub">Напишите сообщение клиента (можно без казахских букв или с русскими словами) — модель определит категорию.</p>

<div class="card">
  <textarea id="text" placeholder="Например: Тапсырысым қайда? / толем отпей жатыр"></textarea>
  <div class="row"><button class="primary" id="go">Определить категорию</button>
  <span class="hint">Ctrl/⌘ + Enter</span></div>
  <div class="chips" id="examples"></div>
</div>

<div class="card" id="result" hidden>
  <div class="result-head"><span class="badge" id="label"></span><span class="conf" id="conf"></span></div>
  <div class="bars" id="bars"></div>
  <h3>Модель ответила верно?</h3>
  <div class="fb" id="fb"></div>
  <div class="msg" id="msg" hidden></div>
  <h3>Почему такой ответ</h3>
  <div class="why" id="why"></div>
</div>

<div class="card" id="histcard" hidden>
  <div class="stats"><span>Проверено: <b id="s-n">0</b></span><span>Верно: <b id="s-ok">0</b></span><span>Исправлено: <b id="s-fix">0</b></span></div>
  <table><thead><tr><th>Сообщение</th><th>Модель</th><th>Правильно</th></tr></thead><tbody id="hist"></tbody></table>
</div>
</div>
<script>
const CATS={ORDER:"Заказ · Тапсырыс",DELIVERY:"Доставка · Жеткізу",PAYMENT:"Оплата · Төлем",REFUND:"Возврат · Қайтару",ACCOUNT:"Аккаунт"};
const EX=["Тапсырысым қайда?","толем отпей жатыр","Курьер әлі келмеді","акшамды кашан кайтарасыздар","паролымды умытып калдым"];
const $=id=>document.getElementById(id);
const color=c=>`var(--${c})`;
let cur=null, hist=[];
EX.forEach(e=>{const b=document.createElement("button");b.className="chip";b.textContent=e;b.onclick=()=>{$("text").value=e;run()};$("examples").append(b)});
async function api(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
function show(res){
  $("label").textContent=res.label;$("label").style.background=color(res.label);
  const c=Math.round(res.confidence*100);
  $("conf").innerHTML=CATS[res.label]+" — уверенность "+c+"%"+(c<50?' <span class="low">· низкая, лучше передать оператору</span>':"");
  $("bars").innerHTML=Object.entries(res.probs).sort((a,b)=>b[1]-a[1]).map(([k,v])=>
   `<div class="bar"><span>${k}</span><div class="track"><div class="fill" style="width:${(v*100).toFixed(1)}%;background:${color(k)}"></div></div><span class="num">${Math.round(v*100)}%</span></div>`).join("");
  const e=res.explain;
  const w=e.words.length?e.words.map(x=>`<code>${x[0]}</code>`).join(" "):"—";
  const ch=e.chars.length?e.chars.map(x=>`<code>${x[0].replace(/ /g,"␣")}</code>`).join(" "):"—";
  $("why").innerHTML=`Слова за ${res.label}: ${w}<br>Кусочки слов: ${ch}<br>Незнакомые модели слова: ${e.unseen.length?e.unseen.map(x=>`<code>${x}</code>`).join(" "):"нет"}`;
}
function buttons(){
  $("fb").innerHTML="";
  const ok=document.createElement("button");ok.className="ok";ok.textContent="✓ Верно";ok.onclick=()=>send(cur.label);$("fb").append(ok);
  Object.keys(CATS).filter(k=>k!==cur.label).forEach(k=>{const b=document.createElement("button");b.textContent="Правильно: "+k;b.style.borderColor=color(k);b.style.color=color(k);b.onclick=()=>send(k);$("fb").append(b)});
  const o=document.createElement("button");o.textContent="Вне тем";o.onclick=()=>send("OUT_OF_SCOPE");$("fb").append(o);
}
async function run(){
  const t=$("text").value.trim();if(!t)return;$("go").disabled=true;
  try{const res=await api("/api/predict",{text:t});cur={text:t,...res};show(res);buttons();$("msg").hidden=true;$("result").hidden=false}
  catch(e){alertMsg(e.message)}finally{$("go").disabled=false}
}
async function send(label){
  document.querySelectorAll("#fb button").forEach(b=>b.disabled=true);
  try{const r=await api("/api/feedback",{text:cur.text,label});$("msg").className="msg";$("msg").textContent=r.message;$("msg").hidden=false;
    hist.unshift({text:cur.text,pred:cur.label,truth:label});renderHist();if(r.after)show(r.after);}
  catch(e){alertMsg(e.message)}
}
function alertMsg(m){$("result").hidden=false;$("msg").className="msg err";$("msg").textContent="Ошибка: "+m;$("msg").hidden=false}
function tag(c){return c==="OUT_OF_SCOPE"?"вне тем":`<span class="tag" style="background:${color(c)}">${c}</span>`}
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function renderHist(){
  $("histcard").hidden=false;
  $("s-n").textContent=hist.length;$("s-ok").textContent=hist.filter(h=>h.pred===h.truth).length;$("s-fix").textContent=hist.filter(h=>h.pred!==h.truth).length;
  $("hist").innerHTML=hist.map(h=>`<tr><td>${esc(h.text)}</td><td>${tag(h.pred)}</td><td>${h.pred===h.truth?"✓":tag(h.truth)}</td></tr>`).join("");
}
$("go").onclick=run;
$("text").addEventListener("keydown",e=>{if(e.key==="Enter"&&(e.metaKey||e.ctrlKey))run()});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_final.joblib")
    ap.add_argument("--feedback", default="feedback.csv")
    ap.add_argument("--no-retrain", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    STATE["args"] = args
    STATE["pipe"] = kc.load_model(args.model)
    url = f"http://127.0.0.1:{args.port}"
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Модель: {args.model}   обратная связь: {args.feedback}")
    print(f"Откройте {url}   (остановить: Ctrl+C)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")


if __name__ == "__main__":
    main()
