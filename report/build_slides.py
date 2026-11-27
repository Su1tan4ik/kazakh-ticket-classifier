"""Builds report/Kazakh_Ticket_Classification_Slides.pptx (python-pptx), 12 slides with speaker notes."""
import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "Kazakh_Ticket_Classification_Slides.pptx")

INK = RGBColor(0x14, 0x14, 0x12)
INK2 = RGBColor(0x52, 0x51, 0x4E)
ACCENT = RGBColor(0x2A, 0x78, 0xD6)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
SOFT = RGBColor(0xEE, 0xF4, 0xFC)
LINE = RGBColor(0xE4, 0xE2, 0xDC)
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
TOTAL = 12


def text(slide, x, y, w, h, content, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.1):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = content if isinstance(content, list) else [content]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        runs = line if isinstance(line, list) else [(line, bold, color)]
        for seg in runs:
            if isinstance(seg, str):
                seg = (seg, bold, color)
            r = p.add_run()
            r.text = seg[0]
            r.font.size = Pt(size)
            r.font.bold = seg[1]
            r.font.color.rgb = seg[2]
            r.font.name = FONT
    return tb


def bullets(slide, x, y, w, h, items, size=18, gap=10):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.1
        r = p.add_run()
        r.text = "•  "
        r.font.size = Pt(size)
        r.font.color.rgb = ACCENT
        r.font.name = FONT
        parts = it if isinstance(it, tuple) else ("", it)
        if parts[0]:
            r = p.add_run()
            r.text = parts[0]
            r.font.bold = True
            r.font.size = Pt(size)
            r.font.color.rgb = INK
            r.font.name = FONT
        r = p.add_run()
        r.text = parts[1]
        r.font.size = Pt(size)
        r.font.color.rgb = INK
        r.font.name = FONT
    return tb


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def new_slide(n, title, kicker=None, notes=""):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    if kicker:
        text(s, Inches(0.7), Inches(0.4), Inches(11), Inches(0.4), kicker.upper(), size=12,
             color=ACCENT, bold=True)
    text(s, Inches(0.7), Inches(0.72), Inches(12), Inches(0.9), title, size=30, bold=True)
    text(s, Inches(11.6), Inches(6.95), Inches(1.4), Inches(0.35), f"{n} / {TOTAL}", size=11,
         color=INK2, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, big, small, color=ACCENT):
    rect(slide, x, y, w, Inches(1.7), SOFT)
    text(slide, x + Inches(0.25), y + Inches(0.15), w - Inches(0.5), Inches(0.8), big, size=36,
         bold=True, color=color)
    text(slide, x + Inches(0.25), y + Inches(0.95), w - Inches(0.5), Inches(0.7), small, size=13,
         color=INK2)


def table(slide, x, y, w, rows, col_w, size=14, row_h=0.42, bold_row=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(row_h * len(rows)))
    t = shp.table
    for i, cw in enumerate(col_w):
        t.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if r == 0 else (SOFT if r == bold_row else RGBColor(0xFF, 0xFF, 0xFF))
            cell.margin_left = cell.margin_right = Inches(0.08)
            tf = cell.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(val)
            run.font.size = Pt(size)
            run.font.name = FONT
            run.font.bold = r == 0 or r == bold_row
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else INK
    return t


# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
bg.fill.solid()
bg.fill.fore_color.rgb = RGBColor(0x10, 0x2A, 0x4C)
bg.line.fill.background()
text(s, Inches(0.9), Inches(1.0), Inches(11), Inches(0.5), "NLP PROJECT", size=14,
     color=RGBColor(0x86, 0xB6, 0xEF), bold=True)
text(s, Inches(0.9), Inches(2.0), Inches(11.5), Inches(2.0),
     ["Classifying Kazakh Customer", "Support Messages"], size=46, bold=True,
     color=RGBColor(0xFF, 0xFF, 0xFF))
text(s, Inches(0.9), Inches(4.1), Inches(11), Inches(1.0),
     "From synthetic training data to real user text", size=22, color=RGBColor(0xCD, 0xE2, 0xFB))
text(s, Inches(0.9), Inches(5.8), Inches(11), Inches(0.9),
     ["[Your name]  ·  [Course name]", "25 November 2026"], size=16, color=RGBColor(0xCD, 0xE2, 0xFB))
s.notes_slide.notes_text_frame.text = (
    "Hello. My project is a classifier that sorts Kazakh customer-support messages into five categories, "
    "and the main question is how well it works on real user text, not only on clean synthetic data.")

# 2 ---------------------------------------------------------------- task
s = new_slide(2, "Route each Kazakh message to one of five categories", "The task",
              "Five categories. The difficulty is not the categories but the language: users type without "
              "Kazakh letters, make typos and mix in Russian words.")
cats = [("ORDER", "Тапсырысым қайда?"), ("DELIVERY", "Курьер әлі келмеді"),
        ("PAYMENT", "Төлем өтпей жатыр"), ("REFUND", "Ақшамды қашан қайтарасыздар?"),
        ("ACCOUNT", "Құпия сөзді ұмытып қалдым")]
cw = Inches(2.3)
for i, (c, ex) in enumerate(cats):
    x = Inches(0.7) + i * (cw + Inches(0.15))
    rect(s, x, Inches(1.9), cw, Inches(1.6), SOFT)
    text(s, x + Inches(0.2), Inches(2.05), cw, Inches(0.5), c, size=20, bold=True, color=ACCENT)
    text(s, x + Inches(0.2), Inches(2.6), cw - Inches(0.35), Inches(0.9), ex, size=14, color=INK)
text(s, Inches(0.7), Inches(3.9), Inches(12), Inches(0.5), "What real users actually write:", size=18,
     bold=True)
bullets(s, Inches(0.7), Inches(4.45), Inches(12), Inches(2.4), [
    ("No Kazakh letters  ", "«толем отпей жатыр» instead of «төлем өтпей жатыр»"),
    ("Kazakh–Russian mix  ", "«заказым кайда калды, неделя болды»"),
    ("Typos  ", "«карта аркыолы толей алмай жатырмын»"),
], size=18)

# 3 ---------------------------------------------------------------- motivation
s = new_slide(3, "The old model looked perfect – until it saw new text", "Motivation",
              "The previous model was trained on machine-translated Bitext data and scored 100% on its own test. "
              "On 25 new Kazakh support questions from another source it got only 12 right. That gap is what "
              "this project is about.")
stat(s, Inches(0.7), Inches(2.0), Inches(3.8), "146 / 146", "Old SVM on its own synthetic test (100%)")
stat(s, Inches(4.75), Inches(2.0), Inches(3.8), "12 / 25", "Same model on external Kazakh questions (48%)",
     color=ORANGE)
stat(s, Inches(8.8), Inches(2.0), Inches(3.8), "57.6%", "Same model on real KazSAnDRA reviews", color=ORANGE)
bullets(s, Inches(0.7), Inches(4.2), Inches(12), Inches(2.5), [
    "Training data = English Bitext dataset, machine-translated into Kazakh",
    "Synthetic test comes from the same templates as training → scores are inflated",
    ("Question: ", "how do we build and honestly evaluate a model for real Kazakh users?"),
])

# 4 ---------------------------------------------------------------- data fixes
s = new_slide(4, "Step 1 – Audit and fix the synthetic data", "Data",
              "Before training anything, I audited the translated data and found three systematic problems. "
              "All fixes are done by a script that logs every change, and the originals are never modified.")
table(s, Inches(0.7), Inches(1.9), Inches(12), [
    ["Problem", "Example", "Fix"],
    ["“Account” translated as «шот» (bank account)", "алтын шотымды", "18 texts: шот → аккаунт"],
    ["“When will MY order arrive” labelled DELIVERY", "Тапсырысым қашан келеді?", "47 labels → ORDER"],
    ["Template placeholders leak the label", "{{Order Number}} in 62% of ORDER", "Removed in preprocessing"],
], col_w=[4.6, 3.9, 3.5], size=15, row_h=0.6)
text(s, Inches(0.7), Inches(4.8), Inches(12), Inches(1.2),
     ["670 train · 147 validation · 146 test synthetic messages.",
      "65 changes in total, all logged in fix_log.csv and reversible."], size=17, color=INK2)

# 5 ---------------------------------------------------------------- real data
s = new_slide(5, "Step 2 – Collect and label real Kazakh text", "Data",
              "Real support tickets are not public, so I used KazSAnDRA reviews. 1500 random negative reviews, "
              "an AI prefilter whose miss rate was measured blindly at 2%, and human annotation in a tool that "
              "hides the rating and the other annotator's label.")
bullets(s, Inches(0.7), Inches(1.9), Inches(6.4), Inches(4.8), [
    ("Source: ", "KazSAnDRA (180k Kazakh reviews), 1,500 random app-store & marketplace reviews, rating ≤ 3"),
    ("AI prefilter, ", "checked blindly: missed only 2 of 100 dropped reviews (2%)"),
    ("486 reviews labelled; ", "147 clearly in scope"),
    ("Two annotators on 73 items: ", "κ = 0.50 overall, κ = 0.85 on in-scope items"),
    ("Frozen split: ", "88 dev / 59 test, test hash recorded"),
], size=16)
table(s, Inches(7.6), Inches(1.9), Inches(5.0), [
    ["Class", "Clear items"], ["ACCOUNT", "112"], ["PAYMENT", "22"], ["ORDER", "7"], ["DELIVERY", "5"],
    ["REFUND", "1"], ["Out of scope", "331"],
], col_w=[3.0, 2.0], size=15, row_h=0.5)

# 6 ---------------------------------------------------------------- model
s = new_slide(6, "Step 3 – A small, fast, explainable model", "Method",
              "The model is deliberately simple: TF-IDF features plus logistic regression. Two design choices "
              "matter for Kazakh: character n-grams for word endings and typos, and folding Kazakh letters so "
              "that text typed on a Russian keyboard looks the same as standard spelling.")
steps = [("1  Normalise", "lower-case, remove placeholders & numbers,\nә→а  қ→к  ө→о  і→и  ң→н …"),
         ("2  Features", "word 1–2-grams  +\ncharacter 2–5-grams (TF-IDF)"),
         ("3  Classifier", "Logistic Regression\n(probability = confidence)"),
         ("4  Explain", "top words & n-grams\nbehind each decision")]
bw = Inches(2.85)
for i, (h, b) in enumerate(steps):
    x = Inches(0.7) + i * (bw + Inches(0.2))
    rect(s, x, Inches(2.0), bw, Inches(2.1), SOFT)
    text(s, x + Inches(0.2), Inches(2.15), bw, Inches(0.5), h, size=19, bold=True, color=ACCENT)
    text(s, x + Inches(0.2), Inches(2.75), bw - Inches(0.35), Inches(1.3), b, size=14)
bullets(s, Inches(0.7), Inches(4.6), Inches(12), Inches(2.2), [
    ("Character n-grams: ", "тапсырыс / тапсырысым / тапсырысымның share pieces; typos like «паролымлды» still match"),
    ("Letter folding: ", "«төлем өтпей» and «толем отпей» become identical"),
    ("Training takes < 1 second ", "→ the model can retrain live from user feedback"),
], size=16)

# 7 ---------------------------------------------------------------- protocol
s = new_slide(7, "Step 4 – An honest comparison", "Experiments",
              "Seven conditions. All choices were made by cross-validation on the dev set; the test sets were "
              "read once at the end. Every condition is compared to the old model with bootstrap confidence "
              "intervals and McNemar's test on the same messages.")
table(s, Inches(0.7), Inches(1.9), Inches(8.0), [
    ["Cond.", "Features", "Training data"],
    ["OLD", "word", "original synthetic (frozen)"],
    ["B0 / B1", "word", "fixed synthetic"],
    ["E1", "word + char", "fixed synthetic"],
    ["E2", "word", "synthetic + real dev"],
    ["E3", "word + char", "synthetic + real dev"],
    ["E4", "word + char", "real dev only"],
], col_w=[1.4, 2.2, 4.4], size=15, row_h=0.5, bold_row=5)
bullets(s, Inches(9.1), Inches(1.9), Inches(3.9), Inches(4.5), [
    "Choices by CV on dev only",
    "Test read once, after freezing",
    "95% bootstrap CIs",
    "McNemar test vs OLD",
], size=16, gap=14)

# 8 ---------------------------------------------------------------- results
s = new_slide(8, "Result: synthetic scores do not transfer", "Results",
              "Blue bars: synthetic test, all around 0.95. Orange bars: real reviews, around 0.25 to 0.35. "
              "Adding real data helps (E2, E3): accuracy rises from 58 to 81 percent, McNemar p below 0.001. "
              "But always answering ACCOUNT already gives 76 percent, so macro-F1 is the honest metric, and it "
              "stays low because ORDER and DELIVERY have only 2-3 test examples. E4 shows that real data alone "
              "is not enough.")
s.shapes.add_picture(os.path.join(FIG, "fig1_synth_vs_real.png"), Inches(0.6), Inches(1.75), width=Inches(8.0))
stat(s, Inches(8.95), Inches(1.9), Inches(3.9), "58% → 81%", "Real-test accuracy, OLD → E3 (p < 0.001)")
stat(s, Inches(8.95), Inches(3.8), Inches(3.9), "76.3%", "“Always ACCOUNT” baseline – why macro-F1 matters",
     color=ORANGE)
text(s, Inches(0.7), Inches(5.95), Inches(12), Inches(0.9),
     "Real data helps significantly; synthetic data is still needed (E4 collapses to 0.32 on synthetic).",
     size=16, color=INK2)

# 9 ---------------------------------------------------------------- why
s = new_slide(9, "Why? Real users write differently", "Diagnosis",
              "81 percent of words in real reviews never appear in the synthetic training data, versus 4 percent "
              "in the synthetic test. Translated Bitext is long, polite and grammatical; real reviews are short, "
              "emotional, misspelled and mixed with Russian.")
s.shapes.add_picture(os.path.join(FIG, "fig2_oov.png"), Inches(0.6), Inches(1.8), width=Inches(6.8))
text(s, Inches(7.8), Inches(2.0), Inches(5.0), Inches(0.5), "Synthetic (translated)", size=15, bold=True,
     color=ACCENT)
text(s, Inches(7.8), Inches(2.45), Inches(5.0), Inches(1.0),
     "«Төлемге қатысты мәселелер туралы хабарлау үшін көмек алғым келеді»", size=15)
text(s, Inches(7.8), Inches(3.7), Inches(5.0), Inches(0.5), "Real user", size=15, bold=True, color=ORANGE)
text(s, Inches(7.8), Inches(4.15), Inches(5.0), Inches(1.0), "«оплата отпей жатыр, карта дурыс гой»", size=15)
text(s, Inches(0.7), Inches(5.9), Inches(12), Inches(0.9),
     "Similarity to training texts: 0.71 (synthetic test) vs 0.25 (real test).", size=16, color=INK2)

# 10 --------------------------------------------------------------- feedback + demo
s = new_slide(10, "Step 5 – Learning from users: feedback loop & web demo", "Demo",
              "In the web demo the user types a message, sees the category and confidence, and can correct it. "
              "The model retrains in under a second. After 27 feedback examples, accuracy on 50 new code-switched "
              "messages went from 40 to 76 percent, and nothing that was correct before became wrong. "
              "LIVE DEMO: python web_demo.py, try «Төлем өтпей жатыр» then «толем отпей жатыр» - same answer.")
s.shapes.add_picture(os.path.join(FIG, "fig3_feedback.png"), Inches(0.6), Inches(1.75), width=Inches(7.6))
stat(s, Inches(8.6), Inches(1.9), Inches(4.2), "40% → 76%", "50 new code-switched messages, after 27 feedback examples")
stat(s, Inches(8.6), Inches(3.8), Inches(4.2), "95.9% = 95.9%", "Synthetic test with vs without Kazakh letters")
text(s, Inches(0.7), Inches(5.75), Inches(12), Inches(1.1),
     ["0 correct answers became wrong  ·  retraining < 1 s  ·  ",
      [("Live demo: ", True, ACCENT), ("python web_demo.py → http://127.0.0.1:8000", False, INK)]],
     size=16, color=INK2)

# 11 --------------------------------------------------------------- limitations
s = new_slide(11, "Limitations", "Honesty",
              "The main limitations: a small and unbalanced real test, reviews instead of tickets, partial double "
              "annotation, and the code-switching set is a small AI-written diagnostic.")
bullets(s, Inches(0.7), Inches(1.9), Inches(12), Inches(4.8), [
    ("Small real test: ", "59 messages, 45 ACCOUNT; ORDER / DELIVERY / REFUND have 0–3 → wide CIs"),
    ("Proxy data: ", "KazSAnDRA reviews, not real support tickets"),
    ("Annotation: ", "only 73 of 486 items double-labelled (κ = 0.50)"),
    ("Code-switching set: ", "50 AI-written messages – a diagnostic, not a benchmark"),
    ("No out-of-scope class: ", "low-confidence answers (< 50%) should go to a human operator"),
], size=18, gap=14)

# 12 --------------------------------------------------------------- conclusion
s = new_slide(12, "Conclusions", "Summary",
              "To sum up: near-perfect on clean Kazakh and unaffected by missing letters, but synthetic scores "
              "overestimate real performance. Small amounts of real data and user feedback help a lot. "
              "Next: more real tickets for rare classes and an out-of-scope class. Thank you - questions?")
bullets(s, Inches(0.7), Inches(1.9), Inches(7.4), Inches(4.4), [
    ("~96% ", "on clean Kazakh, identical without Kazakh letters"),
    ("Synthetic ≠ real: ", "81% unseen words, real macro-F1 < 0.4"),
    ("Real data helps: ", "88 reviews → accuracy 58% → 81%"),
    ("Feedback helps: ", "27 examples → code-switching 40% → 76%"),
], size=18, gap=14)
rect(s, Inches(8.5), Inches(1.9), Inches(4.3), Inches(2.9), SOFT)
text(s, Inches(8.75), Inches(2.05), Inches(3.9), Inches(0.5), "Next steps", size=18, bold=True, color=ACCENT)
bullets(s, Inches(8.75), Inches(2.6), Inches(3.9), Inches(3.3), [
    "≥ 25 real examples per class",
    "More Kazakh–Russian data",
    "Out-of-scope class",
    "Compare with a Kazakh BERT",
], size=15, gap=8)
text(s, Inches(0.7), Inches(6.3), Inches(12), Inches(0.6), "Thank you!  Questions?", size=22, bold=True,
     color=ACCENT)

prs.save(OUT)
print("saved", OUT)
