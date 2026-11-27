"""Builds report/Kazakh_Ticket_Classification_Report.docx (python-docx)."""
import os
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "Kazakh_Ticket_Classification_Report.docx")
ACCENT = RGBColor(0x1C, 0x5C, 0xAB)

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)

st = doc.styles["Normal"]
st.font.name = "Arial"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Title", 24)):
    s = doc.styles[name]
    s.font.name = "Arial"
    s.font.size = Pt(size)
    s.font.color.rgb = ACCENT if name != "Title" else RGBColor(0x0B, 0x0B, 0x0B)
    rf = s.element.rPr.rFonts
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
doc.styles["Heading 1"].paragraph_format.space_before = Pt(16)
doc.styles["Heading 2"].paragraph_format.space_before = Pt(10)


def para(text, bold_lead=None, italic=False, size=None, align=None, after=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)
        p.paragraph_format.space_after = Pt(2)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, widths=None, caption=None, bold_rows=()):
    if caption:
        c = para(caption, size=10, after=3)
        c.runs[0].bold = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        shade(cell, "DCE8F7")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            if ri in bold_rows:
                r.bold = True
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width=15.5):
    doc.add_picture(path, width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(caption, italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.paragraph_format.space_after = Pt(10)


# ------------------------------------------------------------------ title page
for _ in range(5):
    doc.add_paragraph()
doc.add_paragraph("Classifying Kazakh Customer Support Messages", style="Title")
para("From synthetic training data to real user text: data cleaning, real-data evaluation "
     "and an interactive feedback loop", size=14, after=30)
para("Student: [Your name]", size=12, after=2)
para("Course: [Course name]", size=12, after=2)
para("Instructor: [Instructor name]", size=12, after=2)
para("Date: 25 November 2026", size=12, after=40)
para("Keywords: Kazakh, text classification, TF-IDF, logistic regression, domain shift, "
     "code-switching, human-in-the-loop", italic=True, size=10)
doc.add_page_break()

# ------------------------------------------------------------------ abstract
doc.add_heading("Abstract", level=1)
para("We build a classifier that routes Kazakh customer messages into five support categories: "
     "ORDER, DELIVERY, PAYMENT, REFUND and ACCOUNT. An earlier model trained on machine-translated "
     "Bitext data scored 96–100% on its own synthetic test set, but only 48% on an external set of "
     "Kazakh support questions. We therefore (1) fixed systematic label and translation errors in the "
     "synthetic data, (2) collected and annotated 486 real Kazakh app-store and marketplace reviews "
     "from KazSAnDRA, (3) compared seven training conditions under a frozen-test protocol with "
     "bootstrap confidence intervals and McNemar tests, and (4) built an interactive feedback loop "
     "and a web demo in which a user corrects wrong answers and the model retrains in under a second.")
para("On the synthetic test, every condition except real-only training reaches macro-F1 ≈ 0.92–0.96. "
     "On the real test (59 reviews), the original model reaches 57.6% accuracy; adding real data "
     "raises this to 81.4% (Linear SVM on synthetic + real data; McNemar p < 0.001), although macro-F1 "
     "stays low (≤ 0.38) because rare classes have only 2–9 test examples. A vocabulary diagnostic "
     "explains the gap: 81% of word tokens in real reviews never occur in the synthetic training data, "
     "versus 4% in the synthetic test. Kazakh text typed without Kazakh-specific letters is handled "
     "identically to standard spelling thanks to letter normalisation. On a small Kazakh–Russian "
     "code-switching set, 27 user feedback examples raised accuracy from 40% to 76% without changing "
     "any synthetic-test prediction.")

# ------------------------------------------------------------------ 1
doc.add_heading("1. Introduction", level=1)
para("Customer support teams in Kazakhstan receive messages in Kazakh, Russian and a mixture of both. "
     "Kazakh is a low-resource language for NLP: there are few public labelled datasets, and real "
     "users often type without Kazakh-specific letters (ә, қ, ө, ү, ұ, і, ғ, ң, һ) because they use a "
     "Russian keyboard, and freely mix in Russian words such as «заказ», «доставка» or «возврат». "
     "A message router must therefore cope with non-standard spelling, typos and code-switching, not "
     "only with the clean literary Kazakh found in translated datasets.")
para("The goal of this project is a lightweight, explainable classifier that assigns a Kazakh message "
     "to one of five categories, together with an honest estimate of how well it works on real text. "
     "Our contributions are:")
bullets([
    ("Data audit and repair: ", "two systematic problems in the translated training data were found and "
     "fixed with a logged, reversible script (65 changed labels or texts)."),
    ("Real evaluation data: ", "486 real Kazakh reviews were annotated; 147 are clearly in scope and were "
     "split into a development set and a frozen test set."),
    ("Controlled comparison: ", "seven training conditions, each compared with the original model "
     "using bootstrap confidence intervals and McNemar's test."),
    ("Human-in-the-loop demo: ", "a command-line and web interface where users confirm or correct "
     "predictions and the model retrains immediately."),
])

doc.add_heading("1.1 Categories", level=2)
table(["Label", "Definition", "Example (Kazakh)"], [
    ["ORDER", "Placing, changing, cancelling or tracking one's own order", "Тапсырысым қайда?"],
    ["DELIVERY", "Delivery options, couriers, pick-up points, general delivery time", "Курьер әлі келмеді"],
    ["PAYMENT", "Payment failures, payment methods, instalments, double charges", "Төлем өтпей жатыр"],
    ["REFUND", "Getting money back, refund status or method", "Ақшамды қашан қайтарасыздар?"],
    ["ACCOUNT", "User profile, login, password, registration, SMS codes", "Құпия сөзді ұмытып қалдым"],
], widths=[2.4, 8.4, 5.6], caption="Table 1. Category definitions.")
para("A question about when the customer's own order will arrive is ORDER; a general question about "
     "delivery options or times is DELIVERY. ACCOUNT means the user's profile, not a bank account.",
     size=10)

# ------------------------------------------------------------------ 2
doc.add_heading("2. Data", level=1)
doc.add_heading("2.1 Synthetic training data", level=2)
para("The starting point is a subset of the Bitext customer-support dataset (English), machine-translated "
     "into Kazakh with partial AI editing: 670 training, 147 validation and 146 test messages, grouped so "
     "that paraphrases of the same template do not cross splits. Most translations have not been "
     "reviewed by a human. An audit found three problems:")
bullets([
    ("Wrong word for “account”: ", "18 ACCOUNT items translated a user profile as «шот» (bank account). "
     "We replaced «шот» with «аккаунт», which keeps the same vowel harmony so the suffixes stay correct."),
    ("Label inconsistency: ", "47 items asking when the customer's own order will arrive were labelled "
     "DELIVERY. Under our guideline they are ORDER; we relabelled them using the English source text."),
    ("Template leakage: ", "62% of ORDER items contain unfilled placeholders such as {{Order Number}}, "
     "versus 9% of other classes, so a model can learn the placeholder instead of the language. "
     "Placeholders, numbers and URLs are removed during preprocessing."),
])
para("All 65 changes are written to fix_log.csv; the original files are never modified.")

doc.add_heading("2.2 Real data: KazSAnDRA reviews", level=2)
para("Real Kazakh customer-support tickets are not publicly available, so we used KazSAnDRA "
     "(Yeshpanov & Varol, 2024), a corpus of 180,064 Kazakh reviews. We sampled 1,500 reviews at random "
     "from the app-store and marketplace domains, with a rating of at most 3 and at least 5 words. The "
     "sampling did not look at topic, so the test set reflects natural class frequencies.")
para("To reduce annotation effort, an AI prefilter (Claude) marked 386 reviews as potentially relevant and "
     "dropped the rest. To measure what the prefilter missed, a random 100 of the dropped reviews were mixed "
     "back in blind. Humans found only 2 of these 100 in scope (miss rate 2.0%, 95% CI 0.6–7.0%), i.e. about "
     "22 relevant reviews lost among the 1,114 dropped.")
para("Annotation used a terminal tool that shows only the text, never the rating, source or the other "
     "annotator's label. Annotator 2 labelled all 486 reviews; Annotator 1 labelled 73 of them. Agreement on "
     "the 73 double-labelled items was 72.6% (Cohen's κ = 0.50). Most disagreements concerned whether a "
     "review is in scope at all; when both annotators chose one of the five categories, κ = 0.85. "
     "Disagreements were resolved by adjudication.")
table(["Status / class", "Count"], [
    ["Out of scope", "331"], ["Ambiguous / multiple topics", "7 / 1"], ["Clear, in scope", "147"],
    ["   ACCOUNT", "112"], ["   PAYMENT", "22"], ["   ORDER", "7"], ["   DELIVERY", "5"], ["   REFUND", "1"],
], widths=[6, 3], caption="Table 2. Annotated real reviews (n = 486).")
para("The 147 clear items were checked for personal data (e-mails, phone numbers, card numbers and IINs "
     "are masked automatically), exact and near duplicates, and overlap with the synthetic data. They were "
     "split into five grouped folds; two folds form the frozen test set (59 messages) and three the "
     "development set (88 messages). The SHA-256 hash of the test file was recorded so that any later "
     "change can be detected. The real data are reviews rather than support tickets, and they are "
     "dominated by ACCOUNT (login and app problems): 45 of the 59 test messages are ACCOUNT.")

doc.add_heading("2.3 Earlier external check", level=2)
para("Before this project, the original models were tested on 25 in-scope questions from the "
     "mangi-llm Kazakh customer-support QA dataset (AI-provisional labels). The selected Linear SVM, which "
     "scored 146/146 on its own synthetic test, answered only 12 of 25 (48%) correctly. This gap motivated "
     "the work described here.")

# ------------------------------------------------------------------ 3
doc.add_heading("3. Method", level=1)
doc.add_heading("3.1 Preprocessing", level=2)
bullets([
    ("Lower-casing and cleaning: ", "placeholders, numbers, URLs and masked personal data are removed."),
    ("Kazakh letter folding: ", "ә→а, қ→к, ө→о, ү/ұ→у, і/ы→и, ғ→г, ң→н, һ→х. “төлем өтпей” and “толем "
     "отпей” become the same string, so users who type with a Russian keyboard are treated the same as "
     "users with a Kazakh layout."),
])
doc.add_heading("3.2 Features and classifier", level=2)
para("Each message is represented by the concatenation of two TF-IDF vectors with sublinear term frequency: "
     "word unigrams and bigrams, and character 2–5-grams within word boundaries. Character n-grams are the "
     "key design choice for Kazakh: the language is agglutinative («тапсырыс», «тапсырысым», "
     "«тапсырысымның» share a stem), and n-grams also make the model robust to typos such as "
     "«паролымлды» or «аркыолы».")
para("We use L2-regularised logistic regression (C = 10, balanced class weights), which gives a "
     "probability for every class and therefore a confidence score, and compare it with a Linear SVM. Both "
     "are fast (training takes under one second) and interpretable: for any message the system lists the "
     "words and character n-grams that pushed it towards the predicted class.")
doc.add_heading("3.3 Training conditions", level=2)
table(["Condition", "Features", "Training data", "Model selection"], [
    ["OLD", "word TF-IDF", "original synthetic", "frozen original model"],
    ["B0", "word TF-IDF", "fixed synthetic", "synthetic validation"],
    ["B1", "word TF-IDF", "fixed synthetic", "CV on real dev"],
    ["E1", "word + char", "fixed synthetic", "CV on real dev"],
    ["E2", "word TF-IDF", "synthetic + real dev", "CV on real dev"],
    ["E3", "word + char", "synthetic + real dev", "CV on real dev"],
    ["E4", "word + char", "real dev only", "CV on real dev"],
], widths=[2.2, 3.2, 4.4, 5.2], caption="Table 3. Experimental conditions.")

doc.add_heading("3.4 Evaluation protocol", level=2)
para("All model choices (features, C, weight of real data) were made by cross-validation on the "
     "development set only; the test sets were read once, in a final run after all decisions were frozen. "
     "We report accuracy and macro-F1 with 95% bootstrap confidence intervals, and compare every condition "
     "with OLD using McNemar's exact test on the same messages. Macro-F1 averages F1 over all five classes; "
     "since the real test contains no REFUND message, that class contributes 0 and real-test macro-F1 is "
     "at most 0.8.")

# ------------------------------------------------------------------ 4
doc.add_heading("4. Results", level=1)
doc.add_heading("4.1 Synthetic versus real test", level=2)
figure(os.path.join(FIG, "fig1_synth_vs_real.png"),
       "Figure 1. Macro-F1 of the Linear SVM under each condition on the synthetic and real test sets.")
table(["Condition", "Synthetic macro-F1", "Real accuracy [95% CI]", "Real macro-F1", "McNemar p vs OLD"], [
    ["OLD (svm)", "0.965", "57.6% [45.8–69.5]", "0.250", "—"],
    ["B0 (lr)", "0.950", "62.7% [50.8–74.6]", "0.379", "0.38"],
    ["E1 (lr)", "0.957", "49.2% [35.6–62.7]", "0.202", "0.23"],
    ["E2 (svm)", "0.958", "78.0% [67.8–88.1]", "0.311", "< 0.001"],
    ["E3 (svm)", "0.964", "81.4% [71.2–91.5]", "0.355", "< 0.001"],
    ["E3 (lr)", "0.949", "78.0% [67.8–88.1]", "0.275", "0.002"],
    ["E4 (lr)", "0.292", "81.4% [71.2–89.8]", "0.365", "0.001"],
    ["Always ACCOUNT", "0.07", "76.3%", "0.17", "—"],
], widths=[2.6, 2.8, 4.0, 2.4, 3.0], bold_rows=(4,),
    caption="Table 4. Final results (results/final/results.csv). n = 146 synthetic, 59 real.")
para("Three findings stand out:")
bullets([
    ("Synthetic scores are not informative about real use. ", "All conditions trained on synthetic data "
     "score 0.92–0.96 on the synthetic test, yet only 0.20–0.38 macro-F1 on real reviews."),
    ("Real training data helps. ", "Adding the 88 real development messages (E2, E3) raises real-test "
     "accuracy from 57.6% to 78–81%, significantly more correct answers than OLD (McNemar p < 0.002), "
     "while synthetic performance is unchanged. The macro-F1 gain is positive but its confidence interval "
     "includes zero for most conditions (E2-svm: +0.061, CI 0.013–0.140)."),
    ("Real data alone is not enough. ", "E4, trained only on 88 real messages, matches E3 on the real test "
     "but collapses on the synthetic test (macro-F1 0.29–0.32): it has learned the ACCOUNT-heavy review "
     "distribution, not the task."),
])
para("The accuracy figures must be read against the majority baseline: always answering ACCOUNT already "
     "gives 76.3% on this test. Per class, ACCOUNT reaches F1 ≈ 0.90 and PAYMENT up to 0.50–0.57, while "
     "ORDER and DELIVERY (3 and 2 test messages) are mostly missed.")

doc.add_heading("4.2 Why the gap? Vocabulary shift", level=2)
figure(os.path.join(FIG, "fig2_oov.png"),
       "Figure 2. Share of word tokens that never occur in the synthetic training set.", width=11)
para("81% of word tokens in the real test never appear in the synthetic training data, compared with 4% in "
     "the synthetic test; the mean nearest-neighbour cosine similarity to training texts is 0.25 versus "
     "0.71. Real users write short, emotional, misspelled, partly Russian sentences; translated Bitext "
     "messages are long, polite and grammatical. The synthetic test is effectively drawn from the same "
     "distribution as the training data, which explains its near-perfect scores.")

# ------------------------------------------------------------------ 5
doc.add_heading("5. Deployed model and interactive feedback", level=1)
para("The final model (model_final.joblib) uses the E3 recipe with logistic regression: word + character "
     "TF-IDF, trained on the fixed synthetic data plus the real development set (each real message weighted "
     "×3). It is used in two interfaces:")
bullets([
    ("Command line: ", "kazakh_classifier.py predict --interactive --feedback. After each answer the user "
     "presses Enter (correct), 1–5 (the correct category) or 0 (out of scope)."),
    ("Web demo: ", "web_demo.py starts a local website with a text box, the predicted category with a "
     "probability bar for each class, buttons to confirm or correct the answer, an explanation panel "
     "(the words and n-grams behind the decision, plus unknown words) and a session history."),
])
para("Every answer is appended to feedback.csv. When the user picks a category different from the "
     "prediction, the model is retrained on synthetic + real + feedback data (feedback weighted ×3) in under "
     "a second, and the new prediction for the same sentence is shown. A copy of the starting model is kept "
     "as model_final.joblib.bak. Feedback sentences are used only for training, never for testing.")

doc.add_heading("5.1 Spelling without Kazakh letters", level=2)
para("To test robustness to Russian-keyboard typing, we replaced every Kazakh-specific letter in the 146 "
     "synthetic test sentences (for example «Төлемге қатысты мәселелер» → «Толемге катысты маселелер»). "
     "Accuracy was 95.9% both with and without Kazakh letters, with identical predictions, because the "
     "letter-folding step maps both spellings to the same form. On the real test, the deployed model "
     "(before feedback) classified 9 of 10 reviews written without Kazakh letters correctly, compared with "
     "34 of 44 reviews in standard spelling.")

doc.add_heading("5.2 Effect of feedback on code-switched text", level=2)
para("The author entered 27 feedback examples, mostly Kazakh–Russian code-switched messages such as "
     "«заказым кайда калды, неделя болды» or «возврат канша кунде келеди». To measure the effect, we used a "
     "separate set of 50 new code-switched messages (10 per class) with no overlap with the feedback file.")
figure(os.path.join(FIG, "fig3_feedback.png"),
       "Figure 3. Correct answers per class on the 50-message code-switching set before and after feedback.")
table(["Test set", "n", "Before feedback", "After feedback"], [
    ["Code-switched Kazakh–Russian", "50", "40.0% (macro-F1 0.40)", "76.0% (macro-F1 0.77)"],
    ["Synthetic test, Kazakh letters", "146", "95.9%", "95.9%"],
    ["Synthetic test, no Kazakh letters", "146", "95.9%", "95.9%"],
], widths=[5.6, 1.2, 4.2, 4.2], caption="Table 5. Effect of 27 feedback examples.")
para("Feedback changed 20 of 50 code-switched predictions: 18 became correct and none of the previously "
     "correct answers became wrong. No synthetic-test prediction changed. The remaining errors are "
     "systematic: 10 of 12 go to ACCOUNT, the dominant class, typically when the message contains Russian "
     "words the model has never seen (e.g. «посылка», «таможня», «промокод»). DELIVERY remains the weakest "
     "class (5/10). In an informal check, a second person typed four messages with heavy typos "
     "(e.g. «карта аркыолы толей алмай жатырмын»); all four were classified correctly.")

# ------------------------------------------------------------------ 6
doc.add_heading("6. Limitations", level=1)
bullets([
    "The real test set is small (59 messages) and dominated by ACCOUNT; ORDER, DELIVERY and REFUND have "
    "0–3 examples, so per-class results and macro-F1 have wide confidence intervals.",
    "KazSAnDRA reviews are a proxy for support tickets, not real tickets.",
    "Only 73 of 486 reviews were labelled by two annotators; overall κ = 0.50.",
    "The 50-message code-switching set and the AI prefilter were produced with an AI assistant; the "
    "code-switching set is a small diagnostic, not a benchmark. Its labels have not been checked by a "
    "second person.",
    "During the feedback experiments the real test set was used again after the final run, so "
    "post-feedback numbers on it are not reported as final results.",
    "The model has no out-of-scope class; every message is forced into one of five categories. A "
    "confidence threshold (e.g. < 50% → human operator) is the current mitigation.",
])

# ------------------------------------------------------------------ 7
doc.add_heading("7. Conclusion and future work", level=1)
para("A TF-IDF model with character n-grams and Kazakh letter folding classifies clean Kazakh almost "
     "perfectly and is unaffected by missing Kazakh letters. The more important finding is that scores on "
     "translated synthetic data say little about real user text: 81% of real words are unseen, and "
     "real-test macro-F1 stays below 0.4. Small amounts of real or user-provided data help substantially: "
     "88 real reviews raised real-test accuracy from 58% to 81%, and 27 feedback examples raised "
     "code-switched accuracy from 40% to 76% without harming anything else.")
para("Next steps, in order of expected value:")
bullets([
    "Collect real support tickets (or targeted keyword-sampled reviews) for ORDER, DELIVERY and REFUND, "
    "aiming for at least 25 clear examples per class, and label them with two annotators.",
    "Add more Kazakh–Russian code-switched training examples, especially for delivery vocabulary.",
    "Add an explicit out-of-scope class or calibrated rejection threshold.",
    "Complete human verification of the mangi-llm external set and use it as a second independent test.",
    "Compare with a multilingual transformer (e.g. fine-tuned XLM-R or a Kazakh BERT) once enough real "
    "data exists.",
])

# ------------------------------------------------------------------ refs
doc.add_heading("References", level=1)
for ref in [
    "Yeshpanov, R., & Varol, H. A. (2024). KazSAnDRA: Kazakh Sentiment Analysis Dataset of Reviews and "
    "Attitudes. Proceedings of LREC-COLING 2024. Dataset: huggingface.co/datasets/issai/kazsandra (CC BY 4.0).",
    "Bitext. Customer Support LLM Chatbot Training Dataset. huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset (CDLA-Sharing-1.0).",
    "mangi-llm. Kazakh Customer Support QA. huggingface.co/datasets/mangi-llm/kazakh-customer-support-qa "
    "(CC BY 4.0).",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.",
    "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological "
    "Measurement 20(1), 37–46.",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or "
    "percentages. Psychometrika 12(2), 153–157.",
    "Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.",
]:
    p = doc.add_paragraph(ref, style="List Number")
    p.paragraph_format.space_after = Pt(3)
    for r in p.runs:
        r.font.size = Pt(10)

# ------------------------------------------------------------------ appendix
doc.add_heading("Appendix A. Reproduction", level=1)
for cmd in [
    "python fix_training_data.py --indir ../NLP_External_Evaluation/prior_data --outdir data/synthetic_fixed",
    "python prepare_real_data.py --input data/cand_a1.csv --outdir data/real --test-eligible-regex \"^random\"",
    "python run_experiments.py ... --final --outdir results/final   (see ALGORITHM_RU.md, step 10)",
    "python kazakh_classifier.py train --train data/synthetic_fixed/train_kk.csv --real data/real/real_dev.csv "
    "--model model_final.joblib",
    "python kazakh_classifier.py predict --model model_final.joblib --interactive --feedback",
    "python web_demo.py   (opens http://127.0.0.1:8000)",
    "python report/eval/eval_feedback.py   (Section 5 numbers)",
]:
    p = doc.add_paragraph()
    r = p.add_run(cmd)
    r.font.name = "Menlo"
    r.font.size = Pt(8.5)
    p.paragraph_format.space_after = Pt(2)
para("Real-test SHA-256: 8d426f75fc6984a04eb71a7bf2cc09a72f118d110dbc147db60d4f7cf876cd73", size=9)

doc.add_heading("Appendix B. Use of AI tools", level=1)
para("An AI assistant (Claude) was used to pre-filter KazSAnDRA candidates, to give provisional labels "
     "to the mangi-llm questions, to write the 50-message code-switching evaluation set, and to help draft "
     "code, this report and the slides. All human labels in the real dev/test sets were assigned by human "
     "annotators; all reported numbers were produced by the scripts listed in Appendix A.", size=10)

doc.save(OUT)
print("saved", OUT)
