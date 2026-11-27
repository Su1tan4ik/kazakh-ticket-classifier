# Kazakh Support Ticket Classification - файлы проекта

Все файлы держите в одной папке. Установка: `pip install -r requirements.txt`

**Пошаговый алгоритм с точными командами: ALGORITHM_RU.md** - начните с него.

| Файл | Зачем |
| --- | --- |
| ALGORITHM_RU.md | Что делать по шагам, с готовыми командами |
| kazakh_classifier.py | Сама модель: обучение (`train`) и классификация (`predict`, `--feedback`) |
| fix_training_data.py | Исправляет «шот» в ACCOUNT и 47 вопросов «мой заказ» (DELIVERY -> ORDER), с журналом |
| collect_candidates.py | Сбор настоящих казахских отзывов из KazSAnDRA |
| label_tool.py | Разметка в терминале, объединение двух разметчиков, kappa, согласование |
| make_mangi_eval.py | Готовит вопросы mangi к ручной разметке (внешний тест) |
| prepare_real_data.py | Проверка, маскирование, дедупликация и разбиение на dev / test |
| run_experiments.py | Честное сравнение «до/после» для отчёта (OLD, B0-E4, bootstrap, McNemar) |
| demo_train.csv | 150 демо-фраз, написанных ИИ, - только для проверки, что всё запускается |
| requirements.txt | Нужные библиотеки |

## Быстрый старт - только модель

    python fix_training_data.py --indir ../NLP_External_Evaluation/prior_data --outdir data/synthetic_fixed
    python kazakh_classifier.py train --train data/synthetic_fixed/train_kk.csv --model model.joblib
    python kazakh_classifier.py predict --model model.joblib --interactive

Режим обратной связи: после каждого ответа Enter = верно, 1-5 = правильная категория,
0 = вне тем, s = не сохранять. Исправления пишутся в feedback.csv, модель сразу дообучается
(исходная модель сохраняется как model.joblib.bak):

    python kazakh_classifier.py predict --model model.joblib --interactive --feedback

Примеры из feedback.csv - ваши собственные фразы: только для обучения, никогда для теста.
Казахские буквы по умолчанию приводятся к обычным (ә->а, қ->к, і/ы->и ...),
поэтому «төлем өтпей» и «толем отпей» для модели одинаковы.

## Полный цикл (улучшение на реальных данных)

1. `collect_candidates.py kazsandra --mode random ...` -> кандидаты
2. `label_tool.py annotate / merge / adjudicate` -> разметка
3. `prepare_real_data.py --input ... --test-eligible-regex "^random"` -> dev / test
4. `run_experiments.py ...` (режим разработки), в конце один раз `--final`
5. `kazakh_classifier.py train --train ... --real data/real/real_dev.csv` -> итоговая модель

Подробные команды - в начале каждого файла (docstring) и через `--help`.
KazSAnDRA: CC BY 4.0, процитируйте Yeshpanov & Varol (LREC-COLING 2024).

## Веб-демо

    python web_demo.py            # откроет http://127.0.0.1:8000

Ввод сообщения -> категория, уверенность по пяти классам и объяснение (слова, повлиявшие
на ответ). Если ответ неверный, выберите правильную категорию: исправление пишется в
feedback.csv, и модель сразу дообучается (`--no-retrain` - только сохранять,
`--model model_demo.joblib` - работать с копией модели).

## Отчёт и презентация

`report/` - отчёт (`Kazakh_Ticket_Classification_Report.docx`), презентация
(`Kazakh_Ticket_Classification_Slides.pptx`), графики и скрипты, которые их собирают
(`make_figures.py`, `build_report.py`, `build_slides.py`; нужны python-docx, python-pptx,
matplotlib). Проверка дообучения: `python report/eval/eval_feedback.py`.

## Данные и лицензии

- **KazSAnDRA** - Yeshpanov, R., & Varol, H. A. (2024). *KazSAnDRA: Kazakh Sentiment Analysis
  Dataset of Reviews and Attitudes.* LREC-COLING 2024. https://huggingface.co/datasets/issai/kazsandra,
  лицензия CC BY 4.0. Файлы в `data/` (кандидаты, разметка, `data/real/`) содержат отзывы
  из этого датасета; добавлены метки категорий, маскирование личных данных и разбиение.
- **Bitext** customer support dataset (CDLA-Sharing-1.0) - основа синтетических данных
  (`train_kk.csv`, `data/synthetic_fixed/`), машинный перевод на казахский.
- **mangi-llm** kazakh-customer-support-qa (CC BY 4.0) - внешний диагностический набор.
- `feedback.csv` - фразы, написанные авторами проекта в режиме обратной связи.
