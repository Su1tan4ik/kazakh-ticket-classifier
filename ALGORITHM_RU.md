# Алгоритм действий: Kazakh Support Ticket Classification

Все команды выполняются в терминале из папки `kazakh_ticket_project`.
Предполагается, что обе папки лежат рядом в Downloads:

    ~/Downloads/kazakh_ticket_project       <- эти скрипты
    ~/Downloads/NLP_External_Evaluation     <- ваш пакет (train_kk.csv, старые модели, mangi)

Если папки лежат иначе, поменяйте `../NLP_External_Evaluation` в командах на свой путь
(можно перетащить папку из Finder в окно терминала).

---

## Шаг 0. Каждый раз при открытии терминала

    cd ~/Downloads/kazakh_ticket_project
    source .venv/bin/activate

В начале строки должно появиться `(.venv)`. Один раз после скачивания новой версии:

    pip install -r requirements.txt

---

## Шаг 1. Исправить обучающие данные (5 минут)

    python fix_training_data.py --indir ../NLP_External_Evaluation/prior_data --outdir data/synthetic_fixed

Результат: `data/synthetic_fixed/train_kk.csv`, `validation_kk.csv`, `test_kk.csv`, `fix_log.csv`.
Исправляется 18 текстов ACCOUNT со словом «шот» и 47 вопросов «когда придёт МОЙ заказ»
(DELIVERY -> ORDER). Откройте `fix_log.csv` и пролистайте изменения; несогласные строки
верните вручную (колонка `category` в файлах `data/synthetic_fixed/`).
Оригинальные файлы не меняются.

## Шаг 2. Обучить и проверить рабочую модель (5 минут)

    python kazakh_classifier.py train --train data/synthetic_fixed/train_kk.csv --model model.joblib
    python kazakh_classifier.py predict --model model.joblib --interactive

Должна появиться строка `Model saved to model.joblib`. Выход из режима проверки — `q`.

---

## Шаг 3. Доступ к KazSAnDRA (10 минут, один раз)

1. Зарегистрируйтесь на huggingface.co.
2. Откройте https://huggingface.co/datasets/issai/kazsandra и примите условия доступа.
3. Создайте токен: https://huggingface.co/settings/tokens -> New token -> тип Read.
4. В терминале: `hf auth login` (если команды нет: `huggingface-cli login`) и вставьте токен.

## Шаг 4. Собрать кандидатов (5 минут)

    python collect_candidates.py kazsandra --mode random --domains market,appstore --max-rating 3 --min-words 5 --n 1500 --out data/candidates_random.csv

Скрипт печатает названия доменов датасета. Если они отличаются от `market` и `appstore`,
поправьте `--domains` и запустите снова.

## Шаг 5. Разметка вдвоём (основная работа, 1–2 недели)

Нужен второй человек, знающий казахский. Дайте ему прочитать правила (раздел 3 протокола
или справку `h` в программе разметки). Каждый размечает свою копию:

    cp data/candidates_random.csv data/cand_a1.csv
    cp data/candidates_random.csv data/cand_a2.csv
    python label_tool.py annotate --file data/cand_a1.csv --annotator a1
    python label_tool.py annotate --file data/cand_a2.csv --annotator a2

Клавиши: 1 ORDER, 2 DELIVERY, 3 PAYMENT, 4 REFUND, 5 ACCOUNT, 6 несколько тем,
7 непонятно, 0 вне тем, p есть личные данные, b назад, q выход (прогресс сохраняется).

**Пилот:** оба размечают первые 30 и выходят (`q`). Затем:

    python label_tool.py merge --file data/cand_a1.csv --other data/cand_a2.csv --annotator a2
    python label_tool.py stats --file data/cand_a1.csv

Обсудите расхождения, при необходимости уточните правила. Потом оба продолжают той же
командой `annotate` до конца, снова делаете `merge`, и затем:

    python label_tool.py adjudicate --file data/cand_a1.csv
    python label_tool.py stats --file data/cand_a1.csv

`adjudicate` спросит итоговую метку только там, где вы разошлись. Kappa из `stats`
запишите для отчёта. Строки с пометкой PII (`pii_flag = yes`) отредактируйте вручную
(имена и адреса заменить на [NAME], [ADDRESS]).

## Шаг 6. Добор редких категорий (только если нужно)

Если в `stats` у какой-то категории меньше примерно 25 CLEAR:

    python collect_candidates.py kazsandra --mode keywords --per-category 80 --exclude data/candidates_random.csv --out data/candidates_kw.csv
    python label_tool.py annotate --file data/candidates_kw.csv --annotator a1
    python label_tool.py adjudicate --file data/candidates_kw.csv --allow-single

Эти сообщения попадут только в обучение, не в тест.

## Шаг 7. Внешний набор mangi (1–2 вечера)

    python make_mangi_eval.py --annotations ../NLP_External_Evaluation/annotations_all_406.csv --out data/mangi_to_label.csv
    cp data/mangi_to_label.csv data/mangi_a2.csv
    python label_tool.py annotate --file data/mangi_to_label.csv --annotator a1
    python label_tool.py annotate --file data/mangi_a2.csv --annotator a2
    python label_tool.py merge --file data/mangi_to_label.csv --other data/mangi_a2.csv --annotator a2
    python label_tool.py adjudicate --file data/mangi_to_label.csv

Лучше разметить все 406 (большинство — клавиша 0, это быстро). Минимум — 61 вопрос:
добавьте `--candidates-only` в первую команду. На этом наборе никогда не обучаемся.

---

## Шаг 8. Разбиение на dev и test (10 минут)

    python prepare_real_data.py --input data/cand_a1.csv data/candidates_kw.csv --outdir data/real --test-eligible-regex "^random" --synthetic data/synthetic_fixed/train_kk.csv

(если шага 6 не было, уберите `data/candidates_kw.csv`). Проверьте `data/real/near_duplicates.csv`.
**Перепишите SHA-256 из вывода в отчёт. Файл `data/real/real_test.csv` больше не открывать.**

## Шаг 9. Эксперименты — режим разработки (сколько угодно раз)

    python run_experiments.py --synth-train data/synthetic_fixed/train_kk.csv --synth-val data/synthetic_fixed/validation_kk.csv --real-dev data/real/real_dev.csv --before-model ../NLP_External_Evaluation/models/linear_svm.joblib --models lr,svm --outdir results/dev

Смотрите `results/dev/cv_results.csv`, `best_configs.json`, `diagnostics.json`.
Тест здесь не читается. Ошибки разбирайте на сообщениях из `real_dev.csv` через
`python kazakh_classifier.py predict --model model.joblib --explain "текст"`.

## Шаг 10. Финальная оценка — ОДИН раз

    python run_experiments.py --synth-train data/synthetic_fixed/train_kk.csv --synth-val data/synthetic_fixed/validation_kk.csv --real-dev data/real/real_dev.csv --before-model ../NLP_External_Evaluation/models/linear_svm.joblib --models lr,svm --final --synth-test data/synthetic_fixed/test_kk.csv --real-test data/real/real_test.csv --external mangi=data/mangi_to_label.csv --expect-test-hash ХЕШ_ИЗ_ШАГА_8 --outdir results/final

Результаты: `results/final/results.csv`, `per_class_f1.csv`, `confusion_matrices.csv`.
Строка `OLD/svm` — ваша прежняя модель («до»), все остальные сравниваются с ней.
После этого ничего не подкручивать.

---

## Шаг 11. Итоговая модель и демо для защиты

    python kazakh_classifier.py train --train data/synthetic_fixed/train_kk.csv --real data/real/real_dev.csv --model model_final.joblib
    python kazakh_classifier.py predict --model model_final.joblib --interactive --feedback

`--feedback` — режим демонстрации: Enter = верно, 1–5 = правильная категория.
Эти фразы ваши собственные: только в обучение, никогда в тест, упомянуть в отчёте.

## Шаг 12. Отчёт (на английском)

1. Протокол (документ для преподавателя) — данные, правила разметки, разбиение.
2. Найденные проблемы данных: незнакомые словоформы («тапсырысым»), шаблоны `{{...}}`
   (62% ORDER против 9%), «шот» в ACCOUNT, 47 вопросов «мой заказ» в DELIVERY,
   сходство синтетического теста с train (медиана 0,72 против 0,39 у mangi).
3. Kappa разметчиков, число сообщений по категориям и статусам.
4. Таблица результатов из шага 10 с доверительными интервалами.
5. Ограничения: маленький тест, отзывы — не настоящие обращения, сообщения вне тем.
