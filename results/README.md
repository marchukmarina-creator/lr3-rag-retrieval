# Результаты ЛР3

- [Отчёт на четырёх страницах](report.pdf) и [версия в Markdown](report.md).
- [Выбор метода на dev](selection.json), [паспорт индексов](index_passports.json) и [хеши запуска](lock.json). [Разбиение SciFact](../data/manifest_lr2.json) и [прогноз](../configs/prediction.md) находятся в репозитории.
- [Метрики dev](summary_dev.json) и [метрики holdout](summary_holdout.json).
- Четыре выдачи по каждому утверждению на [dev](rankings_dev.json) и [holdout](rankings_holdout.json).
- [180 новых ответов на dev](generation_dev.jsonl), [90 ответов Dense из ЛР2](dense_dev_reused.json) и [420 ответов на holdout](generation_holdout.jsonl).
- [Четыре подробных трейса](traces.json) и [автоматический отчёт Colab](report_colab.md).

Идентификатор запуска: `lr3_final`. Измерения проведены на коммите `5cdcbb6d5d9458fa1073f92987957578b2466820`. [Git bundle](source_history.bundle) сохраняет этот коммит и его историю, включая зафиксированный прогноз. Во время запуска .gitignore был добавлен локально в Colab. Исходный архив Colab с журналом и базой MLflow хранится отдельно.
