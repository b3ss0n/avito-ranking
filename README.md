# Ранжирование объявлений в поиске Авито

**NDCG@10 на Stepik — 0,31042094** · 10 466 выдач с действием · Python 3.12 · CPU

Модель оценивает, какое объявление покупатель откроет и по какому свяжется с продавцом. Четыре модели CatBoost дают начальную оценку. Затем нейросети уточняют порядок с учётом соседних объявлений, истории просмотров и совпадений с запросом.

По умолчанию запускается **V3**. Она получила лучший результат на Stepik. Для воспроизведения последней отправки **V4** с результатом **0,31016923** предусмотрен отдельный режим.

[Обучение](ranker/refit.py) · [Прогноз](ranker/predict.py) · [Упаковка для Stepik](tools/pack_submission.py) · [Эксперименты](docs/experiments.md)

## Запуск

Выполните команды из корня репозитория в отдельном окружении Python 3.12. Поместите исходные файлы задания в каталог `data/`, сохранив имена и порядок строк. Веса уже в репозитории. Для прогноза достаточно `test.csv.gz` и `sample_submission.csv`.

```bash
python -m pip install -r requirements.txt
python -m ranker.predict data/test.csv.gz data/sample_submission.csv outputs/v3.csv
python tools/pack_submission.py outputs/v3.csv --candidates data/test.csv.gz --output outputs/v3.txt
python tools/verify.py outputs/v3.txt
```

CSV содержит скор для каждой пары `search_id` и `item_id`. В поле ответа Stepik вставляют **все три строки** из `outputs/v3.txt`. Проверка сравнивает порядок 287 393 позиций в 29 368 выдачах с сохранённым результатом. Она учитывает различия переводов строк Windows и Linux. Для повторного запуска используйте новые имена файлов.

<details>
<summary>Воспроизвести V4</summary>

```bash
python -m ranker.predict data/test.csv.gz data/sample_submission.csv outputs/v4.csv --version v4
python tools/pack_submission.py outputs/v4.csv --candidates data/test.csv.gz --output outputs/v4.txt
python tools/verify.py outputs/v4.txt --version v4
```

</details>

## Обучение

Для обучения нужен исходный `data/train.csv.gz`. Команда заново строит признаки, обучает четыре модели CatBoost и три семейства нейросетей. Она создаёт новый каталог весов. Для дополнительной сети V4 добавьте `--version v4` при обучении и прогнозировании.

```bash
python -m ranker.refit data/train.csv.gz outputs/refit
python -m ranker.predict data/test.csv.gz data/sample_submission.csv outputs/refit.csv --weights outputs/refit
python tools/pack_submission.py outputs/refit.csv --candidates data/test.csv.gz --output outputs/refit.txt
```

**Калибровка.** По умолчанию повторное обучение сохраняет калибровку исходного решения. Используются готовые коэффициенты истории, 32 коэффициента контекстной поправки и словарь весов заголовков. Подбор этих параметров по вневыборочным прогнозам описан в [методике](docs/experiments.md). Для точного повторения отправки используйте комплектные веса. При повторном обучении могут измениться скоры и порядок кандидатов.

Для обучения без готовых файлов весов запустите команду ниже. В этом режиме [калибровка](ranker/calibration.py) использует два отдельных дня. Фиксированными остаются коэффициенты истории и пропорции ансамбля. Полученные веса могут дать другой результат. Числа в таблице относятся к исходным моделям.

```bash
python -m ranker.refit data/train.csv.gz outputs/fresh --recalibrate
python -m ranker.predict data/test.csv.gz data/sample_submission.csv outputs/fresh.csv --weights outputs/fresh
python tools/pack_submission.py outputs/fresh.csv --candidates data/test.csv.gz --output outputs/fresh.txt
```

Инференс обрабатывает дни по отдельности и использует временный каталог. Повторное обучение держит обучающие признаки в памяти и требует больше оперативной памяти. Внешние API, GPU, ключи и кэши предыдущих запусков не нужны.

## Результаты

| Модель | NDCG@10 локально | NDCG@10 Stepik | Контакты в топ-10 локально |
|---|---:|---:|---:|
| Сортировка по pCTR | 0,268779 | — | 466 |
| V2 · контекст выдачи | 0,307332 | 0,30722311 | 540 |
| **V3 · соседи и текст** | **0,309068** | **0,31042094** | **530** |
| V4 · дополнительная цель контакта | 0,310439 | 0,31016923 | 541 |

В локальной проверке участвовали 18 293 выдачи с действием. V3 повысила NDCG@10 относительно сортировки по pCTR на 15,0%. Переход от V2 к V3 улучшил позиции открываемых карточек, хотя число контактов в первой десятке снизилось на 10. У V4 локальный прирост не повторился на Stepik.

## Быстрая проверка без исходных данных

```bash
python -m unittest discover -s tests -v
python -m tests.smoke_training
```

Первый запуск проверяет метрику, разрешение ничьих, упаковку и прогнозы. Второй обучает модели на 180 искусственных выдачах за пять дней и загружает полученные веса для обеих версий. Эти тесты проверяют работу кода. Оценки качества приведены отдельно в [отчётах V3](reports/v3/compare.json) и [V4](reports/v4/robust.json).

## Где смотреть код

| Файл | Назначение |
|---|---|
| [features.py](ranker/features.py) | Признаки карточек, история, обработка предыдущих показов |
| [context.py](ranker/context.py) | Сходство запросов и заголовков, сравнение с соседями |
| [models.py](ranker/models.py) | Ансамбль деревьев, архитектуры сетей и объединение оценок |
| [metrics.py](ranker/metrics.py) | NDCG@10 с линейным весом действия |
| [weights/](weights/) | Параметры моделей и калибровка |
| [reports/](reports/) | Агрегированные результаты, интервалы и контрольные суммы |
