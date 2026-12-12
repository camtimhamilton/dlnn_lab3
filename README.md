# Лабораторная работа 3 — GRU и Transformer для поиска по ключу

Модель получает N пар «ключ-значение» и запрос в конце последовательности и должна вернуть значение пары с ключом запроса. Сравниваются однонаправленный GRU и один блок Transformer, дальше — диагностика внимания, перестановка пар и подмена ключа запроса.

Всё в одном ноутбуке `lab3.ipynb`.

## Запуск

```
jupyter nbconvert --to notebook --execute --inplace lab3.ipynb
```

Данные генерируются кодом, скачивать ничего не нужно. Полный прогон на RTX 4070 SUPER занимает около минуты.

## Окружение

| | |
|---|---|
| Python | 3.11.2 |
| torch | 2.5.1+cu121 |
| numpy | 1.26.4 |
| устройство | cuda (NVIDIA GeForce RTX 4070 SUPER) |
| точность | float32, без AMP и TF32 |
| seed инициализации | 11 |
| seed батчей | 29 |
| seed данных | 3101 / 3102 / 3103 |

Обучение детерминировано: повторный запуск воспроизводит метрики до последнего знака.

## Структура

- `lab3.ipynb` — код, проверки, графики и выводы
- `artifacts/gru.pt`, `artifacts/transformer.pt` — выбранные по validation состояния
- `artifacts/selection.json` — журнал выбора по validation (по эпохам)
- `artifacts/data_summary.csv` — сводка выборок
- `Lab3_v4.docx` — условие

## Результат

| | Параметров | Эпоха | Val loss | Val acc | Медиана эпохи, с | Test loss | Test acc |
|---|---|---|---|---|---|---|---|
| GRU | 23 252 | 3 | 1.3075 | 0.3828 | 0.580 | 1.3053 | 0.3753 |
| Transformer | 20 356 | 16 | 0.0002 | 1.0000 | 1.096 | 0.0002 | 1.0000 |

По validation выбрана модель **Transformer**.

Ориентиры на test: равномерное угадывание 0.25, правило «самое частое значение среди N пар» — 0.3867. GRU идёт вровень с этим правилом, Transformer решает задачу полностью.

## Загрузка выбранной модели

Классы моделей определены в ноутбуке. Отдельно достаточно скопировать `TransformerModel` (и `split_heads`, `merge_heads`, `attention_scores`) и выполнить:

```python
import torch

model = TransformerModel()
model.load_state_dict(torch.load("artifacts/transformer.pt", map_location="cpu", weights_only=True))
model.eval()
```
