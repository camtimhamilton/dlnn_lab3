import json
import sys
from pathlib import Path

cells = []


def md(stage, text):
    cells.append((stage, "markdown", text))


def code(stage, text):
    cells.append((stage, "code", text))


# ------------------------------------------------------------------ A: данные
md("A", """# Лабораторная работа 3. GRU и Transformer для поиска по ключу

Поиск значения по ключу в последовательности пар. Сравнение GRU и одного блока Transformer, диагностика внимания.
""")

md("A", "## Окружение\n")

code("A", """import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LENGTHS = (8, 16, 32)
SPLITS = {"train": (4096, 3101), "validation": (1024, 3102), "test": (1024, 3103)}
KEY_VOCAB = 32
VALUE_VOCAB = 4
QUERY_VALUE = 4
BATCH_SIZE = 128
SEED_INIT = 11
SEED_BATCH = 29

ARTIFACTS = Path("artifacts")
FIGURES = Path("figures")
ARTIFACTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

print(f"torch      {torch.__version__}")
print(f"numpy      {np.__version__}")
print(f"device     {device}")
print(f"потоков CPU {torch.get_num_threads()}")
""")

md("A", """## Данные

Объект — N пар «ключ-значение» и запрос `(ключ, 4)` в конце, T = N + 1. Класс — значение пары с ключом запроса. Расстояние d = N − j, где j — позиция нужной пары.
""")

code("A", """def generate():
    seen = set()
    data = {}

    for split, (rows, seed) in SPLITS.items():
        rng = np.random.default_rng(seed)
        data[split] = {}

        for n in LENGTHS:
            keys_all, values_all, j_all, y_all = [], [], [], []

            for i in range(rows):
                j = i % n
                y = (i // n) % 4

                while True:
                    keys = rng.choice(KEY_VOCAB, size=n, replace=False).astype(np.int64)
                    values = rng.integers(0, VALUE_VOCAB, size=n + 1, dtype=np.int64)
                    values[j] = y
                    values[n] = QUERY_VALUE
                    keys = np.append(keys, keys[j])

                    fingerprint = keys.tobytes() + values.tobytes()
                    if fingerprint not in seen:
                        seen.add(fingerprint)
                        break

                keys_all.append(keys)
                values_all.append(values)
                j_all.append(j)
                y_all.append(y)

            data[split][n] = {
                "keys": torch.from_numpy(np.stack(keys_all)),
                "values": torch.from_numpy(np.stack(values_all)),
                "j": torch.tensor(j_all),
                "y": torch.tensor(y_all),
            }

    return data, seen


data, seen_inputs = generate()
print(f"объектов всего {sum(len(data[s][n]['y']) for s in data for n in LENGTHS)}")
""")

code("A", """rows = []
for split, (expected, _) in SPLITS.items():
    for n in LENGTHS:
        d = data[split][n]
        y = d["y"].numpy()
        j = d["j"].numpy()
        keys, values = d["keys"], d["values"]

        assert len(y) == expected
        assert (np.bincount(y, minlength=4) == expected // 4).all()
        assert (np.bincount(j, minlength=n) == expected // n).all()
        assert (np.bincount(j * 4 + y, minlength=4 * n) == expected // (4 * n)).all()

        matches = (keys[:, :n] == keys[:, n:n + 1]).sum(dim=1)
        assert (matches == 1).all()
        assert torch.equal(values[torch.arange(len(y)), d["j"]], d["y"])

        rows.append({
            "выборка": split,
            "T": n + 1,
            "объектов": len(y),
            "на класс": int(np.bincount(y, minlength=4)[0]),
            "на расстояние": int(np.bincount(n - j, minlength=n + 1)[1]),
            "на пару (j, y)": int(np.bincount(j * 4 + y, minlength=4 * n)[0]),
        })

summary = pd.DataFrame(rows)
assert len(seen_inputs) == 12288 + 3072 + 3072
summary.to_csv(ARTIFACTS / "data_summary.csv", index=False)
print("проверки пройдены, все входы уникальны")
summary
""")

# ------------------------------------------------------------------ запись
stage = sys.argv[1] if len(sys.argv) > 1 else "A"
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"E:\hselab\lab3\lab3.ipynb")

order = {"A": 1, "B": 2, "C": 3, "D": 4}
out_cells = []
for cell_stage, kind, text in cells:
    if order[cell_stage] > order[stage]:
        continue
    if kind == "markdown":
        out_cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    else:
        out_cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        })

for i, cell in enumerate(out_cells):
    cell["id"] = f"cell-{i:02d}"

nb = {
    "cells": out_cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.2"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"written {out_path} ({len(out_cells)} cells, stage {stage})")
