# Traffic speed forecasting: Kaggle Datathon
Yea this is my first kaggle competition everybody... someone gotta start somewhere right (¬`‸´¬)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Competition link: https://www.kaggle.com/competitions/datathon-task-1/leaderboard

Forecasting future traffic speed (km/h) for 1,260 connected road segments at 20, 40, and 60 minutes ahead using 1-hour speed history, event text descriptions, and a road-network adjacency matrix.

> Result: 234th out of 276 teams · Team TelyuAlgo

## Overview

Given 15 recent speed steps (1 hour) across 1,260 connected road segments along with event text (accidents, road closures, weather, gatherings), the task is to forecast speed 20, 40, and 60 minutes into the future.

## Ringkasan (Bahasa Indonesia)

Dari riwayat kecepatan 1 jam terakhir pada 1.260 ruas jalan serta teks kejadian (kecelakaan, penutupan jalan, cuaca, keramaian), model memprediksi kecepatan 20, 40, dan 60 menit ke depan.

> Hasil: peringkat 234 dari 276 tim · Tim TelyuAlgo

## Task

Predict traffic speed (km/h) for every road segment at three horizons:

| Horizon | Minutes ahead | Submission tag |
|---:|---:|---|
| h5 | +20 | `h5` |
| h10 | +40 | `h10` |
| h15 | +60 | `h15` |

Submission format has one prediction per row:

```csv
id,speed
test_00000_h5_r0,44.0
test_00000_h5_r1,73.0
```

## Data

Each sample combines three inputs: a 15-step window of recent speeds across 1,260 road segments, event description text, and a `1260 x 1260` road-network adjacency matrix with metadata (`roadclass`).

## Approach

```
Data loading -> Validation & EDA -> Feature engineering -> Baselines (HGBR) -> MLP (PyTorch) -> Submission
```

1. `scripts/explore.py` checks `active_mask` (filtering 1,296 raw roads down to 1,260 active segments), the adjacency matrix, road metadata, and `test_X_hist`.
2. Feature engineering aligns speed matrices, event text, majority-voted `roadclass`, zero-speed fractions, and rush-hour flags through a `ColumnTransformer` (median imputation + `StandardScaler`).
3. Modeling trains `HistGradientBoostingRegressor` alongside `TrafficMLP` (a PyTorch MLP with embeddings for `roadclass` and `horizon`, backed by a memory-mapped dataset to keep RAM low).
4. Predictions are formatted as `test_{sample}_h{horizon}_r{road}`.

## Repository structure

```
kaggle-traffic-speed-forecasting/
├── scripts/
│   ├── train.py          # main pipeline: EDA -> features -> HGBR / MLP -> submission
│   ├── explore.py        # data sanity checks & shape inspection
│   └── flatten_test.py   # reshape (15,1260) history -> flattened CSV
├── assets/
│   └── evaluation_formula.png
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

The scripts reference local Windows paths (such as `D:\coding stuff\pandasenv\kaggle\train`). Update `DATA_DIR` and `FILES` at the top of `scripts/train.py` before running:

```powershell
pip install -r requirements.txt
python scripts/explore.py
python scripts/train.py
```

## Technologies

- Python, NumPy, pandas
- scikit-learn (`HistGradientBoostingRegressor`, `ColumnTransformer`, `StandardScaler`)
- PyTorch (MLP with categorical embeddings)
- JSON and NumPy memmap

## Result

234th out of 276 teams on the leaderboard (team TelyuAlgo).

## License

[MIT](LICENSE)
