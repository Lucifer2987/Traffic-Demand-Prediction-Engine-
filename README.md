# 🚦 Traffic Demand Prediction

> A machine learning solution to predict normalized traffic demand for road segments using geospatial, temporal, road-type, weather, and infrastructure attributes.

---

## 📋 Problem Statement

Predict **normalized traffic demand** (a float in `[0, 1]`) for road segments given a rich set of features including geospatial location, time of day, road type, weather conditions, and infrastructure details.

| Split | Rows | Columns |
|-------|------|---------|
| Train | 77,299 | 11 (including target: `demand`) |
| Test  | 41,778 | 10 (no target) |
| Output | 41,778 | 2 (`Index`, `demand`) |

---

## 📁 Project Structure

```
Traffic Demand Prediction/
├── prediction.ipynb          # Main notebook: EDA → preprocessing → modeling → submission
├── project_overview.txt      # Detailed technical notes
├── final_predictions.csv     # Final submission file (41,778 rows)
├── dataset/
│   ├── train.csv             # Raw training data (77,299 rows)
│   ├── test.csv              # Raw test data (41,778 rows)
│   └── sample_submission.csv # Submission format reference
└── catboost_info/            # Auto-generated CatBoost training logs
    ├── catboost_training.json
    ├── learn_error.tsv
    ├── test_error.tsv
    └── time_left.tsv
```

---

## 🗂️ Dataset Features

| Column | Type | Notes |
|--------|------|-------|
| `Index` | int64 | Row identifier |
| `geohash` | str | Geospatial hash of road segment location |
| `day` | int64 | Day number (48 or 49 in this dataset) |
| `timestamp` | str | Time in `"HH:MM"` format |
| `demand` | float64 | **TARGET** — normalized traffic demand `[0, 1]` |
| `RoadType` | str | e.g., Residential, Highway (600 missing) |
| `NumberofLanes` | int64 | 1 to 5 |
| `LargeVehicles` | str | `"Allowed"` / `"Not Allowed"` |
| `Landmarks` | str | `"Yes"` / `"No"` |
| `Temperature` | float64 | Degrees Celsius (2,495 missing) |
| `Weather` | str | e.g., Sunny, Rainy (797 missing) |

### Missing Value Strategy

| Column | Strategy |
|--------|----------|
| `RoadType` | Mode from training data |
| `Weather` | Mode from training data |
| `Temperature` | Median from training data |

> All imputation statistics are computed **only** from training data and applied to the test set to prevent data leakage.

---

## ⚙️ Feature Engineering

### Phase 1 — Base Features (8 features)
1. `day` — kept as-is
2. `RoadType` — label-encoded
3. `NumberofLanes` — kept as-is
4. `LargeVehicles` — label-encoded (0 = Not Allowed, 1 = Allowed)
5. `Landmarks` — label-encoded (0 = No, 1 = Yes)
6. `Temperature` — kept as-is (missing filled with median)
7. `Weather` — label-encoded
8. `hour` — extracted from `timestamp` string

> `geohash`, raw `timestamp`, and `Index` were **dropped**.

### Phase 2 — Advanced Features (6 additional)
| Feature | Formula | Rationale |
|---------|---------|-----------|
| `temp_squared` | `Temperature²` | Captures non-linear temperature effects |
| `hour_sin` | `sin(2π·hour/24)` | Cyclical time encoding |
| `hour_cos` | `cos(2π·hour/24)` | Cyclical time encoding |
| `temp_hour` | `Temperature × hour_sin` | Temp–time-of-day interaction |
| `lanes_vehicles` | `NumberofLanes × LargeVehicles` | Road capacity interaction |
| `landmark_weather` | `Landmarks × Weather` | Location–weather interaction |

**Scaling:** `StandardScaler` → `RobustScaler` (IQR-based, outlier-robust) applied on train, transformed on test.

---

## 🤖 Modeling Approach

The solution progressed through **4 phases** of increasing sophistication:

### Phase 1 — Baseline Comparison
| Model | Train R² | CV R² |
|-------|----------|-------|
| RandomForest | 0.8415 | 0.7263 |
| GradientBoosting | 0.7929 | **0.7312** ✅ |

### Phase 2 — Advanced Models (14 features)
| Model | Train R² | CV R² |
|-------|----------|-------|
| XGBoost | 0.7992 | 0.7324 |
| ExtraTrees | 0.8545 | 0.7247 |
| GradientBoosting v2 | 0.8131 | **0.7338** ✅ |
| Weighted Ensemble | 0.8273 | — |

### Phase 3 — LightGBM + HistGB + Neural Network
| Model | Train R² | CV R² |
|-------|----------|-------|
| LightGBM | 0.7732 | 0.7330 |
| HistGradientBoosting | 0.7621 | 0.7338 |
| Deep Neural Network | 0.7312 | — |

Neural Network architecture: `Dense(256) → BN → Dropout(0.3) → Dense(128) → BN → Dropout(0.3) → Dense(64) → BN → Dropout(0.2) → Dense(32) → Dropout(0.2) → Dense(1, linear)`

### Phase 4 — Production Stacking Ensemble (Final)

6 diverse base models trained with regularization, using **5-fold out-of-fold (OOF)** predictions:

| Model | CV R² | Train-Test Gap |
|-------|-------|---------------|
| Ridge (L2) | 0.0682 | 0.0542 |
| ElasticNet | 0.0841 | 0.0305 |
| SVR (RBF) | 0.4049 | 0.3307 |
| CatBoost | 0.7399 | 0.0137 |
| LightGBM | 0.7198 | 0.0147 |
| HistGB | 0.7261 | 0.0167 |
| **Stacking Ensemble** | **0.7470** | **0.0077** 🏆 |

**Meta-learner:** Ridge (α=1.0) on OOF predictions  
**Meta-weights:** CatBoost ≈ 0.53 · SVR ≈ 0.30 · LightGBM ≈ 0.21

---

## 📊 Final Submission Stats

```
File  : final_predictions.csv
Rows  : 41,778
Cols  : Index (int), demand (float)
Min   : 0.049
Max   : 0.665
Mean  : 0.139
Std   : 0.161
```

---

## 🛠️ Tech Stack

| Category | Libraries |
|----------|-----------|
| **Language** | Python 3.12.6 |
| **Data** | pandas 3.0.3, numpy 1.26.4 |
| **Preprocessing** | scikit-learn (LabelEncoder, StandardScaler, RobustScaler) |
| **ML Models** | scikit-learn, XGBoost 3.2.0, LightGBM 4.6.0, CatBoost 1.2.10 |
| **Deep Learning** | TensorFlow 2.21.0, Keras 3.14.1 |
| **Optimization** | scipy.optimize.minimize (Nelder-Mead) |
| **Visualization** | matplotlib 3.8.0, seaborn |
| **Environment** | Jupyter Notebook, Python venv |

---

## 🚀 Getting Started

### 1. Clone / navigate to the project

```bash
cd Traffic Demand Prediction
```

### 2. Activate the virtual environment

```bash
# Windows
.venv\Scripts\activate
```

### 3. Launch the notebook

```bash
jupyter notebook prediction.ipynb
```

### 4. Run all cells

Execute all cells in order. The notebook will:
- Load and preprocess data
- Engineer features
- Train all model phases
- Generate `final_predictions.csv`

---

## 💡 Key Design Decisions

1. **`geohash` dropped** — high cardinality without spatial decoding (lat/lon clustering) makes it non-predictive.
2. **Cyclical hour encoding** — `sin/cos` prevents hour 23 and hour 0 from appearing 23 units apart (they are actually adjacent).
3. **RobustScaler** — IQR-based scaling reduces the impact of outliers in Temperature and other numeric features.
4. **CatBoost dominance** — achieved the highest individual CV R² (0.7399) and received the largest stacking weight (~0.53), consistent with its strength on tabular categorical data.
5. **Stacking over blending** — OOF-based stacking with a Ridge meta-learner achieved a CV R² of 0.7470 vs. CatBoost's 0.7399 alone, with a very low train-test gap of 0.0077.

---

