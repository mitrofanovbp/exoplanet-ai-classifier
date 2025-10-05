# 🌌 Exoplanet AI Classifier

### *Machine Learning for Exoplanet Detection — NASA Space Apps Challenge 2025*

---

## 🪐 Overview

The **Exoplanet AI Classifier** is a machine learning system built to automatically identify **exoplanets** from telescope datasets such as **Kepler**, **K2**, and **TESS**.

Trained on open NASA datasets, it distinguishes **confirmed planets** from **false positives** based on astrophysical features like:

* Orbital period and transit depth
* Planetary and stellar radius
* Temperature, luminosity, and gravity
* Transit signal-to-noise ratio

This system demonstrates how **AI can assist astronomers** by prioritizing candidates and accelerating discovery.

---
## ✅ Results
* The work process is located in the **video_result** folder
![](video_result/video_result.mov)

## 🚀 Key Features

1. **Automatic Data Cleaning** — Handles missing values, drops irrelevant columns, and standardizes features.
2. **Smart Feature Engineering** — Adds derived features like `mass_radius_ratio` or `log(period)`.
3. **Multi-Model Evaluation** — Compares Random Forest and Logistic Regression models.
4. **Cross-Dataset Flexibility** — Works with Kepler, K2, and TESS CSV files automatically.
5. **Readable AI Reports** — Generates summary text files explaining each prediction.

---

## ⚙️ Project Architecture

```
Data Sources → Cleaning → Feature Engineering → Model Training → Evaluation → Prediction
```

| Module             | Description                                                   |
| ------------------ | ------------------------------------------------------------- |
| `src/data_prep.py` | Data cleaning, feature construction, target mapping           |
| `src/train.py`     | Main training pipeline (cross-validation, model saving)       |
| `src/predict.py`   | Predicts new data and generates readable reports              |
| `models/`          | Stores trained model files and metadata                       |
| `outputs/`         | Stores prediction results, evaluation reports, visualizations |

---

## 📁 Folder Structure

```
exoplanet_mvp/
├── data/
│   ├── raw/             # Input CSV files (NASA datasets)
│   │   ├── koi.csv
│   │   ├── kepler.csv
│   │   └── tess.csv
│   └── clean/           # Cleaned and merged CSVs
│
├── models/              # Saved trained models
│   ├── koi_v1/
│   ├── kepler_v1/
│   └── combined_v1/
│
├── outputs/             # Prediction and evaluation results
│   ├── predictions.csv
│   ├── predictions_readable.txt
│   ├── metrics.json
│   └── plots/
│
├── src/                 # Source code
│   ├── data_prep.py
│   ├── train.py
│   ├── predict.py
│
└── README.md
```

---

## 🧩 Setup Instructions

### Requirements

* Python **3.10+**
* pip
* Virtual environment recommended

### Installation

```bash
git clone <your_repository_url>
cd exoplanet_mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🧠 Training a New Model

There are two main training modes:

### ✅ **Option 1 — Train on a Single Dataset**

For example, if you have a single file `koi.csv`:

```bash
python3 -m src.train --data data/raw/koi.csv --target has_planet --outdir models/koi_v1
```

**Explanation:**

* `--data` — path to your dataset or folder with multiple CSVs
* `--target` — name of the binary target (`has_planet`, auto-generated from `koi_disposition`)
* `--outdir` — folder where the trained model and reports will be saved

---

### ✅ **Option 2 — Train on Multiple Datasets (Combined)**

If you want to combine data from **Kepler**, **TESS**, and **K2**, just put all CSVs in `data/raw/` and run:

```bash
python3 -m src.train --data data/raw --target has_planet --outdir models/combined_v1
```

The script will automatically:

1. Merge all CSVs inside `data/raw/`
2. Clean and normalize the data
3. Train models and evaluate them
4. Save results in `models/combined_v1/`

---

### 🗂 Output Files

| File                    | Description                                  |
| ----------------------- | -------------------------------------------- |
| `best_model.joblib`     | The trained model                            |
| `feature_columns.json`  | List of model features                       |
| `best_threshold.txt`    | Optimal decision cutoff                      |
| `metrics.json`          | JSON summary of model performance            |
| `summary_report.txt`    | Human-readable overview of model performance |
| `roc_*.png`, `cm_*.png` | ROC & confusion plots                        |

---

## 🔁 Re-Training or Updating the Model

You can **retrain** or **update** the model at any time by simply running:

```bash
python3 -m src.train --data data/raw/new_dataset.csv --target has_planet --outdir models/all_v2
```

If you want to **overwrite** the existing model:

```bash
python3 -m src.train --data data/raw/koi.csv --target has_planet --outdir models/koi_v1
```

If you want to **train a new version** while keeping the old:

```bash
python3 -m src.train --data data/raw/koi.csv --target has_planet --outdir models/koi_v2
```

🧠 *Pro tip:* Each new folder (`*_v2`, `*_v3`, etc.) stores a full model snapshot — you can compare results easily later.

---

## 🪐 Running Predictions on New Data

After training, use your model to classify new exoplanet candidates:

```bash
python3 -m src.predict \
  --model models/koi_v1/best_model.joblib \
  --data data/raw/new_candidates.csv \
  --out outputs/predictions.csv \
  --features models/koi_v1/feature_columns.json \
  --threshold models/koi_v1/best_threshold.txt
```

### 🔍 Generated Files

| File                               | Description                                    |
| ---------------------------------- | ---------------------------------------------- |
| `outputs/predictions.csv`          | CSV file with predictions (0/1) and confidence |
| `outputs/predictions_readable.txt` | English summary for each object                |
| `outputs/predictions_summary.txt`  | Aggregate metrics across predictions           |

---

### 🧾 Example Output (`predictions_readable.txt`)

```
ID: Kepler-227 b
Decision: YES — likely exoplanet
Confidence: 0.982
Threshold: 0.600
Key features: koi_period=9.48, koi_prad=2.26, koi_steff=5455

ID: KOI-754.01
Decision: NO — likely false positive
Confidence: 0.142
Threshold: 0.600
Key features: koi_period=7.36, koi_depth=233.7, koi_steff=6227
```

---

## 📈 Example Performance

| Model               | Accuracy | F1   | ROC-AUC |
| ------------------- | -------- | ---- | ------- |
| Random Forest       | 0.87     | 0.87 | 0.94    |
| Logistic Regression | 0.85     | 0.86 | 0.92    |

---

## 🔬 How to Connect New Data

When you receive new datasets (e.g. `tess_new.csv`):

1. Copy them into the raw folder:

   ```bash
   cp /path/to/tess_new.csv data/raw/
   ```

2. Retrain the model on **all** available data:

   ```bash
   python3 -m src.train --data data/raw --target has_planet --outdir models/all_v3
   ```

3. The model will now incorporate both old and new data sources.

---

## 📚 Data Sources

* NASA Exoplanet Archive: [https://exoplanetarchive.ipac.caltech.edu/](https://exoplanetarchive.ipac.caltech.edu/)
* Kepler Mission Data Products
* TESS Exoplanet Candidate Catalog (TOI)


## 👩‍💻 Team **Project:** NASA Space Apps Challenge — Exoplanet AI 
**Team Members:** 
* **Bogdan** — Machine Learning & Fullstack Developer
* **Arsenii** — Data Engineering & Backend 
* **Kirill** — Model Optimization & Testing
* **Olya, Valya** — Documentation, Presentation & Theoretical Research 
* **Dima** — Data Analytics & Visualization
---