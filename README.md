# 🚀 Predicting SpaceX Falcon 9 First-Stage Landing Success
### IBM Applied Data Science Capstone · End-to-End Machine Learning Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Plotly-Dash-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/Folium-Maps-77B829?style=for-the-badge&logo=leaflet&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQLite-SQL-003B57?style=for-the-badge&logo=sqlite&logoColor=white"/>
  <img src="https://img.shields.io/badge/IBM-Capstone-054ADA?style=for-the-badge&logo=ibm&logoColor=white"/>
</p>

---

## 📌 Project Overview

SpaceX has disrupted the commercial space launch industry by making the **Falcon 9 first stage reusable** — reducing launch costs from **$165M+ (competitors) to $62M**. The key to this cost advantage is successfully landing and recovering the booster after each mission.

This project builds a **complete, production-grade data science pipeline** — from raw API data collection through to a deployed interactive dashboard and four trained machine learning classifiers — to answer one critical business question:

> **Can we predict whether a Falcon 9 first stage will land successfully, and thereby estimate the true cost of a SpaceX launch?**

This capability is directly valuable to any company seeking to bid competitively against SpaceX for commercial launch contracts.

---

## 👤 Author

| Field | Details |
|-------|---------|
| **Name** | Jack Pumpuni Frimpong-Manso |
| **Affiliation** | Amazon Logistik Achim GmbH · Guest Scientist, ZMT Bremen (Leibniz Centre for Tropical Marine Research) |
| **Programme** | IBM Data Science Professional Certificate — Applied Data Science Capstone |
| **Scholarship** | DAAD Scholar |
| **Date** | April 2026 |
| **LinkedIn** | [linkedin.com/in/jack-pumpuni-frimpong-manso](https://linkedin.com/in/jack-pumpuni-frimpong-manso) |

---

## 🏆 Key Results at a Glance

| Metric | Value |
|--------|-------|
| Falcon 9 launches analysed | **90** |
| Overall landing success rate | **66.67%** |
| Best ML model | **Decision Tree (CV accuracy ~87.5%)** |
| All-model test accuracy | **83.3%** (15/18 correct) |
| Most-used launch site | **CCAFS SLC-40** (55 launches) |
| Total features after encoding | **83** |
| SQL queries completed | **10** |
| ML classifiers compared | **4** (LR · SVM · DT · KNN) |

---

## 🗂️ Repository Structure

```
📦 spacex-falcon9-landing-prediction/
│
├── 📓 NOTEBOOKS
│   ├── spacex_01_data_collection_api.ipynb    ← SpaceX REST API → raw dataset
│   ├── spacex_02_data_wrangling.ipynb         ← Cleaning, encoding, class labels
│   ├── spacex_03_eda_sql.ipynb                ← 10 SQL queries on SQLite
│   ├── spacex_04_eda_dataviz.ipynb            ← Matplotlib & Seaborn EDA
│   ├── spacex_05_folium_map.ipynb             ← Interactive Folium launch maps
│   ├── spacex_06_ml_prediction.ipynb          ← ML pipeline & model comparison
│   └── dv_final_part1_visualizations.ipynb   ← Recession impact visualisations
│
├── 📊 DASHBOARD
│   └── dv_final_part2_dashboard.py            ← Plotly Dash interactive app
│
├── 📄 REPORT
│   └── Data_Science_Capstone_Project_Report.pdf
│
├── requirements.txt                            ← All Python dependencies
└── README.md                                   ← This file
```

---

## 📓 Notebook Descriptions

### `spacex_01_data_collection_api.ipynb` — Data Collection via SpaceX API

**Objective:** Collect and structure raw launch data from the SpaceX REST API v4.

**Pipeline:**
```
GET /v4/launches/past
    ↓ pd.json_normalize()
    ↓ Enrich: /rockets/ · /launchpads/ · /payloads/ · /cores/
    ↓ Filter: single-core, single-payload, Falcon 9 only, ≤ 13 Nov 2020
    ↓ Impute: PayloadMass ← column mean
    → dataset_part_1.csv (90 rows × 17 columns)
```

| Finding | Value |
|---------|-------|
| Total Falcon 9 launches | 90 (after removing 4 Falcon 1) |
| Missing LandingPad values | 26 (retained intentionally) |
| First static fire date | 2006 |
| Date range | 2006 – 13 Nov 2020 |

---

### `spacex_02_data_wrangling.ipynb` — Data Wrangling & Feature Engineering

**Objective:** Clean, encode, and create the binary target variable for ML.

**Key Steps:**
- `value_counts()` → launch frequency per site and orbit type
- Binary class label: `1 = success`, `0 = failure` via `bad_outcomes` set
- `pd.get_dummies()` on `Orbit`, `LaunchSite`, `LandingPad`, `Serial`
- All features cast to `float64`

| Metric | Value |
|--------|-------|
| Most launches | CCAFS SLC-40 (55) |
| Success rate | **66.67%** |
| GTO launches | 27 |
| Successful drone ship landings (ASDS) | 41 |
| Features after One-Hot Encoding | **83** |

---

### `spacex_03_eda_sql.ipynb` — Exploratory Data Analysis with SQL

**Objective:** Query the SpaceX dataset with 10 targeted SQL tasks using SQLite.

| Task | Query | Key Finding |
|------|-------|-------------|
| 1 | `SELECT DISTINCT Launch_Site` | 4 unique sites |
| 2 | `LIKE 'CCA%' LIMIT 5` | CCAFS records |
| 3 | `SUM(PAYLOAD_MASS__KG_)` | NASA CRS total payload |
| 4 | `AVG(PAYLOAD_MASS__KG_)` | F9 v1.1 average payload |
| 5 | `MIN(Date)` – ground pad success | First successful ground landing |
| 6 | Drone ship + 4000–6000 kg | F9 FT B1022, F9 FT B1026 |
| 7 | `GROUP BY Mission_Outcome` | Full outcome distribution |
| 8 | Subquery: `MAX(PAYLOAD_MASS__KG_)` | B5 series: 15,600 kg max |
| 9 | `substr(Date,…)` for 2015 | Jan & Apr 2015 drone ship failures |
| 10 | `ORDER BY Count DESC` 2010–2017 | Success (drone ship) trending up |

---

### `spacex_04_eda_dataviz.ipynb` — EDA with Matplotlib & Seaborn

**Objective:** Uncover visual patterns between launch variables and success.

| Task | Chart | Key Insight |
|------|-------|-------------|
| 1 | FlightNumber vs LaunchSite (catplot) | Later flights → higher success; KSC LC-39A dominates recent launches |
| 2 | PayloadMass vs LaunchSite | VAFB SLC-4E: no payloads > 10,000 kg |
| 3 | Orbit success rate (bar) | ES-L1, GEO, HEO, SSO, VLEO → 100% success |
| 4 | FlightNumber vs Orbit | LEO success rises with flights; GTO flat |
| 5 | PayloadMass vs Orbit | Heavy payloads succeed in LEO, ISS, Polar |
| 6 | Yearly success trend (line) | Sharp improvement post-2015 |
| 7 | One-Hot Encoding | 12 → 83 feature columns |
| 8 | Float64 cast | Ready for StandardScaler + ML |

---

### `spacex_05_folium_map.ipynb` — Interactive Visual Analytics with Folium

**Objective:** Map launch sites, outcomes, and proximity distances interactively.

**Features built:**
- `folium.Circle` + `DivIcon` labels for all 4 launch sites
- `MarkerCluster` with **green** (success) / **red** (failure) icons
- `MousePosition` plugin for live coordinate capture
- `PolyLine` distance markers to coastline, city, railway, highway

| Proximity | Distance from CCAFS LC-40 |
|-----------|--------------------------|
| Atlantic coastline | ~0.54 km |
| Nearest railway | ~1.2 km |
| US-1 Highway | ~0.9 km |
| City (Titusville, FL) | ~25 km |

**Geographical insight:** All launch sites are ≤ 1 km from the coast, within 28–34° latitude, and > 20 km from the nearest city — a deliberate pattern for safety and orbital efficiency.

---

### `spacex_06_ml_prediction.ipynb` — Machine Learning Prediction

**Objective:** Train, tune, and compare 4 ML classifiers to predict landing success.

**Pipeline:**
```
dataset_part_3.csv (83 features)
    ↓ StandardScaler (zero mean, unit variance)
    ↓ train_test_split (80/20, random_state=2)
    ↓ GridSearchCV (cv=10, 10-fold cross-validation)
    ↓ 4 classifiers compared
    → Best model: Decision Tree
```

| Model | Best CV Accuracy | Test Accuracy | Best Hyperparameters |
|-------|-----------------|---------------|----------------------|
| Logistic Regression | ~84.6% | **83.3%** | C=0.01, l2, lbfgs |
| Support Vector Machine | ~84.6% | **83.3%** | kernel=rbf, C=1.0, γ=0.01 |
| **Decision Tree** ✅ | **~87.5%** | **83.3%** | gini, max_depth=2, best |
| K-Nearest Neighbours | ~84.6% | **83.3%** | k=10, auto, p=1 |

**Confusion matrix (all models):** 15/18 correct · 3 false positives · 0 false negatives

> **Recommended model: Decision Tree** — highest cross-validation accuracy (87.5%) and fully interpretable for business stakeholders.

---

### `dv_final_part1_visualizations.ipynb` — Recession Impact Visualisations

**Objective:** Analyse the impact of economic recessions on XYZAutomotives sales.

| Task | Chart Type | Focus |
|------|-----------|-------|
| 1.1 | Line | Automobile sales year-over-year fluctuation |
| 1.2 | Line | Ad spend vs sales (non-recession periods) |
| 1.3 | Seaborn Bar | Vehicle type sales: recession vs non-recession |
| 1.4 | Subplots | GDP during recession and non-recession |
| 1.5 | Bubble | Seasonality impact on sales volume |
| 1.6 | Scatter | Average price vs sales volume (recession) |
| 1.7 | Pie | Ad expenditure: recession vs non-recession |
| 1.8 | Pie | Ad spend by vehicle type (recession) |
| 1.9 | Line | Unemployment rate effect on vehicle sales |

---

### `dv_final_part2_dashboard.py` — Interactive Plotly Dash Dashboard

**Objective:** Build a fully interactive, callback-driven analytics dashboard.

```bash
# Run locally
pip install -r requirements.txt
python dv_final_part2_dashboard.py
# → http://127.0.0.1:8050
```

**Architecture:**

```
Layout
├── Dropdown 1: Report Type  (Recession Period / Yearly Statistics)
├── Dropdown 2: Year         (enabled only for Yearly mode)
└── Output Container (2×2 grid)
      ↕ callback @app.callback
      ├── Recession Mode → 4 charts (line, bar, pie, line)
      └── Yearly Mode   → 4 charts (line+vline, line, bar, pie)
```

| Mode | Charts |
|------|--------|
| **Recession** | Avg sales by year · Sales by vehicle type · Ad spend pie · Unemployment vs sales |
| **Yearly** | All-years trend with year marker · Monthly sales · Vehicle type bar · Ad spend pie |

---

## 🛠️ Technologies & Libraries

| Category | Stack |
|----------|-------|
| **Language** | Python 3.9+ |
| **Data** | Pandas · NumPy |
| **Visualisation** | Matplotlib · Seaborn · Plotly Express |
| **Dashboard** | Plotly Dash · dcc · html · callbacks |
| **Maps** | Folium · MarkerCluster · MousePosition · DivIcon |
| **SQL** | SQLite · ipython-sql · SQLAlchemy |
| **ML** | Scikit-learn (LR · SVM · DT · KNN · GridSearchCV · StandardScaler) |
| **API** | SpaceX REST API v4 · requests |
| **Reports** | ReportLab · nbformat |
| **Environment** | Jupyter Notebook · IBM Skills Network |

---

## ⚙️ Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/jackpumpuni/spacex-falcon9-landing-prediction.git
cd spacex-falcon9-landing-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch any notebook
jupyter notebook spacex_01_data_collection_api.ipynb

# 4. Run the Dash dashboard
python dv_final_part2_dashboard.py
# Open: http://127.0.0.1:8050
```

---

## 💡 Key Insights & Business Value

### Technical Findings
- **Flight number** is the strongest predictor of landing success — SpaceX's iterative learning is measurable in the data
- **GTO orbit** missions show no improvement trend regardless of experience, due to high delta-V requirements leaving insufficient fuel for landing
- **CCAFS SLC-40** is the workhorse site (61% of all launches); **KSC LC-39A** has the highest recent success rate
- All 4 ML models achieved identical 83.3% test accuracy — the dataset size (90 samples) is the primary constraint, not the algorithm choice

### Business Value
```
83.3% prediction accuracy
→ Correct in 5 of every 6 bids
→ $100M+ cost differential per launch
→ Potential $500M+ in accurate competitive bidding over 6 launches
```

### Innovative Insights
1. **Cost arbitrage model:** A real-time landing prediction API could become a commercial product for launch brokerage firms
2. **GTO anomaly:** Orbital mechanics creates a hard ceiling on reusability for heavy GTO missions — no amount of experience overcomes this
3. **Equatorial clustering:** All launch sites cluster near 28–34° N latitude, maximising Earth's rotational velocity contribution to orbital insertion
4. **Post-2015 inflection:** The 2015–2017 success rate surge directly tracks the introduction of F9 Full Thrust — a quantifiable engineering milestone

---

## 📊 Model Performance Summary

```
┌─────────────────────┬──────────────┬───────────────┬──────────────────────────────────┐
│ Model               │ CV Accuracy  │ Test Accuracy │ Best Parameters                  │
├─────────────────────┼──────────────┼───────────────┼──────────────────────────────────┤
│ Logistic Regression │    84.6%     │    83.3%      │ C=0.01, l2, lbfgs                │
│ SVM                 │    84.6%     │    83.3%      │ rbf kernel, C=1.0, γ=0.01        │
│ Decision Tree ✅    │    87.5%     │    83.3%      │ gini, max_depth=2, best splitter  │
│ KNN                 │    84.6%     │    83.3%      │ k=10, algorithm=auto, p=1         │
└─────────────────────┴──────────────┴───────────────┴──────────────────────────────────┘

Confusion Matrix (all models):
  True Positives:  12  (landed → predicted landed)
  True Negatives:   3  (not landed → predicted not landed)
  False Positives:  3  (not landed → predicted landed)  ← only error type
  False Negatives:  0  (landed → predicted not landed)  ✅
```

---

## 🔭 Future Work

| Direction | Approach |
|-----------|----------|
| **Larger dataset** | Web-scrape Wikipedia for 2020–2024 Falcon 9/Heavy launches |
| **Deep learning** | LSTM on telemetry time-series for real-time in-flight prediction |
| **Cost calculator** | Wrap prediction probability into a REST API endpoint |
| **Bayesian methods** | Add calibrated confidence intervals to every prediction |
| **Transfer learning** | Pre-train on Falcon 1 data; fine-tune on Falcon 9 |

---

## 📑 Final Report

The complete 13-page capstone report (`Data_Science_Capstone_Project_Report.pdf`) covers all methodology, results, and insights — formatted for IBM AI auto-grader submission.

---

## 📄 License & Attribution

- Lab templates and datasets © IBM Corporation / IBM Skills Network
- Analysis, code, and insights © Jack Pumpuni Frimpong-Manso, 2026
- Course: IBM Data Science Professional Certificate — Applied Data Science Capstone (Coursera)
- Haider, M. (2015). *Getting Started with Data Science*. IBM Press.

---

<p align="center">
  <i>Built with 🔬 scientific rigour · 💻 clean code · 📊 actionable insights</i><br/>
  <i>IBM Applied Data Science Capstone · April 2026</i>
</p>
