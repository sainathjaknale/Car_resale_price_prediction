# Car Resale Price Prediction & 5-Year Value Forecaster

A complete, end-to-end **pure-Python Machine Learning web application** that cleans raw Kaggle used-car listings, benchmarks six regression algorithms, predicts fair used-car resale prices in Indian Rupees (`₹`), visualizes regression model diagnostics, and forecasts **5-year future price depreciation** numerically and graphically.

- **Live Prototype (Render):** https://car-resale-price-prediction-r5pi.onrender.com/
- **GitHub Repository:** https://github.com/sainathjaknale/Car_resale_price_prediction
- **Official Project Report (PDF):** [docs/Car_Resale_Price_Prediction_Report.pdf](docs/Car_Resale_Price_Prediction_Report.pdf)

---

## Table of Contents

1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Stage 1 — Dataset & Pin-to-Pin Data Preprocessing](#3-stage-1--dataset--pin-to-pin-data-preprocessing)
4. [Stage 2 — Model Benchmarking, Selection & Training](#4-stage-2--model-benchmarking-selection--training)
5. [Stage 3 — Inference Mapping & 5-Year Forecasting Logic](#5-stage-3--inference-mapping--5-year-forecasting-logic)
6. [Stage 4 — Pure-Python Streamlit Frontend (4-Page Flow)](#6-stage-4--pure-python-streamlit-frontend-4-page-flow)
7. [Project File Structure](#7-project-file-structure)
8. [Local Setup, Retraining & Testing](#8-local-setup-retraining--testing)
9. [Cloud Deployment Guide (Render)](#9-cloud-deployment-guide-render)
10. [Team Collaboration & Git / GitHub Workflow](#10-team-collaboration--git--github-workflow)
11. [Limitations & Future Scope](#11-limitations--future-scope)
12. [Team & Mentorship](#12-team--mentorship)

---

## 1. Problem Statement & Objectives

### Problem Statement
Determining a fair resale price for a used car is difficult because pricing depends non-linearly on multiple factors—such as manufacturing year, odometer kilometers driven, fuel mileage, engine power, torque, seating capacity, and transmission type. Buyers risk overpaying and sellers risk underpricing when relying on guesswork. In addition, standard calculators usually ignore how much value the car will lose over the next 5 years, and raw datasets contain duplicates, missing values, and mixed text units.

### Key Objectives
- Clean and standardize raw Kaggle CarDekho listings into an ML-ready numeric dataset (`preprocessed_car_details.csv`).
- Evaluate six regression models objectively using 80/20 holdout testing and 5-fold cross-validation.
- Build an inference bridge (`predictor.py`) that converts **7 simple user inputs** into the trained model's **53 scaled and one-hot encoded features**.
- Deliver a **100% pure-Python Streamlit web application** (`app.py`) with a white-and-orange UI showing price predictions, regression diagnostic graphs, and a 5-year numerical + bar-graph depreciation forecast.
- Collaborate via dedicated GitHub branches (`bala`, `sailu`, `tejaswini`) and deploy live on Render.

---

## 2. End-to-End System Architecture

```mermaid
flowchart LR
    A["Raw Kaggle CSV<br/>Car details v3.csv<br/>(8,128 × 13)"] --> B["Preprocessing<br/>preprocessing.ipynb<br/>Deduplicate, Parse Units,<br/>Mean Impute, OHE, Scale"]
    B --> C["Clean Dataset<br/>preprocessed_car_details.csv<br/>(6,926 × 54)"]
    C --> D["Model Benchmarking<br/>train_model.py<br/>6 Regressors<br/>80/20 Split + 5-Fold CV"]
    D --> E["Winning Model Bundle<br/>Gradient Boosting (93.99% R²)<br/>artifacts/car_price_model.joblib"]
    E --> F["Inference & Forecast Engine<br/>predictor.py<br/>7 Inputs → 53 Features<br/>+ 5-Year Aging Simulation"]
    F --> G["Pure-Python Web UI<br/>app.py (Streamlit)<br/>4-Page Flow on Render"]
```

---

## 3. Stage 1 — Dataset & Pin-to-Pin Data Preprocessing

Implemented in [`preprocessing.ipynb`](preprocessing.ipynb), converting [`Car details v3.csv`](Car%20details%20v3.csv) into [`preprocessed_car_details.csv`](preprocessed_car_details.csv).

### 3.1 Raw Dataset Overview
- **Source File:** `Car details v3.csv` (Kaggle CarDekho dataset — chosen because it contains all required attributes including `name`, `km_driven`, `mileage`, `seats`, `transmission`, `torque`, `year`, and `selling_price`).
- **Raw Shape:** `8,128` rows × `13` columns.
- **Raw Missing Values:** `mileage` (`221`), `engine` (`221`), `max_power` (`215`), `torque` (`222`), `seats` (`221`).

| Column | Raw Format / Type | Role | Preprocessing Applied |
| :--- | :--- | :--- | :--- |
| `name` | String (e.g., `Maruti Swift Dzire VDI`) | Feature source | First word extracted as `brand` (32 brands); raw `name` dropped before encoding |
| `year` | Integer (`1983`–`2020`) | Numerical feature | Scaled with `StandardScaler` |
| `km_driven` | Integer | Numerical feature | Scaled with `StandardScaler` |
| `mileage` | String (`"23.4 kmpl"`, `"17.3 km/kg"`) | Numerical feature | Regex float extracted → Mean imputed → Scaled |
| `engine` | String (`"1248 CC"`) | Numerical feature | Regex float extracted → Mean imputed → Scaled |
| `max_power` | String (`"74 bhp"`, `" bhp"`) | Numerical feature | Regex float extracted (`" bhp"` → `NaN`) → Mean imputed → Scaled |
| `torque` | String (`"190Nm@ 2000rpm"`, `"12.7@ 2,700(kgm@ rpm)"`) | Numerical feature | Converted `kgm` to `Nm` → Mean imputed → Scaled |
| `seats` | Float (`2.0`–`14.0`) | Numerical feature | Mean imputed → Scaled |
| `fuel` | Categorical (`Diesel`, `Petrol`, `CNG`, `LPG`) | Categorical feature | One-Hot Encoded |
| `seller_type` | Categorical (`Individual`, `Dealer`, `Trustmark Dealer`) | Categorical feature | One-Hot Encoded |
| `transmission` | Categorical (`Manual`, `Automatic`) | Categorical feature | One-Hot Encoded |
| `owner` | Categorical (`First Owner` … `Test Drive Car`) | Categorical feature | One-Hot Encoded |
| `selling_price` | Integer (INR `₹`) | **Target Variable** | Kept unscaled in INR for direct price interpretability |

### 3.2 Step-by-Step Preprocessing Pipeline

1. **Duplicate Removal (`drop_duplicates`):**
   - Removed **`1,202` exact duplicate rows** (`8,128 → 6,926` unique rows).
   - *Why:* Duplicate rows inflate test scores if the same car appears in both training and test splits.

2. **Unit Parsing & Torque Normalization (`extract_numeric`, `parse_torque_nm`):**
   - Extracted leading floats using regex `r"([0-9]+\.?[0-9]*)"`.
   - Removed commas from torque strings (e.g., `"2,700"`).
   - When `"kgm"` appeared in `torque` and the extracted value was `< 65.0` (e.g., `12.7 kgm`, `22.4 kgm`, `51 kgm`), multiplied by **`9.80665`** to convert `kgm` to `Nm`. Values `>= 65.0` labeled with `kgm` (such as `115`, `130`, `145`, `190` in the raw Kaggle CSV) were preserved as `Nm`.
   - Missing counts after numeric parsing: `mileage: 208`, `engine: 208`, `max_power: 206`, `torque: 209`, `seats: 208`.

3. **Mean Imputation (`SimpleImputer(strategy="mean")`):**
   - Filled every missing numerical entry with the column's arithmetic mean across the `6,926` deduplicated rows (`0` nulls remaining):
     - `year`: `2013.4203`
     - `km_driven`: `73,995.6764`
     - `mileage`: `19.4653`
     - `engine`: `1430.8913`
     - `max_power`: `87.7269`
     - `torque`: `170.9546`
     - `seats`: `5.4347`

4. **One-Hot Encoding (`OneHotEncoder(sparse_output=False, handle_unknown="ignore")`):**
   - Encoded `['brand', 'fuel', 'seller_type', 'transmission', 'owner']` into **`46` binary (`0`/`1`) columns**.

5. **Feature Scaling (`StandardScaler`):**
   - Standardized the `7` numerical features using $z = \frac{x - \mu}{\sigma}$ so all numeric features have `mean = 0.0` and `std = 1.0`.
   - *Why:* Essential for linear and regularized models (`LinearRegression`, `Ridge`) while keeping tree-based splits invariant.

6. **Final Export:**
   - Saved `preprocessed_car_details.csv` with shape **`6,926` rows × `54` columns** (`7` scaled numeric + `46` one-hot encoded + `1` target `selling_price`) and **`0` null values**.

---

## 4. Stage 2 — Model Benchmarking, Selection & Training

Implemented in [`train_model.py`](train_model.py) and [`model_training.ipynb`](model_training.ipynb).

### 4.1 Evaluation Strategy
- Loaded `preprocessed_car_details.csv` (`6,926` rows, `53` feature columns `X`, `selling_price` target `y`).
- Performed an **80/20 train-test split** (`5,540` training rows / `1,386` test rows, `random_state=42`).
- Evaluated every candidate model on the held-out test set plus **5-fold cross-validation** on `X_train`:
  - **$R^2$ (Coefficient of Determination):** Proportion of price variance explained (`1.0` = perfect).
  - **RMSE (Root Mean Squared Error):** Penalizes large pricing errors in `₹`.
  - **MAE (Mean Absolute Error):** Average absolute error in `₹`.

### 4.2 Model Benchmark Results

| Rank | Regression Model | Test $R^2$ | 5-Fold CV $R^2$ | Test RMSE (`₹`) | Test MAE (`₹`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Gradient Boosting Regressor** *(Selected)* | **0.9399** | **0.9063** | **1,14,806** | **68,199** |
| 2 | Random Forest Regressor (`n_estimators=250`) | 0.9332 | 0.8907 | 1,20,997 | 71,276 |
| 3 | Extra Trees Regressor (`n_estimators=250`) | 0.8947 | 0.8981 | 1,51,942 | 77,192 |
| 4 | Decision Tree Regressor | 0.8619 | 0.8284 | 1,74,066 | 92,231 |
| 5 | Ridge Regression (`alpha=1.0`) | 0.6988 | 0.7268 | 2,57,023 | 1,33,071 |
| 6 | Linear Regression | 0.6921 | 0.7247 | 2,59,866 | 1,32,593 |

### 4.3 Why Gradient Boosting Regressor Won
- **Non-Linear Market Behavior:** Budget hatchbacks and luxury sedans follow very different depreciation curves and brand multipliers, causing linear models (`69.21%`–`69.88%` $R^2$) to underfit.
- **Sequential Error Correction:** `GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42)` builds 300 shallow trees sequentially, where each tree fits the residual errors left by previous trees—surpassing both Random Forest (`93.32%`) and Single Decision Tree (`86.19%`).
- **Lightweight Artifact:** Serialized with `joblib.dump(..., compress=3)` into [`artifacts/car_price_model.joblib`](artifacts/car_price_model.joblib) (`443 KB`), making cloud startup and prediction instantaneous.

### 4.4 Top Price-Driving Features
From `best_model.feature_importances_` (saved in [`artifacts/model_metrics.json`](artifacts/model_metrics.json)):

| Rank | Feature | Importance |
| :---: | :--- | :---: |
| 1 | `max_power` | **50.51%** |
| 2 | `year` | **22.88%** |
| 3 | `torque` | **14.28%** |
| 4 | `km_driven` | **2.82%** |
| 5 | `mileage` | **1.97%** |
| 6 | `engine` | **1.25%** |
| 7 | `transmission_Automatic` | **0.68%** |
| 8 | `brand_Mercedes-Benz` | **0.67%** |
| 9 | `transmission_Manual` | **0.64%** |
| 10 | `brand_Audi` | **0.57%** |

---

## 5. Stage 3 — Inference Mapping & 5-Year Forecasting Logic

Implemented in [`predictor.py`](predictor.py).

### 5.1 Mapping 7 Homepage Inputs to 53 Model Features
The web form asks the user for **7 simple inputs**:
`car_model`, `km_driven`, `mileage`, `seats`, `transmission`, `torque`, `year`.

Inside `build_feature_dataframe()` and `_resolve_car_specs()`:
1. **Known Catalog Model:** If `car_model` exists in `car_catalog` (built from all unique models in `Car details v3.csv`), its historical median `engine` (CC), `max_power` (bhp), and modal `fuel` are retrieved alongside `brand`, defaulting `seller_type = "Individual"` and `owner = "First Owner"`.
2. **Custom Car Model:** If the user checks *"Enter a custom car model name"*, `_match_brand()` matches the manufacturer brand from the entered name, and auxiliary `LinearRegression` models (`torque_to_engine_coef`, `torque_to_power_coef`) estimate `engine` (clamped to `[624, 3600]` CC) and `max_power` (clamped to `[37, 400]` bhp) directly from the entered `torque`. Fuel defaults to `"Diesel"` when `mileage >= 21.0` kmpl, otherwise brand default.
3. **Standardization & Encoding:** All 7 numeric features are scaled using the saved training `scaler_mean` and `scaler_scale`, and matching one-hot flags (`brand_*`, `fuel_*`, `seller_type_*`, `transmission_*`, `owner_*`) are set to `1.0`.
4. **Post-2020 Handling & Floor:** Since `Car details v3.csv` covers `1983`–`2020`, `year` is capped at `2020` for tree lookup and scaled monotonically by `min(1.30, 1.05 ** (year - 2020))` when `year > 2020`, with a minimum resale floor of `₹35,000`.

### 5.2 Five-Year Depreciation Forecast (`predict_five_year_variation`)
Starting from the current predicted price (`Horizon = "Current"`), for each future horizon $h \in \{1, 2, 3, 4, 5\}$:
- Simulates aging by stepping `effective_year = max(1990, year - h)` and adding typical annual driving `projected_km = km_driven + h * 10,000`.
- Evaluates the trained Gradient Boosting model at each future state, applying a monotonic guard `min(raw_future_pred, prev_price * 0.93)` with floor `₹25,000` so projections never flatten at tree boundaries.
- Outputs `Calendar Year`, `Projected KM`, `Predicted Price (₹)`, `Annual Drop (₹)`, `Annual Drop (%)`, and `Value Retained (%)`, formatted in Indian numbering (`format_inr`, e.g., `₹ 5,34,231`).

---

## 6. Stage 4 — Pure-Python Streamlit Frontend (4-Page Flow)

Implemented in [`app.py`](app.py) with custom CSS + [`.streamlit/config.toml`](.streamlit/config.toml) (`primaryColor = "#F97316"`, `backgroundColor = "#FFFFFF"`, `secondaryBackgroundColor = "#FFF7ED"`, `textColor = "#1E293B"`).

1. **Page 1 (`home`) — Car Details:**
   - Top 4-step progress stepper (`1 Car Details` → `2 Price Prediction` → `3 Model Graphs` → `4 5-Year Forecast`).
   - Catalog car selector (pre-fills model defaults cleanly while keeping all fields editable) + custom car model checkbox.
   - 7 inputs: `Car Model`, `KM Driven`, `Mileage (kmpl)`, `Seats`, `Transmission`, `Torque (Nm)`, `Year of Manufacturing`.
   - Bottom button: **`Show Price Prediction`**.

2. **Page 2 (`prediction`) — Price Prediction:**
   - Spotlight card showing the estimated resale value in `₹` and `₹ Lakhs`, plus a ±6% fair market band and model accuracy badge (`Test R² 93.99%`).
   - 7-tile vehicle specification summary + **`← Edit Car Details`** (preserving entered values) and **`Show in Visualization Graphs of that Regression Model`**.

3. **Page 3 (`visualizations`) — Model Graphs:**
   - 4 KPI cards (`Test R² = 93.99%`, `5-Fold CV R² = 90.63%`, `RMSE = ₹ 1,14,806`, `MAE = ₹ 68,199`).
   - 4 Matplotlib diagnostic charts: Model Accuracy Comparison, Actual vs. Predicted scatter plot, Residual Error Distribution histogram, and Top 10 Influential Features.
   - Expandable full benchmark table + **`Price Variation of Further 5 Years`** button.

4. **Page 4 (`forecast`) — 5-Year Forecast:**
   - Summary KPI cards (`Current Estimated Value`, `Projected Value in Year +5`, `5-Year Depreciation`).
   - Orange-gradient **Bar Graph** with INR labels above every bar (`Current` through `Year +5`).
   - **Numerical Breakdown Table** (`Horizon`, `Calendar Year`, `Projected Odometer`, `Predicted Resale Price`, `Yearly Drop`, `Yearly Drop (%)`, `Retained Value`).

---

## 7. Project File Structure

```text
Car_Resale_Price_calculator/
├── .streamlit/
│   └── config.toml                              # White & orange Streamlit theme configuration
├── artifacts/
│   ├── car_price_model.joblib                   # Trained Gradient Boosting bundle + catalog + scaler stats
│   └── model_metrics.json                       # 6-model benchmark results & top feature importances
├── docs/
│   └── Car_Resale_Price_Prediction_Report.pdf   # Official black-only 15-page project documentation
├── Car details v3.csv                           # Primary raw Kaggle dataset (8,128 rows, 13 columns)
├── CAR DETAILS FROM CAR DEKHO.csv               # Additional Kaggle CarDekho CSV (4,340 rows)
├── car data.csv                                 # Additional Kaggle car CSV (301 rows)
├── car details v4.csv                           # Additional Kaggle CarDekho v4 CSV (2,059 rows)
├── preprocessing.ipynb                          # Executed Jupyter notebook: raw CSV -> preprocessed CSV
├── preprocessed_car_details.csv                 # Clean ML-ready dataset (6,926 rows, 54 columns, 0 nulls)
├── train_model.py                               # Reproducible training, comparison & artifact export script
├── model_training.ipynb                         # Executed Jupyter notebook with benchmark plots
├── predictor.py                                 # Feature scaling/OHE mapping, prediction & 5-year forecast
├── app.py                                       # 4-page pure-Python Streamlit web application
├── requirements.txt                             # Python dependencies
├── .gitignore                                   # Excludes .venv, __pycache__, .DS_Store, .vscode
└── README.md                                    # Complete pin-to-pin project documentation
```

---

## 8. Local Setup, Retraining & Testing

### Prerequisites
- Python `3.10+` (developed on Python `3.14`)

### Installation & Run
```bash
# 1. Clone the repository
git clone https://github.com/sainathjaknale/Car_resale_price_prediction.git
cd Car_resale_price_prediction

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Re-run training & regenerate artifacts/car_price_model.joblib
python train_model.py

# 5. Start the Streamlit web application
streamlit run app.py
```

### Automated Verification
- Verified all 4 pages, state preservation, custom car input, model visualizations, and 5-year forecast table using Streamlit's `AppTest` (`streamlit.testing.v1.AppTest`) with zero exceptions or warnings.
- Verified live deployed prototype at https://car-resale-price-prediction-r5pi.onrender.com/ across all 4 pages (`HTTP 200`).

---

## 9. Cloud Deployment Guide (Render)

1. Push complete project code (including `app.py`, `predictor.py`, `train_model.py`, `requirements.txt`, `.streamlit/config.toml`, `Car details v3.csv`, `preprocessed_car_details.csv`, and `artifacts/`) to `main` on GitHub.
2. Create a new **Web Service** on [Render](https://dashboard.render.com/) connected to `sainathjaknale/Car_resale_price_prediction`.
3. Configure:
   - **Branch:** `main`
   - **Runtime:** `Python 3`
   - **Build Command:**
     ```bash
     pip install -r requirements.txt && python train_model.py
     ```
     *(Re-running `train_model.py` during build guarantees `artifacts/car_price_model.joblib` matches the exact `scikit-learn` and `numpy` versions installed in Render's container.)*
   - **Start Command:**
     ```bash
     streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
     ```
   - **Root Directory:** *(leave blank)*

---

## 10. Team Collaboration & Git / GitHub Workflow

The repository uses three feature branches merged into `main` via Pull Requests:
- **`bala`** — Data preprocessing (`preprocessing.ipynb`, `preprocessed_car_details.csv`, `.gitignore`)
- **`sailu`** — Model training & selection (`train_model.py`, `model_training.ipynb`, `artifacts/`)
- **`tejaswini`** — Streamlit frontend & deployment (`app.py`, `predictor.py`, `requirements.txt`, `.streamlit/config.toml`)

### Git Commands Used
```bash
# Initialize Git and configure contributor identity
git init
git config --global user.name "<github_username>"
git config --global user.email "<github_email>"
git config --global --list

# Connect remote GitHub repository and verify status
git remote add origin https://github.com/sainathjaknale/Car_resale_price_prediction.git
git status
git remote -v

# Create/switch branch, stage selected files, commit, and push
git branch
git switch -c "<branch_name>"      # Create & switch (e.g., bala, sailu, tejaswini)
git switch "<branch_name>"         # Switch to an existing branch
git add <file1> <file2> ...        # Use .gitignore to ignore .venv / .env / cache files
git commit -m "Descriptive message"
git push -u origin <branch_name>   # Authenticate using Fine-Grained PAT as password
```

---

## 11. Limitations & Future Scope

### Current Limitations
- Training data covers vehicle years `1983`–`2020`; newer manufacturing years (`2021`–`2026`) rely on mild monotonic scaling.
- Dataset does not include city/state registration region, accident history, service records, or physical inspection scores.

### Future Scope
- Incorporate `2021`–`2026` used-car listings and regional market price multipliers.
- Add vehicle condition, service history, and insurance claim features.
- Add side-by-side car comparison and an EMI / total ownership cost calculator.

---

## 12. Team & Mentorship

- **Institution:** RGUKT IIIT Srikakulam
- **Department / Year:** First Year of AI & ML (`2026`–`2027`)
- **Project Mentor:** Satish Kumar ch (Assistant Professor, CSE)

| S.No | Member Name | Roll No | ID No | GitHub Username | Branch | Responsibility |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 1 | **Bala Srinivas** | 4 | `S240112` | `balasivasaisrinivas` | `bala` | Dataset cleaning, deduplication, mean imputation, OHE & scaling |
| 2 | **Sailu (Sainath Jaknale)** | 5 | `S240117` | `sainathjaknale` | `sailu` | Repo owner, 6-model benchmarking, Gradient Boosting training & PR reviews |
| 3 | **Tejaswini** | 6 | `S240134` | `s240134-tech` | `tejaswini` | White-and-orange 4-page Streamlit UI, 5-year visualizer & Render deploy |
