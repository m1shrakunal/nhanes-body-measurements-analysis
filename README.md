# Body Measurements Analysis using NumPy: NHANES 2017–2020 (pre-pandemic cycle) Male vs Female

An interactive **Streamlit** web application and reproducible **Jupyter** report comparing adult male and female body measurements from the U.S. CDC **NHANES 2017–March 2020 (pre-pandemic cycle)** dataset (`n = 4,081` males, `n = 4,221` females, aged 18+). Built from first principles with **NumPy**, **SciPy**, **Matplotlib**, **pandas**, and **Streamlit** (no `scikit-learn`), the project pairs statistical inference with leak-free `np.linalg.lstsq` regression and `np.linalg.svd` PCA.

- **Live Demo:** [nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app](https://nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app/)
- **Educational Demo Notice:** *Educational demo, not medical advice.*

---

## App Preview

> **Streamlit App Screenshot:** `[Add screenshot of app.py here — e.g. docs/app_screenshot.png — after deployment]`

### Notebook Key Findings Dashboard

![Key Findings Dashboard](figures/key_findings_dashboard.png)

---

## Problem

Single summary metrics such as BMI often mask meaningful sex differences in body proportion, distribution shape, and regional circumference. The goal of this project is to quantify how adult male and female anthropometric distributions differ, evaluate how well body weight tracks height and three circumferences using transparent linear algebra (`np.linalg.lstsq`), and present those findings in both a formal analytical notebook and an accessible interactive web app.

---

## Data

- **Source:** U.S. Centers for Disease Control and Prevention (CDC), **National Health and Nutrition Examination Survey (NHANES)**, 2017–March 2020 pre-pandemic cycle (`P_BMX` Body Measures and `P_DEMO` Demographic Variables, published May 2021), redistributed via [`gagolews/teaching-data`](https://github.com/gagolews/teaching-data) (public domain).
- **Files and sizes:**
  - `nhanes_adult_male_bmx_2020.csv` — cleaned shape **`(4081, 7)`** adult males (`≥ 18` years)
  - `nhanes_adult_female_bmx_2020.csv` — cleaned shape **`(4221, 7)`** adult females (`≥ 18` years)
  - **Path note:** The CSVs in the **repository root** are kept for `capstone1_nhanes_body_analysis.ipynb`, while the copies in **`data/`** are used by the Streamlit app (`app.py`).
- **Format note:** Each CSV starts with 18 `#`-prefixed comment lines followed by one quoted header row (`"BMXWT","BMXHT",...`). After skipping comments and parsing the header cleanly, all **8,302** records have **zero missing, infinite, or non-positive values**.
- **Base columns (7):** `Weight (kg)`, `Standing Height (cm)`, `Upper Arm Length (cm)`, `Upper Leg Length (cm)`, `Arm Circumference (cm)`, `Hip Circumference (cm)`, `Waist Circumference (cm)`.
- **Derived indices (3):** `BMI (kg/m²) = weight / (height/100)²`, `Waist-to-Height Ratio (WHtR) = waist / height`, `Waist-to-Hip Ratio (WHR) = waist / hip`.

---

## Approach

- **Descriptive & visual analysis (`src/data.py`, `src/stats_utils.py`, notebook):** Shared-scale histograms, side-by-side boxplots, location/dispersion/shape aggregates (`ddof=1` for sample SD, variance, and z-scores; SciPy defaults for skewness and excess kurtosis), Okabe–Ito colour-blind-friendly palette (`#D55E00` female, `#0072B2` male).
- **Statistical inference:** Welch's two-sample *t*-test, Mann–Whitney *U* test (in notebook), pooled-SD Cohen's *d* (`"Very large"` reserved for `|d| > 1.2`), and a **10,000-resample loop-based percentile bootstrap 95% CI** (`np.random.default_rng(42)`) for male − female mean weight difference. In the app's Compare tab, effect size and CI are shown before the *p*-value.
- **NumPy OLS regression (`src/model.py`):** Separate female and male models predicting `Weight (kg)` from `Standing Height (cm)`, `Waist Circumference (cm)`, `Hip Circumference (cm)`, and `Arm Circumference (cm)` using `np.linalg.lstsq`, **independent 80/20 splits (`seed=42` per sex)**, and **training-set-only standardisation** (`ddof=1`). Train and test metrics are reported side by side. The Predictor tab validates inputs against `INPUT_RANGES`, warns on 1st–99th percentile extrapolation, and computes BMI **only** when a user enters their own actual weight.
- **PCA & extensions (notebook):** SVD-based PCA (`np.linalg.svd`) on the seven standardised original measurements, WHO BMI & `WHtR ≥ 0.5` screening distributions, dual-rule outlier diagnostics (`1.5 × IQR` vs `|z| > 3` with upper-tail gap inspection), and a `log(weight)` residual-curvature check.
- **Testing (`tests/`):** Offline `pytest` suite covering data integrity, statistics/boundary checks, model metrics & input validation, and Streamlit `AppTest` smoke/interaction tests across all 4 tabs.

---

## Results

- **Male − Female differences (Cohen's *d*, pooled SD):**
  - **Standing Height (cm):** `+13.6902 cm`, **`d = +1.8592` (Very large)**, Welch *p* `< 1e-300`
  - **Waist-to-Hip Ratio:** `+0.0709`, **`d = +0.9478` (Large)**, Welch *p* `< 1e-300`
  - **Weight (kg):** `+10.9608 kg`, **`d = +0.5102` (Medium)**, **95% bootstrap CI `[10.02, 11.87] kg`**, Welch *p* `8.270e-116`
  - **Waist-to-Height Ratio:** `−0.0296`, **`d = −0.2927` (Small)**, females higher, Welch *p* `2.567e-40`
  - **Waist Circumference (cm):** `+3.3013 cm`, **`d = +0.1944` (Negligible/Tiny)**, Welch *p* `9.474e-19`
- **Screening categories (not diagnoses):** WHO Obese (`≥ 30.0`) shares are **44.23%** (female) vs **38.05%** (male); Overweight (`25–29.9`) shares are **27.86%** (female) vs **35.63%** (male); **`WHtR ≥ 0.5`** shares are **84.72%** (female) vs **81.74%** (male).
- **Correlations & outliers (notebook):** In females, weight, waist, hip, and BMI correlate strongly (`r = 0.8974–0.9466`), while height vs BMI is negligible (`r = 0.0331`). Flagged outliers under `1.5 × IQR` (`1.18%–2.57%`) and `|z| > 3` (`0.50%–1.20%`) lie strictly in the upper tail; the largest values are isolated yet physically plausible and are retained.
- **NumPy OLS weight models (`seed = 42`, independent 80/20 splits):**
  - **Female (`n_train = 3,376`, `n_test = 845`):** Train `R² = 0.9603`, **Test `R² = 0.9656`**, **Test `RMSE = 3.967 kg`** (`VIF = 1.06–6.77`)
  - **Male (`n_train = 3,264`, `n_test = 817`):** Train `R² = 0.9664`, **Test `R² = 0.9661`**, **Test `RMSE = 3.891 kg`** (`VIF = 1.16–7.01`)
  - Train and test performance are close for both sexes. High `R²` is expected because weight and body circumferences are naturally strongly correlated.
  - Follow-up `log(weight)` check (notebook B4.3): log-scale heteroscedasticity decreased (`SD` ratio `2.03× → 1.20×` female, `2.32× → 1.13×` male), while curvature flipped to an inverted U (`back-transformed RMSE = 4.404 kg` female, `4.235 kg` male).
- **PCA (notebook B5):** Two SVD components explain **86.15%** (female) and **85.58%** (male) of variance; PC1 reflects overall body size (`r(PC1, Weight) = 0.9738` female, `0.9674` male).

---

## Project Structure

```text
.
├── app.py                                 # 4-tab Streamlit web application
├── src/
│   ├── __init__.py
│   ├── data.py                            # CSV loading, validation, BMI/WHtR/WHR columns
│   ├── stats_utils.py                     # Summary stats, Welch t, Cohen's d, bootstrap CI
│   └── model.py                           # NumPy OLS (np.linalg.lstsq) & input validation
├── data/
│   ├── nhanes_adult_female_bmx_2020.csv   # Female CSV used by the Streamlit app
│   └── nhanes_adult_male_bmx_2020.csv     # Male CSV used by the Streamlit app
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_stats_utils.py
│   ├── test_model.py
│   └── test_app.py
├── figures/
│   └── key_findings_dashboard.png         # 2×2 notebook summary dashboard (150 DPI)
├── capstone1_nhanes_body_analysis.ipynb   # Complete Parts A & B analysis notebook
├── nhanes_adult_female_bmx_2020.csv       # Female CSV kept in root for the notebook
├── nhanes_adult_male_bmx_2020.csv         # Male CSV kept in root for the notebook
├── requirements.txt                       # Pinned Streamlit app runtime dependencies
├── requirements-dev.txt                   # Pinned test & Jupyter notebook dependencies
├── .gitignore
├── CHANGELOG.md
└── README.md
```

---

## Run Locally

### Streamlit App

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Pinned versions in `requirements.txt` were verified on Python `3.13.2` and are compatible with Python `3.11+`.)*

### Jupyter Notebook

```bash
pip install -r requirements-dev.txt
jupyter notebook capstone1_nhanes_body_analysis.ipynb
```

Select **Kernel → Restart & Run All** to reproduce all outputs and `figures/key_findings_dashboard.png`.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The offline test suite in `tests/` contains **52 tests** covering `src/data.py`, `src/stats_utils.py`, `src/model.py`, and all 4 tabs of `app.py` via Streamlit `AppTest` (no network required).

---

## Limitations

- **Unweighted sample:** NHANES complex survey sampling weights, strata, and primary sampling units are **not applied**. All summary stats, hypothesis tests, and bootstrap CIs describe this unweighted sample rather than officially weighted U.S. national estimates.
- **No causal claims:** The data are observational and cross-sectional with no clinical outcomes or longitudinal follow-up.
- **High `R²` expected:** Because body weight and body circumferences (waist, hip, arm) are naturally strongly correlated (`VIF = 3.43–7.01`), a high `R²` should not be overstated as unusual predictive skill.
- **BMI & screening-threshold limits:** BMI does not distinguish fat mass from muscle or lean mass or show regional fat distribution. WHO BMI bands and `WHtR ≥ 0.5` are population screening thresholds, **not medical diagnoses**.
- **U.S. adult population (18+) only:** Results are unstratified by age or ethnicity and may not generalise to other populations.
- **Not medical advice:** This project is an **educational demo, not medical advice**.

---

## Future Work

- Apply **NHANES complex survey weights** (`P_DEMO`) to obtain nationally representative estimates and design-adjusted standard errors.
- **Stratify by age group and race/ethnicity** to examine demographic variation across distributions, ratios, and models.
- Explore **obesity classification** models (e.g., evaluating anthropometric features alongside direct body-composition data such as DXA scans where available) and nonlinear/power-law (`log–log`) or regularised weight models to address residual curvature and multicollinearity.
