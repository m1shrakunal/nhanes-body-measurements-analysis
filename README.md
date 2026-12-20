<div id="top" align="center">

  <img src="./assets/banner.svg" alt="NHANES Adult Body Measurements Analysis Banner" width="100%" />

  <br/><br/>

  <a href="https://nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app/">
    <img src="https://img.shields.io/badge/LIVE_DEMO-Streamlit_App-0284c7?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo on Streamlit" />
  </a>
  <a href="#-honest-verdict-strong-results-weak-results--why-it-succeeds">
    <img src="https://img.shields.io/badge/HONEST_AUDIT-Strengths_%26_Limits-f59e0b?style=for-the-badge&logo=target&logoColor=0f172a" alt="Honest Audit" />
  </a>
  <a href="#-results--visual-analytics">
    <img src="https://img.shields.io/badge/RESULTS-Charts_%26_Tables-059669?style=for-the-badge&logo=plotly&logoColor=white" alt="Results and Charts" />
  </a>
  <a href="https://github.com/m1shrakunal/nhanes-body-measurements-analysis/stargazers">
    <img src="https://img.shields.io/github/stars/m1shrakunal/nhanes-body-measurements-analysis?style=for-the-badge&color=d55e00&logo=github" alt="GitHub Stars" />
  </a>

  <br/><br/>

  ![Python](https://img.shields.io/badge/Python-3.11%2B_(3.13.2)-3776AB?style=flat-square&logo=python&logoColor=white)
  ![NumPy](https://img.shields.io/badge/NumPy-2.4.6_(lstsq_%26_svd)-013243?style=flat-square&logo=numpy&logoColor=white)
  ![SciPy](https://img.shields.io/badge/SciPy-1.17.1-8CAAE6?style=flat-square&logo=scipy&logoColor=0f172a)
  ![Pandas](https://img.shields.io/badge/Pandas-3.0.3-150458?style=flat-square&logo=pandas&logoColor=white)
  ![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.9-11557c?style=flat-square)
  ![Streamlit](https://img.shields.io/badge/Streamlit-1.60.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
  ![Tests](https://img.shields.io/badge/pytest-52_Offline_Tests-10b981?style=flat-square&logo=pytest&logoColor=white)
  ![No sklearn](https://img.shields.io/badge/scikit--learn-Zero_(First_Principles)-d55e00?style=flat-square)

  <br/>

  <p>
    An interactive <b>Streamlit</b> web application and reproducible <b>Jupyter</b> report comparing adult male and female body measurements from the U.S. CDC <b>NHANES 2017–March 2020 (pre-pandemic cycle)</b> dataset (<code>n = 4,081</code> males, <code>n = 4,221</code> females, aged 18+).<br/>
    Built from first principles with <b>NumPy</b>, <b>SciPy</b>, <b>Matplotlib</b>, <b>pandas</b>, and <b>Streamlit</b> (no <code>scikit-learn</code>) — pairing statistical inference with leak-free <code>np.linalg.lstsq</code> regression and <code>np.linalg.svd</code> PCA.
  </p>

  <p>
    <a href="#-at-a-glance">Snapshot</a> &nbsp;·&nbsp;
    <a href="#-honest-verdict-strong-results-weak-results--why-it-succeeds">Honest Verdict</a> &nbsp;·&nbsp;
    <a href="#-results--visual-analytics">Results</a> &nbsp;·&nbsp;
    <a href="#-ols-weight-models--log-transform-check">OLS &amp; Log Check</a> &nbsp;·&nbsp;
    <a href="#-pca-from-scratch-nplinalgsvd">SVD PCA</a> &nbsp;·&nbsp;
    <a href="#-architecture--run-locally">Run Locally</a> &nbsp;·&nbsp;
    <a href="#-limitations--future-work">Limitations</a>
  </p>

</div>

> [!NOTE]
> **Live Demo:** **[nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app](https://nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app/)**  
> **Educational Demo Notice:** *Educational demo, not medical advice.*

---

## 📊 At a Glance

| 👥 Clean Records | 📏 Height Gap | ⚖️ Weight OLS `R²` | 📉 Test `RMSE` | 🧬 2-PC Variance | ✅ Test Suite |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`8,302`** | **`+13.69 cm`** | **`0.966`** | **`~3.9 kg`** | **`86.2% / 85.6%`** | **`52 Tests`** |
| <sub>`4,081` M · `4,221` F · `0` NaN</sub> | <sub>`d = +1.859` (Very large)</sub> | <sub>F: `0.9656` · M: `0.9661`</sub> | <sub>F: `3.967` · M: `3.891 kg`</sub> | <sub>`np.linalg.svd` (7 feats)</sub> | <sub>Offline `pytest` + `AppTest`</sub> |

---

## ⚖️ Honest Verdict: Strong Results, Weak Results & Why It Succeeds

Real data analysis means celebrating **what worked well** *and* reporting **what failed, disappointed, or is limited** — without cherry-picking metrics.

### ✅ Strong Results (What Worked Exceptionally Well)

| Area | Verified Result | Why It Matters |
| :--- | :--- | :--- |
| **Leak-Free OLS Generalization** | Female Test `R² = 0.9656` (`RMSE 3.967 kg`) · Male Test `R² = 0.9661` (`RMSE 3.891 kg`) | Matches train scores closely (`Tr 0.9603 / 0.9664`) — **zero overfitting** using pure `np.linalg.lstsq`. |
| **Clear Sex-Proportion Signals** | Height `d = +1.8592` (*Very large*), WHR `d = +0.9478` (*Large*), Weight `d = +0.5102` (*Medium*, 95% CI `[10.02, 11.87] kg`) | Effect sizes and bootstrap CIs tell a sharper story than bare *p*-values; females also show slightly higher WHtR (`d = −0.2927`). |
| **Clean 2-Axis Body Structure (PCA)** | `PC1 + PC2` explain **`86.15%` (F)** and **`85.58%` (M)** of 7 standardized measurements | `PC1` = overall body size (`r(PC1, Weight) = 0.974` F / `0.967` M); `PC2` = frame/height vs. girth. |
| **First-Principles Engineering & QA** | **Zero `scikit-learn`**, zero missing/inf/non-positive values across `8,302` rows, **`52` offline tests** | Modular `src/` code shared between notebook and live 4-tab Streamlit app with input-range & extrapolation warnings. |

### ⚠️ Weak / Caveated Results (Reported Transparently)

| Result / Caveat | Honest Number | Why It Limits Claims |
| :--- | :--- | :--- |
| **Unweighted Survey Sample** | Sampling weights **not applied** | Means, tests, BMI shares, and CIs describe *this sample (`n = 8,302`)* — **not** officially weighted U.S. national estimates. |
| **High `R²` Is Naturally Expected** | `VIF = 3.43–7.01` (`Hip`: `6.77` F / `7.01` M) | Waist, hip, and arm circumferences correlate heavily (`r = 0.78–0.90`). High `R²` shouldn't be oversold, and β weights aren't causal. |
| **`log(weight)` Experiment Worsened kg-Scale Metrics** | RMSE: **`3.967 → 4.404 kg` (F)** · **`3.891 → 4.235 kg` (M)** | Cut log-scale heteroscedasticity (`2.03× → 1.20×` F, `2.32× → 1.13×` M), **but** curvature flipped to an inverted U (back-tf quad `R² = 0.3038` F / `0.2477` M) and back-tf SD ratio rose (`2.81×` / `2.58×`). |
| **Tiny Effect Hidden Behind Huge *p*-Value** | Waist: **`p = 9.47e-19`** vs **`d = +0.1944`** | Only `+3.30 cm` difference — statistically "significant" at `n = 8,302`, yet practically **Negligible/Tiny**. |
| **Residual Heteroscedasticity in Linear OLS** | SD ratio **`2.03×` (F)** · **`2.32×` (M)** | Prediction error is over 2× wider for the heaviest 20% than the lightest 20% (linear quad `R² = 0.1453` F / `0.1371` M). |
| **Non-Diagnostic / Cross-Sectional Limits** | `1.5×IQR` upper tail: `1.18%–2.57%` | No causal/clinical outcomes, unstratified by age/ethnicity, U.S. 18+ only; BMI & `WHtR ≥ 0.5` are **screening thresholds, not diagnoses**. |

### 🏆 Why This Is Still a Successful Model & Capstone Project

1. **Right metrics over hype:** Explicitly warns that `R² ≈ 0.966` is expected from correlated circumferences and puts **effect sizes & bootstrap CIs *before* *p*-values** in both the report and the app.
2. **Honest negative experiment:** Instead of hiding curvature or blindly applying `log(weight)`, notebook section `B4.3` tests it on the **exact same splits** and transparently reports both the gain (log-scale variance stabilization) *and* the loss (worse kg-scale RMSE & inverted-U curvature).
3. **Zero data leakage & transparent math:** Every step — standardization (`ddof=1`), `np.linalg.lstsq`, `np.linalg.svd`, Welch's *t*, Mann–Whitney *U*, pooled-SD Cohen's *d*, and 10,000-resample bootstrap — is implemented cleanly from scratch and verified by **`52` offline `pytest` tests**.
4. **Responsible user-facing app:** Validates every slider/input against `INPUT_RANGES`, warns on 1st–99th percentile extrapolation, computes BMI **only** when a user enters their own actual weight, and labels every screening chart *educational only*.

---

## 📌 Problem & Dataset

Single summary metrics such as BMI often mask meaningful sex differences in body proportion, distribution shape, and regional circumference. This project quantifies how adult male and female anthropometric distributions differ, evaluates how well body weight tracks height and three circumferences using transparent linear algebra (`np.linalg.lstsq`), and delivers both a reproducible notebook and an interactive web app.

| Metadata | Detail |
| :--- | :--- |
| **Source** | U.S. CDC **National Health and Nutrition Examination Survey (NHANES)**, 2017–March 2020 pre-pandemic cycle (`P_BMX` & `P_DEMO`, published May 2021) |
| **Redistribution** | [`gagolews/teaching-data`](https://github.com/gagolews/teaching-data) *(public domain)* |
| **Male CSV** | `nhanes_adult_male_bmx_2020.csv` — cleaned shape **`(4,081, 7)`** adults (`≥ 18` yrs) · `144.1 KB` |
| **Female CSV** | `nhanes_adult_female_bmx_2020.csv` — cleaned shape **`(4,221, 7)`** adults (`≥ 18` yrs) · `148.3 KB` |
| **Path & Format** | Root CSVs serve `capstone1_nhanes_body_analysis.ipynb`; `data/` copies serve `app.py`. 18 `#`-prefixed comment lines + quoted header row. **`8,302` records, zero missing / infinite / non-positive values.** |
| **Base Columns (7)** | `Weight (kg)`, `Standing Height (cm)`, `Upper Arm Length (cm)`, `Upper Leg Length (cm)`, `Arm Circumference (cm)`, `Hip Circumference (cm)`, `Waist Circumference (cm)` |
| **Derived Indices (3)** | `BMI = weight / (height/100)²`, `WHtR = waist / height`, `WHR = waist / hip` |

---

## 📈 Results & Visual Analytics

### 1. Male − Female Effect Sizes (Welch's *t*, Mann–Whitney *U*, Cohen's *d*, Bootstrap CI)

<div align="center">
  <img src="./assets/effect_sizes.svg" alt="Male minus Female Cohen d Effect Sizes" width="100%" />
</div>

| Variable | Male Mean | Female Mean | `M − F` Diff | Cohen's *d* | Magnitude | Welch *p* | MW *U* *p* |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Standing Height (cm)** | `173.83` | `160.14` | **`+13.69 cm`** | **`+1.8592`** | Very large | `< 1e-300` | `< 1e-300` |
| **Waist-to-Hip Ratio** | `0.9708` | `0.9000` | **`+0.0709`** | **`+0.9478`** | Large | `< 1e-300` | `< 1e-300` |
| **Weight (kg)** | `88.36` | `77.40` | **`+10.96 kg`** | **`+0.5102`** | Medium | `8.270e-116` | `1.580e-137` |
| **Waist-to-Height Ratio** | `0.5860` | `0.6156` | **`−0.0296`** | **`−0.2927`** | Small *(F higher)* | `2.567e-40` | `2.330e-34` |
| **Waist Circumference (cm)** | `101.79` | `98.49` | **`+3.30 cm`** | **`+0.1944`** | Negligible/Tiny | `9.474e-19` | `2.198e-20` |

<sub><i>Weight 10,000-resample percentile bootstrap (`seed = 42`): observed diff `+10.9608 kg`, bootstrap mean `+10.9630 kg`, SE `0.4721 kg`, <b>95% CI `[10.02, 11.87] kg`</b>.</i></sub>

### 2. WHO BMI & `WHtR ≥ 0.5` Screening Distributions *(Unweighted Sample)*

<div align="center">
  <img src="./assets/screening_distributions.svg" alt="WHO BMI and WHtR Screening Distributions" width="100%" />
</div>

### 3. Correlations & Upper-Tail Outlier Audit *(Notebook)*

- **Correlations (Female):** Weight, waist, hip, and BMI correlate strongly (`r = 0.8974–0.9466`), while height vs. BMI is negligible (`r = 0.0331`).
- **Dual-Rule Outlier Diagnostics (`1.5 × IQR` vs `|z| > 3`):** Flagged points lie strictly in the **upper tail** (zero low-tail flags across Weight, Waist, and BMI). Physically plausible maxima are **retained**:

| Sex | Variable | `1.5 × IQR` Count (%) | `\|z\| > 3` Count (%) | Overlap | Max Value |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Female | Weight (kg) | `107` (`2.53%`) | `47` (`1.11%`) | `47` | `180.90` |
| Male | Weight (kg) | `102` (`2.50%`) | `49` (`1.20%`) | `49` | `204.60` |
| Female | Waist Circ. (cm) | `50` (`1.18%`) | `21` (`0.50%`) | `21` | `178.00` |
| Male | Waist Circ. (cm) | `49` (`1.20%`) | `26` (`0.64%`) | `26` | `170.80` |
| Female | BMI (kg/m²) | `90` (`2.13%`) | `38` (`0.90%`) | `38` | `67.04` |
| Male | BMI (kg/m²) | `105` (`2.57%`) | `43` (`1.05%`) | `43` | *(see notebook)* |

---

## 🧮 OLS Weight Models & Log-Transform Check

Separate female and male models predict `Weight (kg)` from `Standing Height`, `Waist`, `Hip`, and `Arm Circumference` using **`np.linalg.lstsq`**, independent `80/20` splits (`seed = 42`), and **training-set-only standardisation (`ddof=1`)**.

<div align="center">
  <img src="./assets/ols_and_log_comparison.svg" alt="NumPy OLS Performance, VIF, and log-weight Check" width="100%" />
</div>

| Cohort | Model / Scale | `n_train / n_test` | Test `R²` | Test `RMSE` | Quad `R²` (resid) | Curve `(a)` | SD Ratio* |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Female** | **Linear (kg)** | `3,376 / 845` | **`0.9656`** | **`3.967 kg`** | `0.1453` | `+0.00253` | `2.03×` |
| Female | `log(wt)` scale | `3,376 / 845` | `0.9636` | *(log scale)* | `0.1848` | `−0.24402` | **`1.20×`** |
| Female | `exp()` back-tf | `3,376 / 845` | — | `4.404 kg` | `0.3038` | `−0.00282` | `2.81×` |
| **Male** | **Linear (kg)** | `3,264 / 817` | **`0.9661`** | **`3.891 kg`** | `0.1371` | `+0.00219` | `2.32×` |
| Male | `log(wt)` scale | `3,264 / 817` | `0.9643` | *(log scale)* | `0.1952` | `−0.25419` | **`1.13×`** |
| Male | `exp()` back-tf | `3,264 / 817` | — | `4.235 kg` | `0.2477` | `−0.00215` | `2.58×` |

<sub><i>*SD Ratio = residual SD in top 20% of predicted values ÷ bottom 20%. Training metrics: Female `R² = 0.9603` (`RMSE = 4.301 kg`), Male `R² = 0.9664` (`RMSE = 3.939 kg`).</i></sub>

<details>
<summary><b>📐 Standardised Coefficients (β, kg per +1 SD), VIF &amp; Collinearity Details</b></summary>

<br/>

| Term | Female β | Female VIF | Male β | Male VIF |
| :--- | ---: | ---: | ---: | ---: |
| Intercept *(train mean kg)* | `77.2225` | — | `88.6171` | — |
| Standing Height (cm) | `3.9376` | `1.06` | `4.1413` | `1.16` |
| Waist Circumference (cm) | `5.0199` | `5.72` | `7.0646` | `5.36` |
| Hip Circumference (cm) | `9.4918` | `6.77` | `7.1677` | `7.01` |
| Arm Circumference (cm) | `6.4402` | `4.47` | `6.5297` | `3.43` |

*Predictor correlations (training set): Waist–Hip `r = 0.8969` (F) / `0.8944` (M); Hip–ArmC `r = 0.8681` (F) / `0.8369` (M); Waist–ArmC `r = 0.8455` (F) / `0.7834` (M).*

</details>

---

## 🧬 PCA From Scratch (`np.linalg.svd`)

SVD-based PCA on all **7 standardized original measurements** reveals a remarkably consistent two-component structure across both sexes.

<div align="center">
  <img src="./assets/pca_variance_and_loadings.svg" alt="SVD PCA Scree Plot and Loadings" width="100%" />
</div>

### Existing Notebook Key Findings Dashboard

<div align="center">
  <img src="figures/key_findings_dashboard.png" alt="Notebook 2x2 Key Findings Dashboard" width="100%" />
</div>

---

## 🏗️ Architecture & Run Locally

<div align="center">
  <img src="./assets/architecture.svg" alt="NHANES Modular Architecture Diagram" width="100%" />
</div>

### Approach Summary

- **Descriptive & visual (`src/data.py`, `src/stats_utils.py`, notebook):** Shared-scale histograms, side-by-side boxplots, location/dispersion/shape (`ddof=1` SD/variance/z-scores; SciPy defaults for skewness & excess kurtosis), Okabe–Ito colour-blind-friendly palette (`#D55E00` female, `#0072B2` male).
- **Statistical inference:** Welch's *t*-test, Mann–Whitney *U* (notebook), pooled-SD Cohen's *d* (`"Very large"` reserved for `|d| > 1.2`), and **10,000-resample percentile bootstrap 95% CI** (`np.random.default_rng(42)`). Compare tab shows effect size and CI *before* the *p*-value.
- **Testing (`tests/`):** **52 offline `pytest` tests** across data integrity, stats/boundary checks, model metrics & input validation, and Streamlit `AppTest` smoke/interaction tests across all 4 tabs.

### Quick Start

```bash
# 1. Streamlit Web App (Python 3.11+; verified on Python 3.13.2)
pip install -r requirements.txt
streamlit run app.py

# 2. Jupyter Notebook (reproduces all outputs & figures/key_findings_dashboard.png)
pip install -r requirements-dev.txt
jupyter notebook capstone1_nhanes_body_analysis.ipynb
# -> Kernel → Restart & Run All

# 3. Offline Test Suite (52 tests, no network required)
pytest
```

> **Streamlit App Screenshot:** `[Add screenshot of app.py here — e.g. docs/app_screenshot.png — after deployment]`

---

## 📂 Project Structure

```text
nhanes-body-measurements-analysis/
├── assets/
│   ├── banner.svg                        # Okabe–Ito biometric hero banner & KPI pills
│   ├── effect_sizes.svg                  # Diverging Cohen's d chart (M − F)
│   ├── screening_distributions.svg       # WHO BMI stacked bars & WHtR ≥ 0.5 splits
│   ├── ols_and_log_comparison.svg        # OLS Train vs Test, VIF & log(weight) check
│   ├── pca_variance_and_loadings.svg     # SVD scree plot + PC1/PC2 loadings
│   └── architecture.svg                  # Core src/ + notebook + app + 52 tests diagram
├── app.py                                # 4-tab Streamlit web application
├── src/
│   ├── __init__.py
│   ├── data.py                           # CSV loading, validation, BMI/WHtR/WHR columns
│   ├── stats_utils.py                    # Summary stats, Welch t, Cohen's d, bootstrap CI
│   └── model.py                          # NumPy OLS (np.linalg.lstsq) & input validation
├── data/                                 # Female & male CSVs used by app.py
├── tests/                                # 52 offline pytest + Streamlit AppTest tests
├── figures/key_findings_dashboard.png    # 2×2 notebook summary dashboard (150 DPI)
├── capstone1_nhanes_body_analysis.ipynb  # Complete Parts A & B analysis notebook
├── nhanes_adult_female_bmx_2020.csv      # Female CSV kept in root for the notebook
├── nhanes_adult_male_bmx_2020.csv        # Male CSV kept in root for the notebook
├── requirements.txt                      # Pinned Streamlit app runtime dependencies
├── requirements-dev.txt                  # Pinned test & Jupyter notebook dependencies
├── CHANGELOG.md
└── README.md
```

<details>
<summary><b>📦 Pinned Dependencies (<code>requirements.txt</code> &amp; <code>requirements-dev.txt</code>)</b></summary>

<br/>

| Package | Version | Runtime | Dev / Notebook |
| :--- | :---: | :---: | :---: |
| `streamlit` | `1.60.0` | ✅ | ✅ |
| `starlette` | `1.3.1` | ✅ | ✅ |
| `numpy` | `2.4.6` | ✅ | ✅ |
| `scipy` | `1.17.1` | ✅ | ✅ |
| `pandas` | `3.0.3` | ✅ | ✅ |
| `matplotlib` | `3.10.9` | ✅ | ✅ |
| `pytest` | `9.2.0` | — | ✅ |
| `seaborn` | `0.13.2` | — | ✅ |
| `notebook` / `ipykernel` | `7.6.0` / `7.0.1` | — | ✅ |

</details>

---

## ⚠️ Limitations & Future Work

### Limitations

- **Unweighted sample:** NHANES complex survey sampling weights, strata, and primary sampling units are **not applied**. All summary stats, hypothesis tests, and bootstrap CIs describe this unweighted sample rather than officially weighted U.S. national estimates.
- **No causal claims:** The data are observational and cross-sectional with no clinical outcomes or longitudinal follow-up.
- **High `R²` expected:** Because body weight and body circumferences (waist, hip, arm) are naturally strongly correlated (`VIF = 3.43–7.01`), a high `R²` should not be overstated as unusual predictive skill.
- **BMI & screening-threshold limits:** BMI does not distinguish fat mass from muscle or lean mass or show regional fat distribution. WHO BMI bands and `WHtR ≥ 0.5` are population screening thresholds, **not medical diagnoses**.
- **U.S. adult population (18+) only:** Results are unstratified by age or ethnicity and may not generalise to other populations.
- **Not medical advice:** This project is an **educational demo, not medical advice**.

### Future Work

| Planned Enhancement | Goal |
| :--- | :--- |
| **Apply NHANES complex survey weights (`P_DEMO`)** | Obtain nationally representative estimates & design-adjusted standard errors |
| **Stratify by age group & race/ethnicity** | Examine demographic variation across distributions, ratios, and models |
| **Obesity classification & nonlinear/regularised models** | Evaluate anthropometric features alongside DXA body-composition data; test power-law (`log–log`) or regularised weight models for curvature & multicollinearity |

---

<div align="center">

**Kunal Mishra**

[![GitHub Profile](https://img.shields.io/badge/GitHub-m1shrakunal-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/m1shrakunal)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-0284c7?style=for-the-badge&logo=streamlit&logoColor=white)](https://nhanes-body-measurements-analysis-dzq2cc7jgclkbrelv7ogsc.streamlit.app/)

<br/>

### ⭐ Found this first-principles statistics project useful? Drop a star!

<sub><a href="#top">↑ Back to Top</a></sub>

</div>
