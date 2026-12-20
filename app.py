"""Streamlit web application for NHANES 2017–March 2020 adult body measurements."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.data import (
    ALL_COLUMNS,
    BASE_COLUMNS,
    DERIVED_COLUMNS,
    FEMALE_COLOR,
    MALE_COLOR,
    load_nhanes_data,
)
from src.model import (
    FEATURE_COLUMNS,
    INPUT_RANGES,
    train_weight_models,
    validate_predictor_inputs,
)
from src.stats_utils import (
    bootstrap_mean_diff_ci,
    compare_groups,
    summary_stats,
    who_bmi_category,
)

# Secondary Okabe-Ito accents (high contrast alongside vermillion #D55E00 and blue #0072B2)
MEAN_COLOR = "#009E73"
REF_ONE_COLOR = "#CC79A7"
MEDIAN_COLOR = "#1F2937"
GRID_COLOR = "#E5E7EB"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9CA3AF",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.9,
    "ytick.labelsize": 8.9,
    "legend.fontsize": 8.4,
    "font.family": "DejaVu Sans",
})

st.set_page_config(
    page_title="NHANES 2017–2020 Body Measurements Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Light responsive CSS tuned for desktop and mobile viewports (works in light & dark themes)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1200px;
    }
    .disclaimer-bar {
        padding: 0.65rem 0.95rem;
        border-left: 4px solid #0072B2;
        background-color: rgba(0, 114, 178, 0.08);
        border-radius: 0.3rem;
        font-size: 0.90rem;
        margin-bottom: 0.9rem;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.85rem;
            padding-right: 0.85rem;
            padding-top: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading NHANES 2017–March 2020 datasets…")
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_nhanes_data()


@st.cache_resource(show_spinner="Initialising NumPy OLS models…")
def get_trained_models() -> dict:
    m_df, f_df = load_nhanes_data()
    return train_weight_models(m_df, f_df, seed=42)


@st.cache_data(show_spinner="Computing 10,000 bootstrap resamples…")
def get_weight_bootstrap(seed: int = 42, n_resamples: int = 10_000) -> dict:
    m_df, f_df = get_datasets()
    return bootstrap_mean_diff_ci(
        m_df["Weight (kg)"].to_numpy(),
        f_df["Weight (kg)"].to_numpy(),
        n_resamples=n_resamples,
        ci=95.0,
        seed=seed,
    )


def get_percentile_bounds(df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    return {
        col: tuple(float(v) for v in np.percentile(df[col].to_numpy(), [1.0, 99.0]))
        for col in cols
    }


def make_explorer_figure(values: np.ndarray, sex: str, column: str, stats_dict: dict[str, float]) -> plt.Figure:
    color = FEMALE_COLOR if sex == "Female" else MALE_COLOR
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.45, 1.0]}, constrained_layout=True)

    # Histogram
    ax_h = axes[0]
    ax_h.hist(values, bins=32, color=color, alpha=0.80, edgecolor="white", linewidth=0.5)
    ax_h.axvline(stats_dict["mean"], color=MEAN_COLOR, linestyle="--", linewidth=1.8, label=f"Mean = {stats_dict['mean']:.2f}")
    ax_h.axvline(stats_dict["median"], color=MEDIAN_COLOR, linestyle="-", linewidth=1.8, label=f"Median = {stats_dict['median']:.2f}")
    if column == "Waist-to-Height Ratio":
        ax_h.axvline(0.5, color=REF_ONE_COLOR, linestyle=":", linewidth=1.6, label="0.5 cut-off")
    elif column == "Waist-to-Hip Ratio":
        ax_h.axvline(1.0, color=REF_ONE_COLOR, linestyle=":", linewidth=1.6, label="1.0 (waist = hip)")
    ax_h.set_title(f"{sex}: {column} Distribution")
    ax_h.set_xlabel(column)
    ax_h.set_ylabel("Count (Participants)")
    ax_h.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax_h.set_axisbelow(True)
    ax_h.legend(loc="best", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Boxplot
    ax_b = axes[1]
    bp = ax_b.boxplot(
        [values],
        tick_labels=[f"{sex}\n(n = {int(stats_dict['n']):,})"],
        widths=0.45,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor=MEAN_COLOR, markeredgecolor="#064E3B", markersize=6.0, zorder=4),
        medianprops=dict(color=MEDIAN_COLOR, linewidth=2.0, zorder=3),
        flierprops=dict(marker="o", markersize=3.2, alpha=0.40, markeredgecolor="none", markerfacecolor=color),
    )
    bp["boxes"][0].set_facecolor(color)
    bp["boxes"][0].set_alpha(0.76)
    bp["boxes"][0].set_edgecolor("#374151")
    if column == "Waist-to-Height Ratio":
        ax_b.axhline(0.5, color=REF_ONE_COLOR, linestyle=":", linewidth=1.5)
    elif column == "Waist-to-Hip Ratio":
        ax_b.axhline(1.0, color=REF_ONE_COLOR, linestyle=":", linewidth=1.5)
    ax_b.set_title(f"{sex}: {column} Boxplot")
    ax_b.set_ylabel(column)
    ax_b.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax_b.set_axisbelow(True)
    return fig


def make_compare_figure(female_vals: np.ndarray, male_vals: np.ndarray, column: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.45, 1.0]}, constrained_layout=True)

    # Overlapping density histograms with shared bin edges
    lo = float(min(female_vals.min(), male_vals.min()))
    hi = float(max(female_vals.max(), male_vals.max()))
    bins = np.linspace(lo, hi, 35)

    ax_h = axes[0]
    ax_h.hist(female_vals, bins=bins, density=True, color=FEMALE_COLOR, alpha=0.48, edgecolor="white", linewidth=0.4,
              label=f"Female (mean {female_vals.mean():.2f})")
    ax_h.hist(male_vals, bins=bins, density=True, color=MALE_COLOR, alpha=0.48, edgecolor="white", linewidth=0.4,
              label=f"Male (mean {male_vals.mean():.2f})")
    ax_h.axvline(female_vals.mean(), color=FEMALE_COLOR, linestyle="--", linewidth=1.7)
    ax_h.axvline(male_vals.mean(), color=MALE_COLOR, linestyle="--", linewidth=1.7)
    if column == "Waist-to-Height Ratio":
        ax_h.axvline(0.5, color=MEAN_COLOR, linestyle=":", linewidth=1.6, label="0.5 cut-off")
    elif column == "Waist-to-Hip Ratio":
        ax_h.axvline(1.0, color=REF_ONE_COLOR, linestyle=":", linewidth=1.6, label="1.0 (waist = hip)")
    ax_h.set_title(f"Density Overlay: {column}")
    ax_h.set_xlabel(column)
    ax_h.set_ylabel("Density")
    ax_h.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax_h.set_axisbelow(True)
    ax_h.legend(loc="best", frameon=True, facecolor="white", edgecolor="#D1D5DB")

    # Side-by-side boxplot
    ax_b = axes[1]
    bp = ax_b.boxplot(
        [female_vals, male_vals],
        tick_labels=[f"Female\n(n={len(female_vals):,})", f"Male\n(n={len(male_vals):,})"],
        widths=0.48,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor=MEAN_COLOR, markeredgecolor="#064E3B", markersize=5.8, zorder=4),
        medianprops=dict(color=MEDIAN_COLOR, linewidth=2.0, zorder=3),
        flierprops=dict(marker="o", markersize=2.9, alpha=0.38, markeredgecolor="none"),
    )
    for patch, flier, c in zip(bp["boxes"], bp["fliers"], [FEMALE_COLOR, MALE_COLOR]):
        patch.set_facecolor(c)
        patch.set_alpha(0.76)
        patch.set_edgecolor("#374151")
        flier.set_markerfacecolor(c)
    if column == "Waist-to-Height Ratio":
        ax_b.axhline(0.5, color=MEAN_COLOR, linestyle=":", linewidth=1.5)
    elif column == "Waist-to-Hip Ratio":
        ax_b.axhline(1.0, color=REF_ONE_COLOR, linestyle=":", linewidth=1.5)
    ax_b.set_title(f"Side-by-Side Boxplot")
    ax_b.set_ylabel(column)
    ax_b.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax_b.set_axisbelow(True)
    legend_handles = [
        Patch(facecolor=FEMALE_COLOR, edgecolor="#374151", alpha=0.76, label="Female"),
        Patch(facecolor=MALE_COLOR, edgecolor="#374151", alpha=0.76, label="Male"),
        Line2D([0], [0], color=MEDIAN_COLOR, lw=2.0, label="Median"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=MEAN_COLOR, markeredgecolor="#064E3B", markersize=5.5, label="Mean"),
    ]
    ax_b.legend(handles=legend_handles, loc="best", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#D1D5DB")
    return fig


def make_bootstrap_figure(boot: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    ax.hist(boot["samples"], bins=40, color=MALE_COLOR, alpha=0.72, edgecolor="white", linewidth=0.45,
            label=f"{int(boot['n_resamples']):,} bootstrap resamples")
    ax.axvline(boot["observed_diff"], color=MEDIAN_COLOR, linewidth=2.0,
               label=f"Observed = {boot['observed_diff']:+.2f} kg")
    ax.axvline(boot["ci_low"], color=FEMALE_COLOR, linestyle="--", linewidth=1.8,
               label=f"95% CI: [{boot['ci_low']:.2f}, {boot['ci_high']:.2f}] kg")
    ax.axvline(boot["ci_high"], color=FEMALE_COLOR, linestyle="--", linewidth=1.8)
    ax.set_title("Percentile Bootstrap Distribution: Male − Female Mean Weight (kg)")
    ax.set_xlabel("Difference in Mean Weight (kg)")
    ax.set_ylabel("Bootstrap Frequency")
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor="#D1D5DB")
    return fig


# -----------------------------------------------------------------------------
# Load cached data and trained models
# -----------------------------------------------------------------------------
male_df, female_df = get_datasets()
models = get_trained_models()
weight_boot = get_weight_bootstrap()

# App Header
st.title("NHANES 2017–March 2020 Body Measurements Explorer")
st.caption(
    f"Interactive descriptive analysis & NumPy OLS weight predictor — "
    f"Female n = {len(female_df):,} | Male n = {len(male_df):,} | "
    f"Adults aged 18+"
)
st.markdown(
    '<div class="disclaimer-bar">'
    '<strong>Educational demo, not medical advice.</strong> '
    'Unweighted NHANES 2017–March 2020 pre-pandemic adult sample — '
    'all statistics are descriptive and computed directly from the source CSV files.'
    '</div>',
    unsafe_allow_html=True,
)

tab_explorer, tab_compare, tab_predictor, tab_about = st.tabs([
    "1. Explorer",
    "2. Compare",
    "3. Predictor",
    "4. About & Limitations",
])

# =============================================================================
# TAB 1: EXPLORER
# =============================================================================
with tab_explorer:
    st.subheader("Single-Sex Measurement Explorer")
    c_sex, c_var = st.columns([1, 2])
    with c_sex:
        exp_sex = st.radio(
            "Select sex",
            options=["Female", "Male"],
            horizontal=True,
            key="exp_sex",
        )
    with c_var:
        exp_var = st.selectbox(
            "Select measurement (7 original + 3 derived indices)",
            options=ALL_COLUMNS,
            index=0,
            key="exp_var",
        )

    exp_df = female_df if exp_sex == "Female" else male_df
    exp_vals = exp_df[exp_var].to_numpy()
    exp_stats = summary_stats(exp_vals)

    fig_exp = make_explorer_figure(exp_vals, exp_sex, exp_var, exp_stats)
    st.pyplot(fig_exp, width="stretch")
    plt.close(fig_exp)

    st.markdown(f"**Summary Statistics — {exp_sex}: {exp_var}**")
    stats_table = pd.DataFrame([
        ("Count (n)", f"{int(exp_stats['n']):,}"),
        ("Mean", f"{exp_stats['mean']:.4f}"),
        ("Median", f"{exp_stats['median']:.4f}"),
        ("Q1 (25th percentile)", f"{exp_stats['q1']:.4f}"),
        ("Q3 (75th percentile)", f"{exp_stats['q3']:.4f}"),
        ("Sample SD (ddof=1)", f"{exp_stats['std']:.4f}"),
        ("IQR (Q3 − Q1)", f"{exp_stats['iqr']:.4f}"),
        ("Minimum", f"{exp_stats['min']:.4f}"),
        ("Maximum", f"{exp_stats['max']:.4f}"),
        ("Skewness (SciPy default)", f"{exp_stats['skewness']:.4f}"),
        ("Excess Kurtosis (SciPy default)", f"{exp_stats['excess_kurtosis']:.4f}"),
    ], columns=["Statistic", "Value"])
    st.dataframe(stats_table, hide_index=True, width="stretch")

    if exp_var in DERIVED_COLUMNS:
        st.caption(
            "Derived formula: BMI = weight / (height/100)²  |  "
            "WHtR = waist / height  |  WHR = waist / hip. "
            "Screening cut-offs are not clinical diagnoses."
        )

# =============================================================================
# TAB 2: COMPARE
# =============================================================================
with tab_compare:
    st.subheader("Male vs Female Comparison")
    cmp_var = st.selectbox(
        "Select measurement to compare (Male − Female)",
        options=ALL_COLUMNS,
        index=0,
        key="cmp_var",
    )

    m_vals = male_df[cmp_var].to_numpy()
    f_vals = female_df[cmp_var].to_numpy()
    cmp_res = compare_groups(m_vals, f_vals)
    f_s = summary_stats(f_vals)
    m_s = summary_stats(m_vals)

    # Effect size and CI FIRST, p-value AFTER
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cohen's d (pooled SD)", f"{cmp_res['cohens_d']:+.4f}", cmp_res["effect_label"])
    m2.metric("Mean Difference (M − F)", f"{cmp_res['mean_diff']:+.4f}")
    if cmp_var == "Weight (kg)":
        m3.metric(
            "95% Bootstrap CI (Weight)",
            f"[{weight_boot['ci_low']:.2f}, {weight_boot['ci_high']:.2f}] kg",
            f"SE ±{weight_boot['bootstrap_se']:.2f} kg",
        )
    else:
        m3.metric(
            "Weight 95% Boot CI (ref.)",
            f"[{weight_boot['ci_low']:.2f}, {weight_boot['ci_high']:.2f}] kg",
            "10,000 resamples",
        )
    m4.metric(
        "Welch t-test p-value",
        str(cmp_res["p_formatted"]),
        f"t = {cmp_res['t_stat']:.2f}",
    )

    st.caption(
        "**Statistical vs practical significance:** With over 4,000 participants per sex, even very small "
        "differences produce tiny *p*-values. Inspect **Cohen's *d*, raw differences, and confidence intervals first**; "
        "the Weight 95% bootstrap CI describes sampling variability within this unweighted sample, not the U.S. adult population."
    )

    fig_cmp = make_compare_figure(f_vals, m_vals, cmp_var)
    st.pyplot(fig_cmp, width="stretch")
    plt.close(fig_cmp)

    cmp_table = pd.DataFrame({
        "Statistic": ["Count (n)", "Mean", "Median", "Sample SD (ddof=1)", "IQR", "Skewness", "Excess Kurtosis"],
        "Female": [
            f"{int(f_s['n']):,}", f"{f_s['mean']:.4f}", f"{f_s['median']:.4f}",
            f"{f_s['std']:.4f}", f"{f_s['iqr']:.4f}", f"{f_s['skewness']:.4f}", f"{f_s['excess_kurtosis']:.4f}",
        ],
        "Male": [
            f"{int(m_s['n']):,}", f"{m_s['mean']:.4f}", f"{m_s['median']:.4f}",
            f"{m_s['std']:.4f}", f"{m_s['iqr']:.4f}", f"{m_s['skewness']:.4f}", f"{m_s['excess_kurtosis']:.4f}",
        ],
        "Male − Female": [
            f"{int(m_s['n'] - f_s['n']):+,}", f"{m_s['mean'] - f_s['mean']:+.4f}",
            f"{m_s['median'] - f_s['median']:+.4f}", f"{m_s['std'] - f_s['std']:+.4f}",
            f"{m_s['iqr'] - f_s['iqr']:+.4f}", f"{m_s['skewness'] - f_s['skewness']:+.4f}",
            f"{m_s['excess_kurtosis'] - f_s['excess_kurtosis']:+.4f}",
        ],
    })
    st.dataframe(cmp_table, hide_index=True, width="stretch")

    with st.expander("View Weight Difference Bootstrap Distribution (10,000 resamples, seed = 42)", expanded=(cmp_var == "Weight (kg)")):
        fig_boot = make_bootstrap_figure(weight_boot)
        st.pyplot(fig_boot, width="stretch")
        plt.close(fig_boot)
        st.write(
            f"Observed mean difference (Male − Female): **`{weight_boot['observed_diff']:+.4f} kg`** | "
            f"Bootstrap mean: **`{weight_boot['bootstrap_mean']:+.4f} kg`** | "
            f"Bootstrap SE: **`{weight_boot['bootstrap_se']:.4f} kg`** | "
            f"95% percentile CI: **`[{weight_boot['ci_low']:.4f}, {weight_boot['ci_high']:.4f}] kg`**."
        )

# =============================================================================
# TAB 3: PREDICTOR
# =============================================================================
with tab_predictor:
    st.subheader("Adult Weight Predictor (NumPy OLS)")
    st.write(
        "Enter four body measurements to estimate body weight using a sex-specific "
        "ordinary least squares model (`np.linalg.lstsq`). Optional actual weight is used "
        "**solely** to compute your BMI screening band."
    )

    pred_sex = st.radio(
        "Select model sex",
        options=["Female", "Male"],
        horizontal=True,
        key="pred_sex",
    )
    active_df = female_df if pred_sex == "Female" else male_df
    active_model = models[pred_sex]
    pct_bounds = get_percentile_bounds(active_df, FEATURE_COLUMNS)

    # Defaults set dynamically to the selected sex's sample medians (rounded to 0.5)
    def _default(col: str) -> float:
        return float(np.round(active_df[col].median() * 2.0) / 2.0)

    c1, c2 = st.columns(2)
    with c1:
        ht_lo, ht_hi = INPUT_RANGES["Standing Height (cm)"]
        height_cm = st.number_input(
            f"Standing Height (cm)  [{ht_lo:g}–{ht_hi:g}]",
            value=_default("Standing Height (cm)"),
            step=0.5,
            format="%.1f",
            key=f"pred_ht_{pred_sex}",
        )
        hp_lo, hp_hi = INPUT_RANGES["Hip Circumference (cm)"]
        hip_cm = st.number_input(
            f"Hip Circumference (cm)  [{hp_lo:g}–{hp_hi:g}]",
            value=_default("Hip Circumference (cm)"),
            step=0.5,
            format="%.1f",
            key=f"pred_hp_{pred_sex}",
        )
    with c2:
        ws_lo, ws_hi = INPUT_RANGES["Waist Circumference (cm)"]
        waist_cm = st.number_input(
            f"Waist Circumference (cm)  [{ws_lo:g}–{ws_hi:g}]",
            value=_default("Waist Circumference (cm)"),
            step=0.5,
            format="%.1f",
            key=f"pred_ws_{pred_sex}",
        )
        ar_lo, ar_hi = INPUT_RANGES["Arm Circumference (cm)"]
        arm_cm = st.number_input(
            f"Arm Circumference (cm)  [{ar_lo:g}–{ar_hi:g}]",
            value=_default("Arm Circumference (cm)"),
            step=0.5,
            format="%.1f",
            key=f"pred_ar_{pred_sex}",
        )

    actual_weight_kg = st.number_input(
        "Actual Weight (kg) — optional (leave blank if you prefer; BMI uses ONLY actual weight)",
        value=None,
        step=0.5,
        format="%.1f",
        placeholder="Optional: e.g. 72.5",
        key=f"pred_actual_wt_{pred_sex}",
    )

    try:
        cleaned = validate_predictor_inputs(height_cm, waist_cm, hip_cm, arm_cm)
        pred_weight = active_model.predict(
            cleaned["Standing Height (cm)"],
            cleaned["Waist Circumference (cm)"],
            cleaned["Hip Circumference (cm)"],
            cleaned["Arm Circumference (cm)"],
        )

        # Extrapolation warning if any feature is outside 1st–99th percentile of that sex's data
        extrap_msgs = []
        for feat in FEATURE_COLUMNS:
            p1, p99 = pct_bounds[feat]
            val = cleaned[feat]
            if val < p1 or val > p99:
                extrap_msgs.append(f"{feat} ({val:.1f} vs 1st–99th pct {p1:.1f}–{p99:.1f})")
        if extrap_msgs:
            st.warning(
                "One or more inputs fall outside the 1st–99th percentile range of the "
                f"{pred_sex.lower()} NHANES sample — the linear model is extrapolating into a sparse tail: "
                + "; ".join(extrap_msgs)
                + "."
            )

        # WHtR computed from user's height & waist
        user_whtr = cleaned["Waist Circumference (cm)"] / cleaned["Standing Height (cm)"]
        whtr_flag = "Elevated (≥ 0.5 screening flag)" if user_whtr >= 0.5 else "Below 0.5 screening cut-off"

        r1, r2, r3 = st.columns([1.25, 1.0, 1.15])
        with r1:
            st.metric(
                f"Predicted Weight ({pred_sex} model)",
                f"≈ {pred_weight:.1f} kg",
                f"typical error ±{active_model.test_rmse:.2f} kg",
                delta_color="off",
            )
            st.caption(f"Estimate: **≈ {pred_weight:.1f} kg (typical error ±{active_model.test_rmse:.2f} kg)**")
        r2.metric(
            "Waist-to-Height Ratio (WHtR)",
            f"{user_whtr:.3f}",
            whtr_flag,
            delta_color="inverse" if user_whtr >= 0.5 else "normal",
        )

        with r3:
            if actual_weight_kg is None:
                st.metric("BMI (from actual weight only)", "Not entered", "Enter actual weight above")
            elif not np.isfinite(actual_weight_kg) or actual_weight_kg <= 0:
                st.error("Actual weight must be a positive number (25–300 kg) to compute BMI.")
            elif not (25.0 <= actual_weight_kg <= 300.0):
                st.error(
                    f"Actual weight ({actual_weight_kg:g} kg) is outside the supported check range "
                    "(25–300 kg). Please verify your entry."
                )
            else:
                actual_bmi = actual_weight_kg / (cleaned["Standing Height (cm)"] / 100.0) ** 2
                bmi_label, bmi_note = who_bmi_category(actual_bmi)
                st.metric("BMI (from actual weight)", f"{actual_bmi:.1f} kg/m²", bmi_label)
                st.caption(bmi_note)

    except ValueError as exc:
        st.error(f"Invalid input: {exc}")

    st.divider()
    st.markdown(
        f"**{pred_sex} Model Evaluation (80/20 independent split, `seed = 42`, NumPy `np.linalg.lstsq`):**  \n"
        f"Test **R² = `{active_model.test_r2:.4f}`** &nbsp;|&nbsp; "
        f"Test **RMSE = `{active_model.test_rmse:.3f} kg`** &nbsp;|&nbsp; "
        f"Train **R² = `{active_model.train_r2:.4f}`** &nbsp;|&nbsp; "
        f"`n_train = {active_model.n_train:,}`, `n_test = {active_model.n_test:,}`"
    )
    st.info(
        "High R² expected hai kyunki weight aur circumferences naturally correlated hain; "
        "ye educational demo hai, medical advice nahi."
    )

# =============================================================================
# TAB 4: ABOUT & LIMITATIONS
# =============================================================================
with tab_about:
    st.subheader("About This Project & Key Limitations")

    f_vif_lo, f_vif_hi = float(models["Female"].vif[1:].min()), float(models["Female"].vif[1:].max())
    m_vif_lo, m_vif_hi = float(models["Male"].vif[1:].min()), float(models["Male"].vif[1:].max())

    st.markdown(
        f"""
        **Educational demo, not medical advice.**

        #### Data Source
        - **Survey:** U.S. Centers for Disease Control and Prevention (CDC), **National Health and Nutrition Examination Survey (NHANES)**, **2017–March 2020 pre-pandemic cycle** (`P_BMX` Body Measures and `P_DEMO` Demographic Variables, published May 2021), redistributed via the [`gagolews/teaching-data`](https://github.com/gagolews/teaching-data) repository (public domain).
        - **Cleaned sample sizes:** **{len(female_df):,} adult females** and **{len(male_df):,} adult males** (total **{len(female_df) + len(male_df):,}** adults aged 18+ years). Each source CSV contains 18 `#` comment lines followed by one quoted column-header row (`"BMXWT","BMXHT",...`); after skipping comments and loading the header cleanly, there are **zero missing, infinite, or non-positive values**.
        - **Columns:** {len(BASE_COLUMNS)} original measurements (`Weight (kg)`, `Standing Height (cm)`, `Upper Arm Length (cm)`, `Upper Leg Length (cm)`, `Arm Circumference (cm)`, `Hip Circumference (cm)`, `Waist Circumference (cm)`) plus {len(DERIVED_COLUMNS)} derived indices (`BMI (kg/m²)`, `Waist-to-Height Ratio`, `Waist-to-Hip Ratio`).

        #### Methodological Choices
        - Sample standard deviation, variance, and standardisation use **`ddof=1`**; skewness and excess kurtosis use **`scipy.stats` defaults**.
        - Weight prediction models are trained separately for each sex using pure **NumPy OLS (`np.linalg.lstsq`)** with independent `seed=42` 80/20 splits and **training-set-only standardisation** (no `scikit-learn`).
        - All charts use the colour-blind-friendly **Okabe–Ito palette** (vermillion `{FEMALE_COLOR}` for females, blue `{MALE_COLOR}` for males).

        #### Important Limitations
        - **Unweighted sample:** NHANES complex survey sampling weights, strata, and primary sampling units are **not applied**. Estimates and bootstrap CIs describe this unweighted sample, not officially weighted U.S. national rates.
        - **No causal claims:** The data are **observational and cross-sectional** with no clinical outcomes or longitudinal follow-up.
        - **U.S. adult population only (18+):** Findings are unstratified by age, ethnicity, or physical activity and may not generalise to other populations.
        - **BMI and screening-threshold limitations:** **BMI does not distinguish fat mass from muscle or lean mass**, nor does it capture regional fat distribution. WHO BMI categories and the `WHtR ≥ 0.5` flag are **screening thresholds, not medical diagnoses**.
        - **Multicollinearity in OLS:** Circumference predictors co-vary strongly (circumference VIFs: **{f_vif_lo:.2f}–{f_vif_hi:.2f}** female, **{m_vif_lo:.2f}–{m_vif_hi:.2f}** male), so individual slopes reflect conditional associations rather than independent causal effects.
        - **Linear curvature:** Body mass scales nonlinearly with linear dimensions, so prediction errors are slightly larger at the extreme tails.
        """
    )
