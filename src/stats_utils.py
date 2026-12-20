"""Statistical summary, hypothesis testing, effect-size, and bootstrap utilities."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats


def _to_clean_1d(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert input sequence to a finite 1D float64 NumPy array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Input array must contain only finite numbers (no NaN or Inf).")
    return arr


def format_p_value(p_value: float) -> str:
    """Format extremely small p-values as '< 1e-300' instead of 0.0."""
    return "< 1e-300" if p_value < 1e-300 else f"{p_value:.3e}"


def summary_stats(values: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Compute descriptive statistics using ddof=1 for SD and SciPy defaults for skewness/kurtosis."""
    arr = _to_clean_1d(values)
    q1, median, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "std": float(np.std(arr, ddof=1)),
        "iqr": float(q3 - q1),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "skewness": float(stats.skew(arr)),
        "excess_kurtosis": float(stats.kurtosis(arr)),
    }


def welch_ttest(
    male_values: Sequence[float] | np.ndarray,
    female_values: Sequence[float] | np.ndarray,
) -> Dict[str, float | str]:
    """Run Welch's two-sample t-test (equal_var=False) for Male minus Female."""
    m = _to_clean_1d(male_values)
    f = _to_clean_1d(female_values)
    res = stats.ttest_ind(m, f, equal_var=False)
    p_val = float(res.pvalue)
    return {
        "male_mean": float(np.mean(m)),
        "female_mean": float(np.mean(f)),
        "mean_diff": float(np.mean(m) - np.mean(f)),
        "t_stat": float(res.statistic),
        "p_value": p_val,
        "p_formatted": format_p_value(p_val),
    }


def cohens_d(
    male_values: Sequence[float] | np.ndarray,
    female_values: Sequence[float] | np.ndarray,
) -> float:
    """Compute Cohen's d (Male minus Female) using the pooled sample standard deviation (ddof=1)."""
    m = _to_clean_1d(male_values)
    f = _to_clean_1d(female_values)
    nm, nf = m.size, f.size
    if nm < 2 or nf < 2:
        raise ValueError("Each group must contain at least 2 observations for pooled Cohen's d.")
    sm_sq = float(np.var(m, ddof=1))
    sf_sq = float(np.var(f, ddof=1))
    sp = np.sqrt(((nm - 1) * sm_sq + (nf - 1) * sf_sq) / (nm + nf - 2))
    if sp == 0.0:
        raise ValueError("Pooled standard deviation is zero; Cohen's d is undefined.")
    return float((np.mean(m) - np.mean(f)) / sp)


def effect_size_label(d: float) -> str:
    """Classify |d| magnitude (matching notebook convention; 'Very large' reserved for |d| > 1.2)."""
    ad = abs(float(d))
    if ad < 0.20:
        return "Negligible/Tiny"
    if ad < 0.50:
        return "Small"
    if ad < 0.80:
        return "Medium"
    if ad <= 1.20:
        return "Large"
    return "Very large"


def bootstrap_mean_diff_ci(
    male_values: Sequence[float] | np.ndarray,
    female_values: Sequence[float] | np.ndarray,
    n_resamples: int = 10_000,
    ci: float = 95.0,
    seed: int = 42,
) -> Dict[str, float | np.ndarray]:
    """Compute percentile bootstrap CI for (mean(male) - mean(female)) using a memory-light loop."""
    if n_resamples < 100:
        raise ValueError("n_resamples should be at least 100.")
    if not (0.0 < ci < 100.0):
        raise ValueError("ci must be strictly between 0 and 100.")

    m = _to_clean_1d(male_values)
    f = _to_clean_1d(female_values)
    nm, nf = m.size, f.size
    rng = np.random.default_rng(seed)

    boot_diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        boot_diffs[b] = m[rng.integers(0, nm, size=nm)].mean() - f[rng.integers(0, nf, size=nf)].mean()

    alpha = (100.0 - ci) / 2.0
    ci_low, ci_high = np.percentile(boot_diffs, [alpha, 100.0 - alpha])
    return {
        "observed_diff": float(np.mean(m) - np.mean(f)),
        "bootstrap_mean": float(np.mean(boot_diffs)),
        "bootstrap_se": float(np.std(boot_diffs, ddof=1)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_level": float(ci),
        "n_resamples": float(n_resamples),
        "seed": float(seed),
        "samples": boot_diffs,
    }


def compare_groups(
    male_values: Sequence[float] | np.ndarray,
    female_values: Sequence[float] | np.ndarray,
) -> Dict[str, float | str]:
    """Return combined Welch's t-test and Cohen's d comparison (Male minus Female)."""
    wt = welch_ttest(male_values, female_values)
    d = cohens_d(male_values, female_values)
    return {
        **wt,
        "cohens_d": d,
        "effect_label": effect_size_label(d),
    }


def who_bmi_category(bmi: float) -> Tuple[str, str]:
    """Return (label, short_note) for WHO adult BMI screening band (continuous boundaries)."""
    if bmi < 18.5:
        return "Underweight (< 18.5)", "Screening band below 18.5 kg/m² (not a diagnosis)."
    if bmi < 25.0:
        return "Normal (18.5–24.9)", "Screening band 18.5 to < 25.0 kg/m² (not a diagnosis)."
    if bmi < 30.0:
        return "Overweight (25–29.9)", "Screening band 25.0 to < 30.0 kg/m² (not a diagnosis)."
    return "Obese (≥ 30.0)", "Screening band ≥ 30.0 kg/m² (not a diagnosis)."
