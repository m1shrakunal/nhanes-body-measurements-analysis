"""Tests for src/stats_utils.py statistical summaries, effect sizes, bootstrap CI, and BMI bands."""

import numpy as np
import pytest

from src.data import load_nhanes_data
from src.stats_utils import (
    bootstrap_mean_diff_ci,
    cohens_d,
    effect_size_label,
    format_p_value,
    summary_stats,
    who_bmi_category,
)


@pytest.fixture(scope="module")
def datasets():
    return load_nhanes_data()


def test_cohens_d_height_and_weight(datasets):
    male_df, female_df = datasets
    d_height = cohens_d(male_df["Standing Height (cm)"], female_df["Standing Height (cm)"])
    d_weight = cohens_d(male_df["Weight (kg)"], female_df["Weight (kg)"])
    assert np.isclose(d_height, 1.8592, rtol=0, atol=1e-4)
    assert np.isclose(d_weight, 0.5102, rtol=0, atol=1e-4)


def test_cohens_d_zero_variance_raises():
    with pytest.raises(ValueError):
        cohens_d([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])


def test_bootstrap_ci_values_and_reproducibility(datasets):
    male_df, female_df = datasets
    b1 = bootstrap_mean_diff_ci(male_df["Weight (kg)"], female_df["Weight (kg)"], n_resamples=10_000, seed=42)
    b2 = bootstrap_mean_diff_ci(male_df["Weight (kg)"], female_df["Weight (kg)"], n_resamples=10_000, seed=42)
    assert np.isclose(b1["ci_low"], 10.0242, rtol=0, atol=1e-4)
    assert np.isclose(b1["ci_high"], 11.8678, rtol=0, atol=1e-4)
    assert b1["ci_low"] == b2["ci_low"]
    assert b1["ci_high"] == b2["ci_high"]
    assert np.array_equal(b1["samples"], b2["samples"])


@pytest.mark.parametrize(
    "d, expected",
    [
        (0.0, "Negligible/Tiny"),
        (0.1999, "Negligible/Tiny"),
        (0.2, "Small"),
        (-0.2, "Small"),
        (0.4999, "Small"),
        (0.5, "Medium"),
        (-0.5, "Medium"),
        (0.7999, "Medium"),
        (0.8, "Large"),
        (-0.8, "Large"),
        (1.2, "Large"),
        (-1.2, "Large"),
        (1.2001, "Very large"),
        (-1.8592, "Very large"),
    ],
)
def test_effect_size_label_boundaries(d, expected):
    assert effect_size_label(d) == expected


@pytest.mark.parametrize(
    "bmi, expected_prefix",
    [
        (14.2, "Underweight"),
        (18.4999, "Underweight"),
        (18.5, "Normal"),
        (24.9999, "Normal"),
        (25.0, "Overweight"),
        (29.9999, "Overweight"),
        (30.0, "Obese"),
        (45.0, "Obese"),
    ],
)
def test_who_bmi_category_boundaries(bmi, expected_prefix):
    label, _ = who_bmi_category(bmi)
    assert label.startswith(expected_prefix)


def test_format_p_value():
    assert format_p_value(0.0) == "< 1e-300"
    assert format_p_value(1e-305) == "< 1e-300"
    assert format_p_value(9.474e-19) == "9.474e-19"


def test_summary_stats_female_weight(datasets):
    _, female_df = datasets
    s = summary_stats(female_df["Weight (kg)"])
    assert int(s["n"]) == 4221
    assert np.isclose(s["mean"], 77.4038, atol=1e-4)
    assert np.isclose(s["std"], 21.5451, atol=1e-4)
