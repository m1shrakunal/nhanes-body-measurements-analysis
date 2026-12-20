"""Tests for src/model.py NumPy OLS regression and input validation."""

import numpy as np
import pytest

from src.data import load_nhanes_data
from src.model import (
    INPUT_RANGES,
    fit_weight_model,
    train_weight_models,
    validate_predictor_inputs,
)


@pytest.fixture(scope="module")
def datasets_and_models():
    male_df, female_df = load_nhanes_data()
    models = train_weight_models(male_df, female_df, seed=42)
    return male_df, female_df, models


def test_female_and_male_metrics(datasets_and_models):
    _, _, models = datasets_and_models
    f = models["Female"]
    m = models["Male"]

    assert (f.n_train, f.n_test) == (3376, 845)
    assert np.isclose(f.train_r2, 0.9603, atol=1e-4)
    assert np.isclose(f.test_r2, 0.9656, atol=1e-4)
    assert np.isclose(f.test_rmse, 3.967, atol=1e-3)

    assert (m.n_train, m.n_test) == (3264, 817)
    assert np.isclose(m.train_r2, 0.9664, atol=1e-4)
    assert np.isclose(m.test_r2, 0.9661, atol=1e-4)
    assert np.isclose(m.test_rmse, 3.891, atol=1e-3)


def test_independent_rng_per_sex(datasets_and_models):
    male_df, _, models = datasets_and_models
    male_solo = fit_weight_model(male_df, sex="Male", seed=42)
    assert male_solo.test_r2 == models["Male"].test_r2
    assert np.array_equal(male_solo.coef, models["Male"].coef)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 90.0, 100.0, 32.0),           # zero height
        (170.0, 0.0, 100.0, 32.0),          # zero waist
        (-170.0, 90.0, 100.0, 32.0),        # negative height
        (170.0, 90.0, -50.0, 32.0),         # negative hip
        (float("nan"), 90.0, 100.0, 32.0),  # NaN
        (float("inf"), 90.0, 100.0, 32.0),  # +Inf
        (float("-inf"), 90.0, 100.0, 32.0), # -Inf
        (119.9, 90.0, 100.0, 32.0),         # below height min
        (220.1, 90.0, 100.0, 32.0),         # above height max
        (170.0, 49.9, 100.0, 32.0),         # below waist min
        (170.0, 200.1, 100.0, 32.0),        # above waist max
        (170.0, 90.0, 200.1, 32.0),         # above hip max
        (170.0, 90.0, 100.0, 14.9),         # below arm min
        (170.0, 90.0, 100.0, 65.1),         # above arm max
    ],
)
def test_validate_predictor_inputs_rejects_bad_values(args):
    with pytest.raises(ValueError):
        validate_predictor_inputs(*args)


def test_validate_predictor_inputs_accepts_exact_bounds():
    lo_vals = [INPUT_RANGES[k][0] for k in ("Standing Height (cm)", "Waist Circumference (cm)", "Hip Circumference (cm)", "Arm Circumference (cm)")]
    hi_vals = [INPUT_RANGES[k][1] for k in ("Standing Height (cm)", "Waist Circumference (cm)", "Hip Circumference (cm)", "Arm Circumference (cm)")]
    assert len(validate_predictor_inputs(*lo_vals)) == 4
    assert len(validate_predictor_inputs(*hi_vals)) == 4


def test_predict_rejects_invalid_inputs(datasets_and_models):
    _, _, models = datasets_and_models
    with pytest.raises(ValueError):
        models["Female"].predict(0.0, 90.0, 100.0, 32.0)
