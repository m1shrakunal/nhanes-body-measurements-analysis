"""Leak-free NumPy OLS models (`np.linalg.lstsq`) predicting adult body weight (kg)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Standing Height (cm)",
    "Waist Circumference (cm)",
    "Hip Circumference (cm)",
    "Arm Circumference (cm)",
]
TARGET_COLUMN = "Weight (kg)"

# Realistic adult input bounds for user validation in the Streamlit Predictor tab
INPUT_RANGES: Dict[str, Tuple[float, float]] = {
    "Standing Height (cm)": (120.0, 220.0),
    "Waist Circumference (cm)": (50.0, 200.0),
    "Hip Circumference (cm)": (60.0, 200.0),
    "Arm Circumference (cm)": (15.0, 65.0),
}


def validate_predictor_inputs(
    height_cm: float,
    waist_cm: float,
    hip_cm: float,
    arm_cm: float,
) -> Dict[str, float]:
    """Validate user-supplied predictor values against finite positive realistic bounds."""
    raw = {
        "Standing Height (cm)": height_cm,
        "Waist Circumference (cm)": waist_cm,
        "Hip Circumference (cm)": hip_cm,
        "Arm Circumference (cm)": arm_cm,
    }
    cleaned: Dict[str, float] = {}
    errors = []
    for name, val in raw.items():
        if val is None:
            errors.append(f"{name} is required.")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a valid number.")
            continue
        if not np.isfinite(fval):
            errors.append(f"{name} must be a finite number.")
            continue
        lo, hi = INPUT_RANGES[name]
        if fval <= 0:
            errors.append(f"{name} must be greater than 0 (received {fval:g}).")
        elif not (lo <= fval <= hi):
            errors.append(
                f"{name} must be between {lo:g} and {hi:g} (received {fval:g})."
            )
        else:
            cleaned[name] = fval

    if errors:
        raise ValueError(" ".join(errors))
    return cleaned


@dataclass(frozen=True)
class WeightModel:
    """Trained sex-specific NumPy OLS model with training-set standardisation parameters."""

    sex: str
    features: Tuple[str, ...]
    intercept: float
    coef: np.ndarray          # Standardised slopes (kg per +1 SD of each training feature)
    train_mean: np.ndarray    # Training-set feature means
    train_std: np.ndarray     # Training-set feature sample SDs (ddof=1)
    n_train: int
    n_test: int
    train_r2: float
    test_r2: float
    train_rmse: float
    test_rmse: float
    vif: np.ndarray           # Variance Inflation Factors from training correlation matrix

    def predict(
        self,
        height_cm: float,
        waist_cm: float,
        hip_cm: float,
        arm_cm: float,
    ) -> float:
        """Predict body weight (kg) from validated anthropometric measurements."""
        cleaned = validate_predictor_inputs(height_cm, waist_cm, hip_cm, arm_cm)
        x = np.array([cleaned[col] for col in self.features], dtype=np.float64)
        x_std = (x - self.train_mean) / self.train_std
        pred = float(self.intercept + x_std @ self.coef)
        if not np.isfinite(pred) or pred <= 0:
            raise ValueError(
                f"Predicted weight ({pred:.2f} kg) is outside a physically valid range. "
                "Please double-check the entered measurements."
            )
        return pred


def _r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return r2, rmse


def fit_weight_model(df: pd.DataFrame, sex: str, seed: int = 42, train_frac: float = 0.80) -> WeightModel:
    """Fit one NumPy OLS model (`np.linalg.lstsq`) using an independent seeded 80/20 split."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError("train_frac must be strictly between 0 and 1.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    n = len(y)

    # Fresh generator per sex so splits are completely independent of call order
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split = int(train_frac * n)
    tr_idx, te_idx = perm[:split], perm[split:]

    # Standardise strictly using training-set mean and sample SD (ddof=1); transform test only
    tr_mean = X[tr_idx].mean(axis=0)
    tr_std = X[tr_idx].std(axis=0, ddof=1)
    if (tr_std == 0).any():
        raise ValueError(f"Zero variance detected in a training feature for {sex}.")

    X_tr_z = (X[tr_idx] - tr_mean) / tr_std
    X_te_z = (X[te_idx] - tr_mean) / tr_std

    X_tr_b = np.column_stack([np.ones(len(tr_idx)), X_tr_z])
    X_te_b = np.column_stack([np.ones(len(te_idx)), X_te_z])

    beta, *_ = np.linalg.lstsq(X_tr_b, y[tr_idx], rcond=None)
    y_tr_pred = X_tr_b @ beta
    y_te_pred = X_te_b @ beta

    train_r2, train_rmse = _r2_and_rmse(y[tr_idx], y_tr_pred)
    test_r2, test_rmse = _r2_and_rmse(y[te_idx], y_te_pred)

    corr_tr = np.corrcoef(X[tr_idx], rowvar=False)
    vif = np.diag(np.linalg.inv(corr_tr))

    return WeightModel(
        sex=sex,
        features=tuple(FEATURE_COLUMNS),
        intercept=float(beta[0]),
        coef=beta[1:].copy(),
        train_mean=tr_mean.copy(),
        train_std=tr_std.copy(),
        n_train=int(len(tr_idx)),
        n_test=int(len(te_idx)),
        train_r2=train_r2,
        test_r2=test_r2,
        train_rmse=train_rmse,
        test_rmse=test_rmse,
        vif=vif.copy(),
    )


def train_weight_models(
    male_df: pd.DataFrame,
    female_df: pd.DataFrame,
    seed: int = 42,
) -> Dict[str, WeightModel]:
    """Train and return independent male and female OLS models (suitable for @st.cache_resource)."""
    return {
        "Female": fit_weight_model(female_df, sex="Female", seed=seed),
        "Male": fit_weight_model(male_df, sex="Male", seed=seed),
    }
