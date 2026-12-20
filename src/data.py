"""Data loading and validation utilities for NHANES 2017–March 2020 body measurements."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# Project paths (resolved relative to repository root)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MALE_CSV = DATA_DIR / "nhanes_adult_male_bmx_2020.csv"
FEMALE_CSV = DATA_DIR / "nhanes_adult_female_bmx_2020.csv"

EXPECTED_MALE_ROWS = 4081
EXPECTED_FEMALE_ROWS = 4221

# Colour-blind-friendly Okabe-Ito palette
FEMALE_COLOR = "#D55E00"  # Vermillion
MALE_COLOR = "#0072B2"    # Blue

BASE_COLUMNS = [
    "Weight (kg)",
    "Standing Height (cm)",
    "Upper Arm Length (cm)",
    "Upper Leg Length (cm)",
    "Arm Circumference (cm)",
    "Hip Circumference (cm)",
    "Waist Circumference (cm)",
]

DERIVED_COLUMNS = [
    "BMI (kg/m²)",
    "Waist-to-Height Ratio",
    "Waist-to-Hip Ratio",
]

ALL_COLUMNS = BASE_COLUMNS + DERIVED_COLUMNS

RAW_TO_CLEAN_NAMES = {
    "BMXWT": "Weight (kg)",
    "BMXHT": "Standing Height (cm)",
    "BMXARML": "Upper Arm Length (cm)",
    "BMXLEG": "Upper Leg Length (cm)",
    "BMXARMC": "Arm Circumference (cm)",
    "BMXHIP": "Hip Circumference (cm)",
    "BMXWAIST": "Waist Circumference (cm)",
}


def _load_single_csv(path: Path, expected_rows: int) -> pd.DataFrame:
    """Load one NHANES BMX CSV file, skipping '#' comments, validate, and add derived columns."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # comment="#" skips the 18 metadata lines; the quoted row on line 19 becomes the header
    df = pd.read_csv(path, comment="#")

    expected_raw_cols = list(RAW_TO_CLEAN_NAMES.keys())
    if list(df.columns) != expected_raw_cols:
        raise ValueError(
            f"Unexpected columns in {path.name}: {list(df.columns)} (expected {expected_raw_cols})"
        )

    df = df.rename(columns=RAW_TO_CLEAN_NAMES)
    df = df.apply(pd.to_numeric, errors="raise").astype(float)

    # Assert expected participant count and complete numerical validity
    assert df.shape == (expected_rows, 7), (
        f"Unexpected cleaned shape for {path.name}: {df.shape} (expected ({expected_rows}, 7))"
    )
    arr = df.to_numpy()
    assert np.isnan(arr).sum() == 0, f"NaN values detected in {path.name}"
    assert np.isfinite(arr).all(), f"Non-finite values detected in {path.name}"
    assert (arr > 0).all(), f"Non-positive values detected in {path.name}"

    # Derived anthropometric indices
    df["BMI (kg/m²)"] = df["Weight (kg)"] / (df["Standing Height (cm)"] / 100.0) ** 2
    df["Waist-to-Height Ratio"] = df["Waist Circumference (cm)"] / df["Standing Height (cm)"]
    df["Waist-to-Hip Ratio"] = df["Waist Circumference (cm)"] / df["Hip Circumference (cm)"]

    assert df.shape == (expected_rows, 10)
    assert np.isfinite(df.to_numpy()).all()
    return df


def load_nhanes_data(
    male_path: Path = MALE_CSV,
    female_path: Path = FEMALE_CSV,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return cleaned `(male, female)` DataFrames with 7 base and 3 derived columns."""
    male_df = _load_single_csv(Path(male_path), EXPECTED_MALE_ROWS)
    female_df = _load_single_csv(Path(female_path), EXPECTED_FEMALE_ROWS)
    return male_df, female_df
