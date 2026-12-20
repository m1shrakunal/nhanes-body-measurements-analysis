"""Tests for src/data.py NHANES dataset loading and derived columns."""

import numpy as np
import pytest

from src.data import (
    ALL_COLUMNS,
    BASE_COLUMNS,
    EXPECTED_FEMALE_ROWS,
    EXPECTED_MALE_ROWS,
    FEMALE_CSV,
    MALE_CSV,
    load_nhanes_data,
)


@pytest.fixture(scope="module")
def datasets():
    return load_nhanes_data()


def test_shapes_and_columns(datasets):
    male_df, female_df = datasets
    assert male_df.shape == (EXPECTED_MALE_ROWS, 10) == (4081, 10)
    assert female_df.shape == (EXPECTED_FEMALE_ROWS, 10) == (4221, 10)
    assert list(male_df.columns) == ALL_COLUMNS
    assert list(female_df.columns) == ALL_COLUMNS


def test_no_missing_infinite_or_nonpositive_values(datasets):
    for df in datasets:
        arr = df.to_numpy()
        assert np.isnan(arr).sum() == 0
        assert np.isfinite(arr).all()
        assert (arr > 0).all()


def test_female_row0_derived_values(datasets):
    _, female_df = datasets
    row0 = female_df.iloc[0]
    assert np.isclose(row0["BMI (kg/m²)"], 37.835041, rtol=0, atol=1e-6)
    assert np.isclose(row0["Waist-to-Height Ratio"], 0.735955, rtol=0, atol=1e-6)
    assert np.isclose(row0["Waist-to-Hip Ratio"], 0.934972, rtol=0, atol=1e-6)


def test_matches_numpy_genfromtxt(datasets):
    male_df, female_df = datasets
    male_np = np.genfromtxt(MALE_CSV, delimiter=",")[1:]
    female_np = np.genfromtxt(FEMALE_CSV, delimiter=",")[1:]
    assert np.allclose(male_df[BASE_COLUMNS].to_numpy(), male_np, rtol=0, atol=1e-12)
    assert np.allclose(female_df[BASE_COLUMNS].to_numpy(), female_np, rtol=0, atol=1e-12)
