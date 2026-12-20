"""Offline Streamlit AppTest checks covering all 4 tabs and key Predictor edge cases."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_all_four_tabs_load_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert len(at.exception) == 0
    assert [t.label for t in at.tabs] == [
        "1. Explorer",
        "2. Compare",
        "3. Predictor",
        "4. About & Limitations",
    ]
    assert len(at.dataframe) >= 2
    assert len(at.metric) >= 7


def test_explorer_and_compare_interactions():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.radio(key="exp_sex").set_value("Male").run()
    at.selectbox(key="exp_var").set_value("BMI (kg/m²)").run()
    at.selectbox(key="cmp_var").set_value("Standing Height (cm)").run()
    assert len(at.exception) == 0

    metric_labels = [m.label for m in at.metric]
    d_idx = metric_labels.index("Cohen's d (pooled SD)")
    p_idx = metric_labels.index("Welch t-test p-value")
    assert d_idx < p_idx, "Effect size must appear before p-value!"


def test_predictor_edge_cases_and_bmi_guard():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    # By default actual weight is blank, so BMI must not be computed from predicted weight
    assert any(m.value == "Not entered" for m in at.metric)

    # Valid extreme height inside INPUT_RANGES (120-220) but outside 1st-99th percentile
    at.number_input(key="pred_ht_Female").set_value(210.0).run()
    assert len(at.exception) == 0
    assert len(at.warning) >= 1

    # Invalid inputs must show friendly error and never raise an exception
    for bad in (0.0, -10.0, 300.0):
        at.number_input(key="pred_ht_Female").set_value(bad).run()
        assert len(at.exception) == 0
        assert len(at.error) >= 1

    # Valid optional actual weight calculates BMI
    at.number_input(key="pred_ht_Female").set_value(160.0).run()
    at.number_input(key="pred_actual_wt_Female").set_value(70.0).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert any("27.3 kg/m²" in m.value for m in at.metric)
