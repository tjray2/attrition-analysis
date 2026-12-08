"""Tests for the cleaning step in src/load_data.py.

The metrics only give correct answers if cleaning hands them consistent values,
so these tests check each cleaning rule.
"""
import numpy as np
import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data


def make_raw():
    """Three employees with the kinds of mess cleaning is meant to fix."""
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": [" Sales ", None, "HR"],
            "age": [30, 40, 50],
            "monthly_income": [4000, np.nan, 6000],
            "job_satisfaction": [2, np.nan, 4],
            "overtime": ["Yes ", None, "No"],
            "travel_frequency": [" Frequent", None, "Rarely"],
            "years_at_company": [1, 5, 10],
            "attrition": [" yes", "NO", "No"],
        }
    )


def test_missing_required_column_raises_clear_error():
    df = make_raw().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_all_required_columns_are_checked():
    for column in REQUIRED_COLUMNS:
        with pytest.raises(ValueError):
            clean_employee_data(make_raw().drop(columns=[column]))


def test_text_columns_are_trimmed():
    cleaned = clean_employee_data(make_raw())
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "overtime"] == "Yes"
    assert cleaned.loc[0, "travel_frequency"] == "Frequent"


def test_attrition_is_standardized_to_yes_or_no():
    cleaned = clean_employee_data(make_raw())
    assert list(cleaned["attrition"]) == ["Yes", "No", "No"]


def test_blank_values_get_documented_defaults():
    cleaned = clean_employee_data(make_raw())
    blank_row = cleaned.loc[1]
    assert blank_row["department"] == "Unknown"
    assert blank_row["overtime"] == "No"
    assert blank_row["travel_frequency"] == "Rarely"
    assert blank_row["job_satisfaction"] == 3
    assert blank_row["monthly_income"] == 5000  # median of 4000 and 6000


def test_cleaning_does_not_change_the_original_data():
    raw = make_raw()
    before = raw.copy()
    clean_employee_data(raw)
    pd.testing.assert_frame_equal(raw, before)


# Known issues found in review, not fixed yet (see test_metrics.py for how xfail is used).

@pytest.mark.xfail(strict=True,
                   reason="Known issue: overtime is trimmed but not capitalized consistently, "
                          "so 'yes' and 'Yes' become separate groups")
def test_overtime_capitalization_is_standardized():
    raw = make_raw()
    raw.loc[0, "overtime"] = "yes"
    cleaned = clean_employee_data(raw)
    assert cleaned.loc[0, "overtime"] == "Yes"


@pytest.mark.xfail(pd.__version__.startswith("2."), strict=True,
                   reason="Known issue on pandas 2.x (the version in requirements.txt): "
                          "a blank attrition value becomes the text 'None'/'Nan' instead of "
                          "staying missing. pandas 3 keeps it missing.")
def test_blank_attrition_stays_missing():
    raw = make_raw()
    raw.loc[0, "attrition"] = None
    cleaned = clean_employee_data(raw)
    assert pd.isna(cleaned.loc[0, "attrition"])
