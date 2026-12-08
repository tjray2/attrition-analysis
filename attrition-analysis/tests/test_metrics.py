"""Tests for the attrition metrics in src/metrics.py.

"Attrition rate" always means: leavers in a group / employees in that group * 100.
Each test uses a tiny hand-made dataset so the expected answer can be checked by hand.
"""
from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


def make_employees():
    """Six employees: 3 leavers (50% overall).

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             4000    Yes
    3   Sales       No        3             6000    No
    4   HR          No        3             7000    No
    5   HR          Yes       2             5000    Yes
    6   Finance     No        4             9000    No
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "Finance"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 3, 3, 2, 4],
            "monthly_income": [3000, 4000, 6000, 7000, 5000, 9000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )


def as_dict(table, key):
    """Turn a result table into {group: row} so tests can look up a group by name."""
    return table.set_index(key).to_dict("index")


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_returns_expected_percent():
    assert attrition_rate(make_employees()) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everybody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_returns_expected_columns():
    result = attrition_by_department(make_employees())
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_counts_and_rates():
    result = as_dict(attrition_by_department(make_employees()), "department")
    assert result["Sales"] == {"employees": 3, "leavers": 2, "attrition_rate": 66.67}
    assert result["HR"] == {"employees": 2, "leavers": 1, "attrition_rate": 50.0}
    assert result["Finance"] == {"employees": 1, "leavers": 0, "attrition_rate": 0.0}


def test_attrition_by_department_sorted_highest_rate_first():
    result = attrition_by_department(make_employees())
    assert list(result["department"]) == ["Sales", "HR", "Finance"]


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_returns_expected_columns():
    result = attrition_by_overtime(make_employees())
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_counts_and_rates():
    result = as_dict(attrition_by_overtime(make_employees()), "overtime")
    assert result["Yes"] == {"employees": 3, "leavers": 3, "attrition_rate": 100.0}
    assert result["No"] == {"employees": 3, "leavers": 0, "attrition_rate": 0.0}


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_returns_expected_columns():
    result = satisfaction_summary(make_employees())
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_uses_group_size():
    # Level 2 has 2 employees and 2 leavers -> 100%.
    # (The old bug divided by all 3 company leavers and reported 66.67%.)
    result = as_dict(satisfaction_summary(make_employees()), "job_satisfaction")
    assert result[1] == {"employees": 1, "leavers": 1, "attrition_rate": 100.0}
    assert result[2] == {"employees": 2, "leavers": 2, "attrition_rate": 100.0}
    assert result[3] == {"employees": 2, "leavers": 0, "attrition_rate": 0.0}
    assert result[4] == {"employees": 1, "leavers": 0, "attrition_rate": 0.0}


def test_satisfaction_summary_sorted_low_to_high():
    result = satisfaction_summary(make_employees())
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition():
    result = as_dict(average_income_by_attrition(make_employees()), "attrition")
    assert result["Yes"]["avg_monthly_income"] == 4000.0  # (3000 + 4000 + 5000) / 3
    assert result["No"]["avg_monthly_income"] == 7333.33  # (6000 + 7000 + 9000) / 3, rounded


# ---------------------------------------------------------------------------
# Consistency: every breakdown must add up to the company totals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "breakdown", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_breakdowns_add_up_to_company_totals(breakdown):
    df = make_employees()
    result = breakdown(df)
    assert result["employees"].sum() == len(df)
    assert result["leavers"].sum() == (df["attrition"] == "Yes").sum()


@pytest.mark.parametrize(
    "breakdown", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_group_rates_are_between_0_and_100(breakdown):
    result = breakdown(make_employees())
    assert result["attrition_rate"].between(0, 100).all()


# ---------------------------------------------------------------------------
# Known issues found in review, not fixed yet.
# strict=True: once a fix lands, these "unexpectedly pass" and pytest flags them,
# so the marker can be removed and they become normal tests.
# ---------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, raises=ZeroDivisionError,
                   reason="Known issue: attrition_rate divides by zero on an empty dataset")
def test_attrition_rate_on_empty_data_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


@pytest.mark.xfail(strict=True,
                   reason="Known issue: employees are counted by employee_id, so a blank ID "
                          "is dropped from 'employees' but still counted in 'leavers'")
def test_blank_employee_id_still_counted_as_employee():
    df = make_employees()
    df.loc[0, "employee_id"] = None
    sales = as_dict(attrition_by_department(df), "department")["Sales"]
    assert sales["employees"] == 3
    assert sales["attrition_rate"] <= 100


# ---------------------------------------------------------------------------
# End-to-end check on the real dataset (load -> clean -> metrics).
# These numbers were checked by hand against data/employees.csv.
# If the data file changes, update them on purpose.
# ---------------------------------------------------------------------------

@pytest.fixture
def real_data():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_real_data_overall_rate(real_data):
    assert len(real_data) == 30
    assert attrition_rate(real_data) == 43.33  # 13 of 30


def test_real_data_department_rates(real_data):
    rates = attrition_by_department(real_data).set_index("department")["attrition_rate"].to_dict()
    assert rates == {
        "Sales": 60.0,
        "Support": 60.0,
        "Operations": 40.0,
        "HR": 40.0,
        "IT": 40.0,
        "Finance": 20.0,
    }


def test_real_data_overtime_rates(real_data):
    result = as_dict(attrition_by_overtime(real_data), "overtime")
    assert result["Yes"] == {"employees": 13, "leavers": 13, "attrition_rate": 100.0}
    assert result["No"] == {"employees": 17, "leavers": 0, "attrition_rate": 0.0}


def test_real_data_satisfaction_rates(real_data):
    rates = satisfaction_summary(real_data).set_index("job_satisfaction")["attrition_rate"].to_dict()
    assert rates == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}


def test_real_data_average_income(real_data):
    result = as_dict(average_income_by_attrition(real_data), "attrition")
    assert result["Yes"]["avg_monthly_income"] == 4415.38
    assert result["No"]["avg_monthly_income"] == 6311.76
