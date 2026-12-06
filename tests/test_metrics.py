"""Tests for the attrition metrics.

Most tests use a small, made-up dataset of 8 employees, so every expected
answer can be checked by hand. The last section runs the real CSV and checks
the headline numbers in the report.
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


@pytest.fixture
def sample_df():
    """8 employees. Hand-calculated answers:

    - Overall: 3 of 8 left -> 37.5%
    - Sales: 2 of 3 left -> 66.67%; HR: 1 of 3 -> 33.33%; IT: 0 of 2 -> 0%
    - Overtime Yes: 3 of 4 left -> 75%; Overtime No: 0 of 4 -> 0%
    - Satisfaction 1: 2 of 2 -> 100%; 2: 1 of 2 -> 50%; 3: 0 of 2; 4: 0 of 2
    - Avg income: leavers (3000+4000+5000)/3 = 4000; stayers (6000*5)/5 = 6000
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 3, 1, 4, 3, 2, 4],
            "monthly_income": [3000, 4000, 6000, 5000, 6000, 6000, 6000, 6000],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No", "No", "No"],
        }
    )


def rates_by(result, key):
    """Turn a grouped result into {group: attrition_rate} for easy comparison."""
    return dict(zip(result[key], result["attrition_rate"]))


# ---------------------------------------------------------------- attrition_rate


def test_attrition_rate_returns_expected_percent(sample_df):
    assert attrition_rate(sample_df) == 37.5


def test_attrition_rate_is_rounded_to_two_decimals():
    df = pd.DataFrame({"attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.parametrize(
    "values, expected",
    [(["Yes", "Yes"], 100.0), (["No", "No"], 0.0)],
)
def test_attrition_rate_handles_all_or_none_leaving(values, expected):
    assert attrition_rate(pd.DataFrame({"attrition": values})) == expected


def test_attrition_rate_only_counts_exact_yes():
    # Metrics expect cleaned data; anything other than "Yes" is not a leaver.
    df = pd.DataFrame({"attrition": ["Yes", "yes", "Y", "No"]})
    assert attrition_rate(df) == 25.0


# ------------------------------------------------------- attrition_by_department


def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df).set_index("department")
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert rates_by(result.reset_index(), "department") == {
        "Sales": 66.67,
        "HR": 33.33,
        "IT": 0.0,
    }


def test_attrition_by_department_sorted_highest_first(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result["department"]) == ["Sales", "HR", "IT"]


def test_attrition_by_department_keeps_departments_with_no_leavers(sample_df):
    # IT had no leavers, but it must still appear in the table.
    assert "IT" in list(attrition_by_department(sample_df)["department"])


# --------------------------------------------------------- attrition_by_overtime


def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]
    assert rates_by(result, "overtime") == {"Yes": 75.0, "No": 0.0}
    assert list(result["employees"]) == [4, 4]


# ---------------------------------------------------- average_income_by_attrition


def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    assert dict(zip(result["attrition"], result["avg_monthly_income"])) == {
        "Yes": 4000.0,
        "No": 6000.0,
    }


# ------------------------------------------------------------ satisfaction_summary


def test_satisfaction_summary_rate_is_within_each_group(sample_df):
    # Guards the earlier bug: the rate must divide by the group's own
    # headcount, not by the total number of leavers in the company.
    result = satisfaction_summary(sample_df)
    assert rates_by(result, "job_satisfaction") == {1: 100.0, 2: 50.0, 3: 0.0, 4: 0.0}


def test_satisfaction_summary_columns_and_order(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "employees", "leavers", "attrition_rate"]
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# -------------------------------------------------- consistency across breakdowns


@pytest.mark.parametrize(
    "func", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_breakdowns_add_up_to_company_totals(sample_df, func):
    # Every employee and every leaver should be counted exactly once.
    result = func(sample_df)
    assert result["employees"].sum() == len(sample_df)
    assert result["leavers"].sum() == (sample_df["attrition"] == "Yes").sum()


@pytest.mark.parametrize(
    "func", [attrition_by_department, attrition_by_overtime, satisfaction_summary]
)
def test_breakdown_rates_are_valid_percentages(sample_df, func):
    rates = func(sample_df)["attrition_rate"]
    assert rates.between(0, 100).all()


# ----------------------------------------------------------------- known issues
# These describe the correct behavior for bugs that are not fixed yet.
# strict=True means the test suite will flag it once the bug is fixed,
# so the marker can be removed.


@pytest.mark.xfail(strict=True, reason="Known issue: crashes with ZeroDivisionError on empty data")
def test_attrition_rate_on_empty_data_returns_zero():
    assert attrition_rate(pd.DataFrame({"attrition": []})) == 0.0


@pytest.mark.xfail(strict=True, reason="Known issue: blank employee_id is left out of headcount")
def test_department_headcount_includes_rows_with_blank_id():
    df = pd.DataFrame(
        {"employee_id": [1, None], "department": ["Sales", "Sales"], "attrition": ["Yes", "Yes"]}
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 2
    assert result.loc[0, "attrition_rate"] == 100.0


# ----------------------------------------------------- real data (end to end)


@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_cleaning_standardizes_attrition_so_leavers_are_counted():
    raw = pd.DataFrame(
        {
            "employee_id": [1, 2],
            "department": ["Sales", "Sales"],
            "age": [30, 40],
            "monthly_income": [4000, 5000],
            "job_satisfaction": [2, 3],
            "overtime": ["Yes", "No"],
            "travel_frequency": ["Frequent", "Rarely"],
            "years_at_company": [2, 5],
            "attrition": [" yes ", "no"],
        }
    )
    assert attrition_rate(clean_employee_data(raw)) == 50.0


def test_real_data_headline_numbers(real_df):
    # Regression check: these are the figures the report currently shows.
    assert len(real_df) == 30
    assert attrition_rate(real_df) == 43.33
    assert rates_by(attrition_by_overtime(real_df), "overtime") == {"No": 0.0, "Yes": 100.0}
    assert rates_by(satisfaction_summary(real_df), "job_satisfaction") == {
        1: 100.0,
        2: 100.0,
        3: 0.0,
        4: 0.0,
    }
