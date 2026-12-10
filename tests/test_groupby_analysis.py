
import pandas as pd
import pytest

from src.analysis.groupby_analysis import (
    groupby_analysis,
    top_n_analysis
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Department": [
            "Data Science",
            "Computer Science",
            "Data Science",
            "Physics",
            "Computer Science"
        ],
        "Marks": [85, 92, 95, 88, 80],
        "Sales": [1000, 2000, 1500, 800, 1200]
    })


def test_groupby_mean(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Marks", "mean"
    )

    assert result.iloc[0]["Department"] == "Data Science"
    assert result.iloc[0]["mean_Marks"] == 90.0


def test_groupby_sum(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Sales", "sum"
    )

    assert result.iloc[0]["Department"] == "Computer Science"
    assert result.iloc[0]["sum_Sales"] == 3200


def test_groupby_median(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Marks", "median"
    )

    assert result.iloc[0]["median_Marks"] == 90.0


def test_groupby_minimum(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Marks", "min"
    )

    minimum_marks = dict(
        zip(result["Department"], result["min_Marks"])
    )

    assert minimum_marks["Computer Science"] == 80
    assert minimum_marks["Data Science"] == 85
    assert minimum_marks["Physics"] == 88


def test_groupby_maximum(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Marks", "max"
    )

    assert result.iloc[0]["max_Marks"] == 95


def test_groupby_count(sample_dataframe):
    result = groupby_analysis(
        sample_dataframe, "Department", "Marks", "count"
    )

    counts = dict(
        zip(result["Department"], result["count_Marks"])
    )

    assert counts["Data Science"] == 2
    assert counts["Computer Science"] == 2
    assert counts["Physics"] == 1


def test_top_n_by_sales(sample_dataframe):
    result = top_n_analysis(
        sample_dataframe,
        "Department",
        2,
        "Sales",
        "sum"
    )

    assert len(result) == 2
    assert result.iloc[0]["Department"] == "Computer Science"
    assert result.iloc[0]["sum_Sales"] == 3200


def test_top_n_by_frequency(sample_dataframe):
    result = top_n_analysis(
        sample_dataframe,
        "Department",
        2
    )

    assert len(result) == 2
    assert result.iloc[0]["Department"] == "Data Science"
    assert result.iloc[0]["Count"] == 2


def test_groupby_rejects_invalid_column(sample_dataframe):
    with pytest.raises(ValueError):
        groupby_analysis(
            sample_dataframe, "Region", "Sales", "sum"
        )


def test_groupby_rejects_invalid_aggregation(sample_dataframe):
    with pytest.raises(ValueError):
        groupby_analysis(
            sample_dataframe, "Department", "Sales", "invalid"
        )


def test_groupby_rejects_mean_for_categorical_column(sample_dataframe):
    with pytest.raises(ValueError):
        groupby_analysis(
            sample_dataframe,
            "Department",
            "Department",
            "mean"
        )


def test_top_n_rejects_zero(sample_dataframe):
    with pytest.raises(ValueError):
        top_n_analysis(sample_dataframe, "Department", 0)


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError):
        groupby_analysis(
            [1, 2, 3], "Department", "Sales", "sum"
        )
