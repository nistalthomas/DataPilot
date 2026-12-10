
import pandas as pd
import pytest

from src.analysis.descriptive_stats import (
    calculate_descriptive_statistics
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": [22, 23, 21, 22, 24],
        "Marks": [85, 92, 78, 88, 95],
        "Department": [
            "Data Science",
            "Computer Science",
            "Mathematics",
            "Physics",
            "Data Science"
        ],
        "Empty_Column": [None, None, None, None, None]
    })


def test_dataset_dimensions(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    summary = result["dataset_summary"]

    assert summary["row_count"] == 5
    assert summary["column_count"] == 4
    assert summary["numeric_column_count"] == 2
    assert summary["categorical_column_count"] == 2


def test_calculate_mean(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    assert result["numeric_summary"]["Age"]["mean"] == 22.4
    assert result["numeric_summary"]["Marks"]["mean"] == 87.6


def test_calculate_median(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    assert result["numeric_summary"]["Marks"]["median"] == 88.0


def test_calculate_minimum_and_maximum(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    marks = result["numeric_summary"]["Marks"]

    assert marks["min"] == 78.0
    assert marks["max"] == 95.0


def test_calculate_standard_deviation(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    assert result["numeric_summary"]["Marks"]["std"] == 6.5803


def test_calculate_quartiles(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    marks = result["numeric_summary"]["Marks"]

    assert marks["25%"] == 85.0
    assert marks["50%"] == 88.0
    assert marks["75%"] == 92.0


def test_categorical_frequency(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    frequencies = result["categorical_summary"]["Department"]

    assert frequencies[0] == {
        "value": "Data Science",
        "count": 2
    }


def test_detect_all_null_column(sample_dataframe):
    result = calculate_descriptive_statistics(sample_dataframe)

    assert "Empty_Column" in result["all_null_columns"]
    assert "Empty_Column" not in result["categorical_summary"]


def test_top_n_limit(sample_dataframe):
    result = calculate_descriptive_statistics(
        sample_dataframe,
        top_n=2
    )

    assert len(result["categorical_summary"]["Department"]) == 2


def test_numeric_column_with_missing_values():
    dataframe = pd.DataFrame({
        "Marks": [80, None, 90, 100]
    })

    result = calculate_descriptive_statistics(dataframe)

    assert result["numeric_summary"]["Marks"]["mean"] == 90.0
    assert result["numeric_summary"]["Marks"]["count"] == 3.0


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError):
        calculate_descriptive_statistics([1, 2, 3])


def test_reject_empty_dataframe():
    with pytest.raises(ValueError):
        calculate_descriptive_statistics(pd.DataFrame())


def test_reject_invalid_top_n(sample_dataframe):
    with pytest.raises(ValueError):
        calculate_descriptive_statistics(sample_dataframe, top_n=0)
