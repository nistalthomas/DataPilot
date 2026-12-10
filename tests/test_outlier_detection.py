
import pandas as pd
import pytest

from src.analysis.outlier_detection import detect_outliers


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Marks": [72, 75, 78, 80, 82, 85, 88, 95, 250]
    })


def test_iqr_detects_outlier(sample_dataframe):
    result = detect_outliers(sample_dataframe, "Marks")

    assert result["outlier_count"] == 1
    assert result["outlier_values"] == [250]


def test_zscore_detection():
    dataframe = pd.DataFrame({
        "Values": [10] * 19 + [100]
    })

    result = detect_outliers(
        dataframe, "Values", method="zscore"
    )

    assert result["outlier_count"] == 1
    assert result["outlier_values"] == [100]


def test_custom_iqr_threshold(sample_dataframe):
    result = detect_outliers(
        sample_dataframe,
        "Marks",
        method="iqr",
        threshold=2
    )

    assert result["threshold"] == 2


def test_outlier_indices(sample_dataframe):
    result = detect_outliers(sample_dataframe, "Marks")

    assert result["outlier_indices"] == [8]


def test_result_contains_required_fields(sample_dataframe):
    result = detect_outliers(sample_dataframe, "Marks")

    expected_keys = {
        "method",
        "column",
        "threshold",
        "outlier_count",
        "outlier_indices",
        "outlier_values",
        "lower_bound",
        "upper_bound"
    }

    assert set(result.keys()) == expected_keys


def test_reject_invalid_method(sample_dataframe):
    with pytest.raises(ValueError):
        detect_outliers(
            sample_dataframe,
            "Marks",
            method="invalid"
        )


def test_reject_nonexistent_column(sample_dataframe):
    with pytest.raises(ValueError):
        detect_outliers(sample_dataframe, "Salary")


def test_reject_categorical_column():
    dataframe = pd.DataFrame({
        "Department": ["Physics", "Maths", "Data Science"]
    })

    with pytest.raises(ValueError):
        detect_outliers(dataframe, "Department")


def test_reject_constant_column_for_zscore():
    dataframe = pd.DataFrame({
        "Values": [5, 5, 5, 5]
    })

    with pytest.raises(ValueError):
        detect_outliers(
            dataframe,
            "Values",
            method="zscore"
        )


def test_reject_single_valid_value():
    dataframe = pd.DataFrame({
        "Values": [10, None, None]
    })

    with pytest.raises(ValueError):
        detect_outliers(dataframe, "Values")


def test_reject_invalid_threshold(sample_dataframe):
    with pytest.raises(ValueError):
        detect_outliers(
            sample_dataframe,
            "Marks",
            threshold=-1
        )


def test_reject_non_dataframe():
    with pytest.raises(TypeError):
        detect_outliers([10, 20, 30], "Values")


def test_reject_empty_dataframe():
    with pytest.raises(ValueError):
        detect_outliers(pd.DataFrame(), "Marks")


def test_missing_values_are_ignored():
    dataframe = pd.DataFrame({
        "Values": [10, 12, 11, 13, None, 100]
    })

    result = detect_outliers(dataframe, "Values")

    assert None not in result["outlier_values"]
