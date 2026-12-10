
import pandas as pd
import pytest

from src.data_cleaning import (
    remove_missing_rows,
    fill_missing_values,
    remove_duplicate_rows
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Name": ["Akhil", "Anjali", None, "Meera", "Meera"],
        "Age": [22, 23, None, 22, 22],
        "Marks": [85, 92, 78, 88, 88]
    })


def test_remove_missing_rows(sample_dataframe):
    cleaned = remove_missing_rows(sample_dataframe)

    assert len(cleaned) == 4
    assert cleaned.isna().sum().sum() == 0


def test_fill_missing_values_with_mean(sample_dataframe):
    cleaned = fill_missing_values(sample_dataframe, "Age", "mean")

    assert cleaned["Age"].isna().sum() == 0
    assert cleaned.loc[2, "Age"] == 22.25


def test_fill_missing_values_with_median(sample_dataframe):
    cleaned = fill_missing_values(sample_dataframe, "Age", "median")

    assert cleaned.loc[2, "Age"] == 22.0


def test_fill_missing_values_with_mode(sample_dataframe):
    cleaned = fill_missing_values(sample_dataframe, "Name", "mode")

    assert cleaned.loc[2, "Name"] == "Meera"


def test_remove_duplicate_rows(sample_dataframe):
    cleaned = remove_duplicate_rows(sample_dataframe)

    assert len(cleaned) == 4
    assert cleaned.duplicated().sum() == 0


def test_original_dataframe_remains_unchanged(sample_dataframe):
    original = sample_dataframe.copy(deep=True)

    remove_missing_rows(sample_dataframe)
    fill_missing_values(sample_dataframe, "Age", "mean")
    remove_duplicate_rows(sample_dataframe)

    pd.testing.assert_frame_equal(sample_dataframe, original)


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError):
        remove_missing_rows([1, 2, 3])


def test_reject_nonexistent_column(sample_dataframe):
    with pytest.raises(ValueError):
        fill_missing_values(sample_dataframe, "Salary", "mean")


def test_reject_mean_for_categorical_column(sample_dataframe):
    with pytest.raises(ValueError):
        fill_missing_values(sample_dataframe, "Name", "mean")


def test_reject_unsupported_method(sample_dataframe):
    with pytest.raises(ValueError):
        fill_missing_values(sample_dataframe, "Age", "maximum")


def test_reject_non_dataframe_for_duplicate_removal():
    with pytest.raises(TypeError):
        remove_duplicate_rows([1, 2, 3])
