
import pandas as pd
import pytest

from src.analysis.correlation import calculate_correlation


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Study_Hours": [1, 2, 3, 4, 5],
        "Marks": [20, 40, 60, 80, 100],
        "Sleep_Hours": [10, 8, 6, 4, 2]
    })


def test_pearson_correlation(sample_dataframe):
    result = calculate_correlation(
        sample_dataframe,
        method="pearson"
    )

    matrix = result["correlation_matrix"]

    assert matrix["Study_Hours"]["Marks"] == 1.0
    assert matrix["Study_Hours"]["Sleep_Hours"] == -1.0


def test_spearman_correlation(sample_dataframe):
    result = calculate_correlation(
        sample_dataframe,
        method="spearman"
    )

    matrix = result["correlation_matrix"]

    assert matrix["Study_Hours"]["Marks"] == 1.0
    assert matrix["Study_Hours"]["Sleep_Hours"] == -1.0


def test_strongest_positive_correlation(sample_dataframe):
    result = calculate_correlation(sample_dataframe)

    strongest = result["strongest_positive"]

    assert strongest["correlation"] == 1.0
    assert strongest["column_1"] == "Study_Hours"
    assert strongest["column_2"] == "Marks"


def test_strongest_negative_correlation(sample_dataframe):
    result = calculate_correlation(sample_dataframe)

    strongest = result["strongest_negative"]

    assert strongest["correlation"] == -1.0


def test_correlation_pairs(sample_dataframe):
    result = calculate_correlation(sample_dataframe)

    assert len(result["correlation_pairs"]) == 3


def test_selected_columns(sample_dataframe):
    result = calculate_correlation(
        sample_dataframe,
        columns=["Study_Hours", "Marks"]
    )

    assert result["columns_analyzed"] == [
        "Study_Hours",
        "Marks"
    ]


def test_reject_invalid_method(sample_dataframe):
    with pytest.raises(ValueError):
        calculate_correlation(
            sample_dataframe,
            method="invalid"
        )


def test_reject_nonexistent_column(sample_dataframe):
    with pytest.raises(ValueError):
        calculate_correlation(
            sample_dataframe,
            columns=["Study_Hours", "Salary"]
        )


def test_reject_categorical_column():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22],
        "Department": ["Physics", "Maths", "Data Science"]
    })

    with pytest.raises(ValueError):
        calculate_correlation(
            dataframe,
            columns=["Age", "Department"]
        )


def test_reject_constant_columns():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22],
        "Constant": [5, 5, 5]
    })

    with pytest.raises(ValueError):
        calculate_correlation(dataframe)


def test_reject_single_numeric_column():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22]
    })

    with pytest.raises(ValueError):
        calculate_correlation(dataframe)


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError):
        calculate_correlation([1, 2, 3])


def test_reject_empty_dataframe():
    with pytest.raises(ValueError):
        calculate_correlation(pd.DataFrame())


def test_reject_duplicate_selected_columns(sample_dataframe):
    with pytest.raises(ValueError):
        calculate_correlation(
            sample_dataframe,
            columns=["Study_Hours", "Study_Hours"]
        )
