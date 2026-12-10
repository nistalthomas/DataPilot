
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.visualization import (
    create_histogram,
    create_bar_chart,
    create_correlation_heatmap,
    create_box_plot,
    create_missing_values_chart,
    create_line_chart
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
        "Missing_Column": [10, None, 20, None, 30]
    })


def test_create_histogram(sample_dataframe):
    chart = create_histogram(sample_dataframe, "Marks")

    assert isinstance(chart, go.Figure)


def test_create_bar_chart(sample_dataframe):
    chart = create_bar_chart(sample_dataframe, "Department")

    assert isinstance(chart, go.Figure)


def test_create_correlation_heatmap(sample_dataframe):
    chart = create_correlation_heatmap(sample_dataframe)

    assert isinstance(chart, go.Figure)


def test_create_box_plot(sample_dataframe):
    chart = create_box_plot(sample_dataframe, "Marks")

    assert isinstance(chart, go.Figure)


def test_create_missing_values_chart(sample_dataframe):
    chart = create_missing_values_chart(sample_dataframe)

    assert isinstance(chart, go.Figure)


def test_create_line_chart(sample_dataframe):
    chart = create_line_chart(
        sample_dataframe,
        "Age",
        "Marks"
    )

    assert isinstance(chart, go.Figure)


def test_histogram_rejects_non_numeric_column(sample_dataframe):
    with pytest.raises(ValueError):
        create_histogram(sample_dataframe, "Department")


def test_histogram_rejects_nonexistent_column(sample_dataframe):
    with pytest.raises(ValueError):
        create_histogram(sample_dataframe, "Salary")


def test_correlation_requires_two_numeric_columns():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22]
    })

    with pytest.raises(ValueError):
        create_correlation_heatmap(dataframe)


def test_missing_chart_rejects_dataset_without_missing_values():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22],
        "Marks": [80, 85, 90]
    })

    with pytest.raises(ValueError):
        create_missing_values_chart(dataframe)
