
import pandas as pd
import pytest

from src.agent.tools import execute_tool, validate_tool_arguments


@pytest.fixture
def sample_dataframe():
    """Create a sample dataset for testing all registered tools."""

    return pd.DataFrame({
        "Subject": [
            "Physics", "Physics", "Physics",
            "Maths", "Maths", "Maths"
        ],
        "Group": ["A", "A", "A", "B", "B", "B"],
        "Marks": [70, 75, 80, 85, 90, 95],
        "Age": [21, 22, None, 23, 24, 25],
        "Attendance": [80, 85, 90, 90, 95, 100]
    })


def test_dataset_summary(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "dataset_summary",
        {}
    )

    assert result["success"] is True
    assert result["tool_name"] == "dataset_summary"
    assert result["result"]["row_count"] == 6
    assert result["result"]["column_count"] == 5


def test_missing_values(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "missing_values",
        {}
    )

    assert result["success"] is True
    assert result["result"]["total_missing_values"] == 1


def test_groupby_analysis(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "groupby_analysis",
        {
            "group_column": "Subject",
            "value_column": "Marks",
            "aggregation": "mean"
        }
    )

    assert result["success"] is True

    output = result["result"]

    physics_mean = output.loc[
        output["Subject"] == "Physics",
        "mean_Marks"
    ].iloc[0]

    assert physics_mean == pytest.approx(75.0)


def test_top_n_analysis(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "top_n_analysis",
        {
            "column": "Subject",
            "n": 2
        }
    )

    assert result["success"] is True
    assert len(result["result"]) == 2


def test_correlation_analysis(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "correlation_analysis",
        {
            "method": "pearson"
        }
    )

    assert result["success"] is True
    assert "correlation_matrix" in result["result"]


def test_outlier_detection(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "outlier_detection",
        {
            "column": "Marks",
            "method": "iqr"
        }
    )

    assert result["success"] is True
    assert result["result"]["column"] == "Marks"
    assert "outlier_count" in result["result"]


def test_statistical_test(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "statistical_test",
        {
            "test_type": "t_test",
            "target": "Marks",
            "group_column": "Group"
        }
    )

    assert result["success"] is True
    assert "statistic" in result["result"]
    assert "p_value" in result["result"]
    assert "is_significant" in result["result"]


def test_unknown_tool_is_rejected(sample_dataframe):
    result = execute_tool(
        sample_dataframe,
        "unknown_tool",
        {}
    )

    assert result["success"] is False
    assert "Unknown tool" in result["error"]


def test_missing_required_arguments_are_rejected():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "groupby_analysis",
            {}
        )


def test_invalid_aggregation_is_rejected():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "groupby_analysis",
            {
                "group_column": "Subject",
                "value_column": "Marks",
                "aggregation": "average"
            }
        )


def test_invalid_top_n_is_rejected():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "top_n_analysis",
            {
                "column": "Subject",
                "n": 150
            }
        )


def test_extra_arguments_are_rejected():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "dataset_summary",
            {
                "unexpected_argument": "test"
            }
        )


def test_invalid_dataset_is_rejected():
    result = execute_tool(
        "not a dataframe",
        "dataset_summary",
        {}
    )

    assert result["success"] is False
    assert "pandas DataFrame" in result["error"]
