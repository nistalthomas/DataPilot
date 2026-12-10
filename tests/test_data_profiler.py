
import pandas as pd
import pytest

from src.data_profiler import profile_dataframe


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Name": ["Akhil", "Anjali", "Arjun", "Meera", "Rahul"],
        "Age": [22, 23, 21, 22, 24],
        "Department": [
            "Data Science",
            "Computer Science",
            "Mathematics",
            "Physics",
            "Data Science"
        ],
        "Marks": [85, 92, 78, 88, 95]
    })


def test_profile_dataset_dimensions(sample_dataframe):
    profile = profile_dataframe(sample_dataframe)

    assert profile["row_count"] == 5
    assert profile["column_count"] == 4


def test_identify_numeric_and_categorical_columns(sample_dataframe):
    profile = profile_dataframe(sample_dataframe)

    assert profile["numeric_columns"] == ["Age", "Marks"]

    assert profile["categorical_columns"] == [
        "Name",
        "Department"
    ]


def test_calculate_missing_values():
    dataframe = pd.DataFrame({
        "Name": ["Akhil", None, "Arjun", None],
        "Age": [22, 23, None, 24]
    })

    profile = profile_dataframe(dataframe)

    assert profile["missing_by_column"]["Name"]["count"] == 2
    assert profile["missing_by_column"]["Name"]["percentage"] == 50.0

    assert profile["missing_by_column"]["Age"]["count"] == 1
    assert profile["missing_by_column"]["Age"]["percentage"] == 25.0


def test_count_duplicate_rows():
    dataframe = pd.DataFrame({
        "Name": ["Akhil", "Anjali", "Akhil"],
        "Marks": [85, 92, 85]
    })

    profile = profile_dataframe(dataframe)

    assert profile["duplicate_rows"] == 1


def test_calculate_unique_counts(sample_dataframe):
    profile = profile_dataframe(sample_dataframe)

    assert profile["unique_counts"]["Name"] == 5
    assert profile["unique_counts"]["Department"] == 4


def test_calculate_numeric_summary(sample_dataframe):
    profile = profile_dataframe(sample_dataframe)

    assert profile["numeric_summary"]["Marks"]["mean"] == 87.6
    assert profile["numeric_summary"]["Marks"]["min"] == 78.0
    assert profile["numeric_summary"]["Marks"]["max"] == 95.0


def test_generate_categorical_summary(sample_dataframe):
    profile = profile_dataframe(sample_dataframe)

    department_summary = profile["categorical_summary"]["Department"]

    assert department_summary["Data Science"] == 2
    assert department_summary["Physics"] == 1


def test_detect_constant_column():
    dataframe = pd.DataFrame({
        "Age": [22, 22, 22],
        "Marks": [80, 85, 90]
    })

    profile = profile_dataframe(dataframe)

    assert any(
        "Age" in warning
        for warning in profile["warnings"]
    )


def test_detect_high_missing_values():
    dataframe = pd.DataFrame({
        "Name": ["Akhil", None, None, None],
        "Age": [22, 23, 24, 25]
    })

    profile = profile_dataframe(dataframe)

    assert any(
        "Name" in warning and "75.0%" in warning
        for warning in profile["warnings"]
    )


def test_detect_duplicate_warning():
    dataframe = pd.DataFrame({
        "Name": ["Akhil", "Akhil"],
        "Marks": [85, 85]
    })

    profile = profile_dataframe(dataframe)

    assert any(
        "duplicate rows" in warning
        for warning in profile["warnings"]
    )


def test_reject_non_dataframe_input():
    with pytest.raises(TypeError):
        profile_dataframe([1, 2, 3])


def test_reject_dataframe_without_columns():
    dataframe = pd.DataFrame(index=[0, 1, 2])

    with pytest.raises(ValueError):
        profile_dataframe(dataframe)
