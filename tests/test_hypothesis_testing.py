
import pandas as pd
import pytest

from src.analysis.hypothesis_testing import perform_hypothesis_test


@pytest.fixture
def t_test_dataframe():
    return pd.DataFrame({
        "Department": ["Physics"] * 5 + ["Maths"] * 5,
        "Marks": [70, 72, 75, 74, 73, 85, 88, 90, 87, 89]
    })


@pytest.fixture
def anova_dataframe():
    return pd.DataFrame({
        "Department": (
            ["Physics"] * 5
            + ["Maths"] * 5
            + ["Computer Science"] * 5
        ),
        "Marks": [
            70, 72, 75, 74, 73,
            85, 88, 90, 87, 89,
            92, 95, 94, 96, 93
        ]
    })


@pytest.fixture
def chi_square_dataframe():
    return pd.DataFrame({
        "Gender": [
            "Male", "Male", "Male", "Female",
            "Female", "Female", "Male", "Female",
            "Male", "Female", "Male", "Female"
        ],
        "Preference": [
            "Python", "Python", "SQL", "Python",
            "SQL", "SQL", "Python", "Python",
            "SQL", "SQL", "Python", "SQL"
        ]
    })


def test_independent_t_test(t_test_dataframe):
    result = perform_hypothesis_test(
        t_test_dataframe,
        "t_test",
        "Marks",
        group_column="Department"
    )

    assert result["test_type"] == "t_test"
    assert result["is_significant"] is True
    assert result["p_value"] < 0.05


def test_t_test_group_information(t_test_dataframe):
    result = perform_hypothesis_test(
        t_test_dataframe,
        "t_test",
        "Marks",
        group_column="Department"
    )

    assert result["sample_information"]["groups"] == {
        "Physics": 5,
        "Maths": 5
    }


def test_chi_square_test(chi_square_dataframe):
    result = perform_hypothesis_test(
        chi_square_dataframe,
        "chi_square",
        "Gender",
        feature_column="Preference"
    )

    assert result["test_type"] == "chi_square"
    assert result["statistic"] > 0
    assert result["p_value"] >= 0


def test_chi_square_small_frequency_warning(chi_square_dataframe):
    result = perform_hypothesis_test(
        chi_square_dataframe,
        "chi_square",
        "Gender",
        feature_column="Preference"
    )

    assert (
        result["sample_information"]
        ["cells_with_expected_count_below_5"] > 0
    )


def test_anova(anova_dataframe):
    result = perform_hypothesis_test(
        anova_dataframe,
        "anova",
        "Marks",
        group_column="Department"
    )

    assert result["test_type"] == "anova"
    assert result["is_significant"] is True
    assert result["p_value"] < 0.05


def test_anova_group_information(anova_dataframe):
    result = perform_hypothesis_test(
        anova_dataframe,
        "anova",
        "Marks",
        group_column="Department"
    )

    assert len(result["sample_information"]["groups"]) == 3


def test_reject_invalid_test_type(t_test_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            t_test_dataframe,
            "invalid",
            "Marks"
        )


def test_reject_missing_target_column(t_test_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            t_test_dataframe,
            "t_test",
            "Salary",
            group_column="Department"
        )


def test_reject_missing_group_column(t_test_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            t_test_dataframe,
            "t_test",
            "Marks",
            group_column="Course"
        )


def test_reject_non_numeric_t_test_target():
    dataframe = pd.DataFrame({
        "Department": ["Physics", "Physics", "Maths", "Maths"],
        "Marks": ["A", "B", "A", "B"]
    })

    with pytest.raises(ValueError):
        perform_hypothesis_test(
            dataframe,
            "t_test",
            "Marks",
            group_column="Department"
        )


def test_reject_t_test_with_more_than_two_groups(anova_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            anova_dataframe,
            "t_test",
            "Marks",
            group_column="Department"
        )


def test_reject_t_test_with_insufficient_samples():
    dataframe = pd.DataFrame({
        "Department": ["Physics", "Maths", "Maths"],
        "Marks": [70, 85, 90]
    })

    with pytest.raises(ValueError):
        perform_hypothesis_test(
            dataframe,
            "t_test",
            "Marks",
            group_column="Department"
        )


def test_reject_anova_with_two_groups(t_test_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            t_test_dataframe,
            "anova",
            "Marks",
            group_column="Department"
        )


def test_reject_anova_with_numeric_group(anova_dataframe):
    dataframe = anova_dataframe.copy()
    dataframe["Group_Number"] = [1] * 5 + [2] * 5 + [3] * 5

    with pytest.raises(ValueError):
        perform_hypothesis_test(
            dataframe,
            "anova",
            "Marks",
            group_column="Group_Number"
        )


def test_reject_chi_square_with_numeric_column():
    dataframe = pd.DataFrame({
        "Age": [20, 21, 22, 23],
        "Department": ["Physics", "Maths", "Physics", "Maths"]
    })

    with pytest.raises(ValueError):
        perform_hypothesis_test(
            dataframe,
            "chi_square",
            "Age",
            feature_column="Department"
        )


def test_reject_chi_square_without_feature():
    dataframe = pd.DataFrame({
        "Gender": ["Male", "Female", "Male", "Female"]
    })

    with pytest.raises(ValueError):
        perform_hypothesis_test(
            dataframe,
            "chi_square",
            "Gender"
        )


def test_reject_invalid_alpha(t_test_dataframe):
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            t_test_dataframe,
            "t_test",
            "Marks",
            group_column="Department",
            alpha=1
        )


def test_reject_non_dataframe():
    with pytest.raises(TypeError):
        perform_hypothesis_test(
            [1, 2, 3],
            "t_test",
            "Marks",
            group_column="Department"
        )


def test_reject_empty_dataframe():
    with pytest.raises(ValueError):
        perform_hypothesis_test(
            pd.DataFrame(),
            "t_test",
            "Marks",
            group_column="Department"
        )


def test_result_contains_required_fields(t_test_dataframe):
    result = perform_hypothesis_test(
        t_test_dataframe,
        "t_test",
        "Marks",
        group_column="Department"
    )

    expected_keys = {
        "test_type",
        "target",
        "statistic",
        "p_value",
        "alpha",
        "is_significant",
        "interpretation",
        "sample_information",
        "caveats"
    }

    assert set(result.keys()) == expected_keys
