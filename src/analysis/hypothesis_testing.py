
import numpy as np
import pandas as pd

from scipy import stats


SUPPORTED_TESTS = {
    "t_test",
    "chi_square",
    "anova"
}


def perform_hypothesis_test(
    dataframe: pd.DataFrame,
    test_type: str,
    target: str,
    group_column: str = None,
    feature_column: str = None,
    alpha: float = 0.05
) -> dict:
    """
    Perform an independent Welch's t-test, Chi-square test,
    or one-way ANOVA.

    Parameters:
    - dataframe: Input dataset.
    - test_type: t_test, chi_square or anova.
    - target: Numerical or categorical target column.
    - group_column: Categorical grouping column for t-test and ANOVA.
    - feature_column: Second categorical column for Chi-square.
    - alpha: Significance level.

    Returns:
    - Test statistic
    - P-value
    - Significance decision
    - Interpretation
    - Sample information
    - Statistical caveats
    """

    # Validate the dataset
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if test_type not in SUPPORTED_TESTS:
        raise ValueError(
            "Unsupported test. Choose t_test, chi_square or anova."
        )

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not 0 < alpha < 1
    ):
        raise ValueError("Alpha must be a number between 0 and 1.")

    if target not in dataframe.columns:
        raise ValueError(f"Target column '{target}' does not exist.")

    # Perform the selected test
    if test_type == "t_test":

        if group_column is None:
            raise ValueError("A group_column is required for a t-test.")

        if group_column not in dataframe.columns:
            raise ValueError(
                f"Group column '{group_column}' does not exist."
            )

        if target == group_column:
            raise ValueError("Target and group columns must be different.")

        if not pd.api.types.is_numeric_dtype(dataframe[target]):
            raise ValueError("The t-test target must be numerical.")

        if pd.api.types.is_numeric_dtype(dataframe[group_column]):
            raise ValueError("The t-test group column must be categorical.")

        clean_data = dataframe[[target, group_column]].dropna()

        groups = list(clean_data[group_column].unique())

        if len(groups) != 2:
            raise ValueError(
                "A t-test requires exactly two independent groups."
            )

        group_1 = clean_data.loc[
            clean_data[group_column] == groups[0], target
        ].to_numpy(dtype=float)

        group_2 = clean_data.loc[
            clean_data[group_column] == groups[1], target
        ].to_numpy(dtype=float)

        if len(group_1) < 2 or len(group_2) < 2:
            raise ValueError(
                "Each group must contain at least two observations."
            )

        if not np.isfinite(group_1).all() or not np.isfinite(group_2).all():
            raise ValueError("The target contains infinite values.")

        if np.var(group_1) == 0 and np.var(group_2) == 0:
            raise ValueError(
                "Both groups have zero variance. The t-test is undefined."
            )

        test_result = stats.ttest_ind(
            group_1,
            group_2,
            equal_var=False
        )

        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        sample_information = {
            "groups": {
                str(groups[0]): len(group_1),
                str(groups[1]): len(group_2)
            },
            "group_means": {
                str(groups[0]): float(np.mean(group_1)),
                str(groups[1]): float(np.mean(group_2))
            }
        }

        caveats = [
            "Welch's independent t-test compares the means of two independent groups.",
            "Observations should be independent.",
            "The test assumes approximately normal data within each group, especially for small samples.",
            "Welch's test does not require equal group variances."
        ]

    elif test_type == "chi_square":

        if feature_column is None:
            raise ValueError(
                "A feature_column is required for the Chi-square test."
            )

        if feature_column not in dataframe.columns:
            raise ValueError(
                f"Feature column '{feature_column}' does not exist."
            )

        if target == feature_column:
            raise ValueError("Target and feature columns must be different.")

        if (
            pd.api.types.is_numeric_dtype(dataframe[target])
            or pd.api.types.is_numeric_dtype(dataframe[feature_column])
        ):
            raise ValueError(
                "Both Chi-square columns must be categorical."
            )

        clean_data = dataframe[[target, feature_column]].dropna()

        contingency_table = pd.crosstab(
            clean_data[target],
            clean_data[feature_column]
        )

        if (
            contingency_table.shape[0] < 2
            or contingency_table.shape[1] < 2
        ):
            raise ValueError(
                "Both categorical columns must have at least two categories."
            )

        test_result = stats.chi2_contingency(
            contingency_table,
            correction=False
        )

        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        expected_frequencies = test_result.expected_freq

        low_expected_count = int(
            np.sum(expected_frequencies < 5)
        )

        sample_information = {
            "sample_size": int(contingency_table.values.sum()),
            "contingency_table": contingency_table.to_dict(),
            "degrees_of_freedom": int(test_result.dof),
            "cells_with_expected_count_below_5": low_expected_count
        }

        caveats = [
            "The Chi-square test examines whether two categorical variables are associated.",
            "Observations should be independent.",
            "Expected cell frequencies should generally be sufficiently large.",
            "A significant result indicates association, not causation."
        ]

        if low_expected_count > 0:
            caveats.append(
                "Some expected cell frequencies are below 5. "
                "The Chi-square approximation may be unreliable."
            )

    else:  # ANOVA

        if group_column is None:
            raise ValueError("A group_column is required for ANOVA.")

        if group_column not in dataframe.columns:
            raise ValueError(
                f"Group column '{group_column}' does not exist."
            )

        if target == group_column:
            raise ValueError("Target and group columns must be different.")

        if not pd.api.types.is_numeric_dtype(dataframe[target]):
            raise ValueError("The ANOVA target must be numerical.")

        if pd.api.types.is_numeric_dtype(dataframe[group_column]):
            raise ValueError("The ANOVA group column must be categorical.")

        clean_data = dataframe[[target, group_column]].dropna()

        groups = list(clean_data[group_column].unique())

        if len(groups) < 3:
            raise ValueError(
                "One-way ANOVA requires at least three independent groups."
            )

        group_samples = []

        for group in groups:
            sample = clean_data.loc[
                clean_data[group_column] == group, target
            ].to_numpy(dtype=float)

            if len(sample) < 2:
                raise ValueError(
                    f"Group '{group}' must contain at least two observations."
                )

            if not np.isfinite(sample).all():
                raise ValueError("The target contains infinite values.")

            group_samples.append(sample)

        if all(np.var(sample) == 0 for sample in group_samples):
            raise ValueError(
                "All groups have zero variance. ANOVA is undefined."
            )

        test_result = stats.f_oneway(*group_samples)

        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        sample_information = {
            "groups": {
                str(group): len(sample)
                for group, sample in zip(groups, group_samples)
            },
            "group_means": {
                str(group): float(np.mean(sample))
                for group, sample in zip(groups, group_samples)
            }
        }

        caveats = [
            "One-way ANOVA compares the means of three or more independent groups.",
            "Observations should be independent.",
            "The data should be approximately normal within each group.",
            "Classical one-way ANOVA assumes equal population variances.",
            "A significant result indicates that at least one group mean differs; it does not identify which groups differ."
        ]

    # Determine statistical significance
    is_significant = p_value < alpha

    if is_significant:
        interpretation = (
            "Reject the null hypothesis. "
            "The result is statistically significant."
        )
    else:
        interpretation = (
            "Fail to reject the null hypothesis. "
            "There is insufficient evidence of a statistically significant result."
        )

    return {
        "test_type": test_type,
        "target": target,
        "statistic": round(statistic, 6),
        "p_value": round(p_value, 8),
        "alpha": alpha,
        "is_significant": is_significant,
        "interpretation": interpretation,
        "sample_information": sample_information,
        "caveats": caveats
    }
