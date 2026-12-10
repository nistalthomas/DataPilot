
import pandas as pd


SUPPORTED_METHODS = {"iqr", "zscore"}


def detect_outliers(
    dataframe: pd.DataFrame,
    column: str,
    method: str = "iqr",
    threshold: float = None
) -> dict:
    """
    Detect outliers using IQR or Z-score.

    Returns:
    - Detection method
    - Column analyzed
    - Number of outliers
    - Outlier indices
    - Outlier values
    - Lower and upper boundaries
    """

    # Validate input
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(dataframe[column]):
        raise ValueError("Outlier detection requires a numerical column.")

    if method not in SUPPORTED_METHODS:
        raise ValueError("Unsupported method. Choose 'iqr' or 'zscore'.")

    # Remove missing values for calculation
    values = dataframe[column].dropna()

    if len(values) < 2:
        raise ValueError(
            "At least two non-missing values are required."
        )

    # Set default thresholds
    if threshold is None:
        threshold = 1.5 if method == "iqr" else 3.0

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or threshold <= 0
    ):
        raise ValueError("Threshold must be a positive number.")

    # IQR method
    if method == "iqr":

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr

        outlier_mask = (
            (dataframe[column] < lower_bound)
            | (dataframe[column] > upper_bound)
        )

    # Z-score method
    else:

        mean = values.mean()
        standard_deviation = values.std(ddof=0)

        if standard_deviation == 0:
            raise ValueError(
                "Z-score cannot be calculated for a constant column."
            )

        z_scores = (
            (dataframe[column] - mean) / standard_deviation
        )

        outlier_mask = z_scores.abs() > threshold

        lower_bound = mean - threshold * standard_deviation
        upper_bound = mean + threshold * standard_deviation

    # Exclude missing values from outlier results
    outlier_mask = outlier_mask.fillna(False)

    outlier_indices = dataframe.index[outlier_mask].tolist()
    outlier_values = dataframe.loc[
        outlier_mask, column
    ].tolist()

    return {
        "method": method,
        "column": column,
        "threshold": threshold,
        "outlier_count": len(outlier_values),
        "outlier_indices": outlier_indices,
        "outlier_values": outlier_values,
        "lower_bound": round(float(lower_bound), 4),
        "upper_bound": round(float(upper_bound), 4)
    }
