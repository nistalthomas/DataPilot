
import pandas as pd


SUPPORTED_METHODS = {"pearson", "spearman"}


def calculate_correlation(
    dataframe: pd.DataFrame,
    method: str = "pearson",
    columns: list = None
) -> dict:
    """
    Calculate Pearson or Spearman correlation.

    Returns:
    - Correlation matrix
    - Strongest positive correlation
    - Strongest negative correlation
    - Selected correlation method
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if method not in SUPPORTED_METHODS:
        raise ValueError(
            "Unsupported method. Choose Pearson or Spearman."
        )

    # Select numerical columns.
    if columns is not None:
        if not isinstance(columns, list) or len(columns) < 2:
            raise ValueError(
                "Select at least two numerical columns."
            )

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column selections are not allowed.")

        missing_columns = [
            column for column in columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Columns do not exist: {missing_columns}"
            )

        non_numeric_columns = [
            column for column in columns
            if not pd.api.types.is_numeric_dtype(dataframe[column])
        ]

        if non_numeric_columns:
            raise ValueError(
                f"These columns are not numerical: {non_numeric_columns}"
            )

        numeric_dataframe = dataframe[columns].copy()

    else:
        numeric_dataframe = dataframe.select_dtypes(
            include="number"
        ).copy()

    if numeric_dataframe.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    # Remove columns with no valid values.
    numeric_dataframe = numeric_dataframe.dropna(axis=1, how="all")

    if numeric_dataframe.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns with valid values are required."
        )

    # Remove constant columns because their correlation is undefined.
    non_constant_columns = [
        column for column in numeric_dataframe.columns
        if numeric_dataframe[column].nunique(dropna=True) > 1
    ]

    numeric_dataframe = numeric_dataframe[non_constant_columns]

    if numeric_dataframe.shape[1] < 2:
        raise ValueError(
            "At least two non-constant numerical columns are required."
        )

    # Calculate the correlation matrix.
    correlation_matrix = numeric_dataframe.corr(
        method=method
    )

    # Extract unique variable pairs.
    correlation_pairs = []

    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):

            column_1 = correlation_matrix.columns[i]
            column_2 = correlation_matrix.columns[j]

            correlation_value = correlation_matrix.iloc[i, j]

            if pd.isna(correlation_value):
                continue

            correlation_pairs.append({
                "column_1": column_1,
                "column_2": column_2,
                "correlation": round(float(correlation_value), 4)
            })

    # Sort correlations from strongest to weakest by absolute value.
    correlation_pairs.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    strongest_positive = [
        pair for pair in correlation_pairs
        if pair["correlation"] > 0
    ]

    strongest_negative = [
        pair for pair in correlation_pairs
        if pair["correlation"] < 0
    ]

    # Prepare the final result.
    result = {
        "method": method,
        "correlation_matrix": correlation_matrix.round(4).to_dict(),
        "correlation_pairs": correlation_pairs,
        "strongest_positive": (
            strongest_positive[0]
            if strongest_positive else None
        ),
        "strongest_negative": (
            strongest_negative[0]
            if strongest_negative else None
        ),
        "columns_analyzed": numeric_dataframe.columns.tolist()
    }

    return result
