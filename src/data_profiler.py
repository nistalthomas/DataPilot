
import pandas as pd


def profile_dataframe(dataframe: pd.DataFrame) -> dict:
    """
    Generate a comprehensive profile of a Pandas DataFrame.

    Returns dataset dimensions, column information, missing values,
    duplicate counts, unique counts, numerical summaries,
    categorical summaries and data-quality warnings.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if len(dataframe.columns) == 0:
        raise ValueError("The dataset does not contain any columns.")

    row_count, column_count = dataframe.shape

    # Identify numerical and categorical columns.
    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = dataframe.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Record column names and inferred data types.
    columns = [
        {
            "name": column,
            "dtype": str(dataframe[column].dtype)
        }
        for column in dataframe.columns
    ]

    # Calculate missing values for every column.
    missing_by_column = {}

    for column in dataframe.columns:
        missing_count = int(dataframe[column].isna().sum())

        missing_percentage = (
            (missing_count / row_count) * 100
            if row_count > 0
            else 0.0
        )

        missing_by_column[column] = {
            "count": missing_count,
            "percentage": round(missing_percentage, 2)
        }

    # Count duplicate records.
    duplicate_rows = int(dataframe.duplicated().sum())

    # Count distinct values in every column.
    unique_counts = {
        column: int(dataframe[column].nunique())
        for column in dataframe.columns
    }

    # Generate numerical summaries.
    numeric_summary = {}

    for column in numeric_columns:
        numeric_summary[column] = {
            key: (
                None if pd.isna(value) else round(float(value), 4)
            )
            for key, value in dataframe[column].describe().items()
        }

    # Generate categorical frequency summaries.
    categorical_summary = {}

    for column in categorical_columns:
        frequencies = dataframe[column].value_counts(
            dropna=True
        ).head(5)

        categorical_summary[column] = {
            str(value): int(count)
            for value, count in frequencies.items()
        }

    # Identify potential data-quality issues.
    warnings = []

    for column in dataframe.columns:

        if unique_counts[column] <= 1:
            warnings.append(
                f"Column '{column}' contains only one unique value."
            )

        missing_percentage = missing_by_column[column]["percentage"]

        if missing_percentage >= 50:
            warnings.append(
                f"Column '{column}' has "
                f"{missing_percentage}% missing values."
            )

    if duplicate_rows > 0:
        warnings.append(
            f"The dataset contains {duplicate_rows} duplicate rows."
        )

    # Combine all profiling results.
    profile = {
        "row_count": row_count,
        "column_count": column_count,
        "columns": columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_by_column": missing_by_column,
        "duplicate_rows": duplicate_rows,
        "unique_counts": unique_counts,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "warnings": warnings
    }

    return profile
