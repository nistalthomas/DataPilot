
import pandas as pd


def calculate_descriptive_statistics(
    dataframe: pd.DataFrame,
    top_n: int = 10
) -> dict:
    """
    Calculate descriptive statistics for a DataFrame.

    Returns:
    - Basic dataset information
    - Numerical summaries
    - Categorical frequency summaries
    - Columns skipped due to missing or non-numeric data
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("The dataset is empty.")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = dataframe.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_summary = {}
    categorical_summary = {}

    all_null_columns = []

    # Calculate numerical statistics.
    for column in numeric_columns:

        if dataframe[column].dropna().empty:
            all_null_columns.append(column)
            continue

        statistics = dataframe[column].describe()

        numeric_summary[column] = {
            key: (
                None if pd.isna(value)
                else round(float(value), 4)
            )
            for key, value in statistics.items()
        }

        numeric_summary[column]["median"] = round(
            float(dataframe[column].median()), 4
        )

    # Calculate categorical frequency summaries.
    for column in categorical_columns:

        if dataframe[column].dropna().empty:
            all_null_columns.append(column)
            continue

        frequencies = dataframe[column].value_counts(
            dropna=False
        ).head(top_n)

        categorical_summary[column] = [
            {
                "value": None if pd.isna(value) else str(value),
                "count": int(count)
            }
            for value, count in frequencies.items()
        ]

    # Identify columns containing only missing values.
    for column in dataframe.columns:
        if dataframe[column].dropna().empty:
            if column not in all_null_columns:
                all_null_columns.append(column)

    # Prepare the final result.
    result = {
        "dataset_summary": {
            "row_count": int(dataframe.shape[0]),
            "column_count": int(dataframe.shape[1]),
            "numeric_column_count": len(numeric_columns),
            "categorical_column_count": len(categorical_columns)
        },
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "all_null_columns": all_null_columns
    }

    return result
