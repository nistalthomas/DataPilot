
import pandas as pd


def remove_missing_rows(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with rows containing missing values removed."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    return dataframe.dropna().copy()


def fill_missing_values(
    dataframe: pd.DataFrame,
    column: str,
    method: str
) -> pd.DataFrame:
    """
    Fill missing values in a selected column.

    Supported methods:
    - mean
    - median
    - mode
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not dataframe[column].isna().any():
        return dataframe.copy()

    cleaned_dataframe = dataframe.copy()

    if method == "mean":
        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            raise ValueError("Mean can only be used with numeric columns.")

        fill_value = dataframe[column].mean()

    elif method == "median":
        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            raise ValueError("Median can only be used with numeric columns.")

        fill_value = dataframe[column].median()

    elif method == "mode":
        modes = dataframe[column].mode(dropna=True)

        if modes.empty:
            raise ValueError(
                "Cannot calculate mode because the column has no valid values."
            )

        fill_value = modes.iloc[0]

    else:
        raise ValueError(
            "Unsupported method. Choose mean, median or mode."
        )

    cleaned_dataframe[column] = cleaned_dataframe[column].fillna(
        fill_value
    )

    return cleaned_dataframe


def remove_duplicate_rows(
    dataframe: pd.DataFrame
) -> pd.DataFrame:
    """Return a copy with duplicate rows removed."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    return dataframe.drop_duplicates().copy()
