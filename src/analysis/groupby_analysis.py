
import pandas as pd


ALLOWED_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "count",
    "min",
    "max"
}


def groupby_analysis(
    dataframe: pd.DataFrame,
    group_column: str,
    value_column: str,
    aggregation: str = "sum"
) -> pd.DataFrame:
    """
    Group a dataset by a selected column and aggregate another column.

    Supported aggregations:
    sum, mean, median, count, min and max.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if group_column not in dataframe.columns:
        raise ValueError(
            f"Grouping column '{group_column}' does not exist."
        )

    if value_column not in dataframe.columns:
        raise ValueError(
            f"Value column '{value_column}' does not exist."
        )

    if aggregation not in ALLOWED_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation. Choose from: "
            f"{', '.join(sorted(ALLOWED_AGGREGATIONS))}."
        )

    if aggregation in {"sum", "mean", "median"}:
        if not pd.api.types.is_numeric_dtype(dataframe[value_column]):
            raise ValueError(
                f"Aggregation '{aggregation}' requires a numeric column."
            )

    result = (
        dataframe
        .groupby(group_column, dropna=False)[value_column]
        .agg(aggregation)
        .reset_index()
    )

    result.columns = [group_column, f"{aggregation}_{value_column}"]

    return result.sort_values(
        by=result.columns[1],
        ascending=False
    ).reset_index(drop=True)


def top_n_analysis(
    dataframe: pd.DataFrame,
    column: str,
    n: int = 5,
    metric_column: str = None,
    aggregation: str = "sum"
) -> pd.DataFrame:
    """
    Return the top N categories or records.

    If metric_column is provided, aggregate that column by category.
    Otherwise, rank categories by their frequency.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")

    if metric_column is None:
        result = (
            dataframe[column]
            .value_counts(dropna=False)
            .head(n)
            .rename_axis(column)
            .reset_index(name="Count")
        )

        return result

    return groupby_analysis(
        dataframe=dataframe,
        group_column=column,
        value_column=metric_column,
        aggregation=aggregation
    ).head(n).reset_index(drop=True)
