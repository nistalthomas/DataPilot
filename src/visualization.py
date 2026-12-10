
import pandas as pd
import plotly.express as px


def create_histogram(
    dataframe: pd.DataFrame,
    column: str
):
    """Create a histogram for a numerical column."""

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(dataframe[column]):
        raise ValueError("Histogram requires a numerical column.")

    if dataframe[column].dropna().empty:
        raise ValueError("The selected column has no valid values.")

    return px.histogram(
        dataframe,
        x=column,
        title=f"Distribution of {column}",
        labels={column: column},
        template="plotly_white"
    )


def create_bar_chart(
    dataframe: pd.DataFrame,
    column: str
):
    """Create a bar chart showing category frequencies."""

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    counts = dataframe[column].value_counts().reset_index()

    counts.columns = [column, "Count"]

    if counts.empty:
        raise ValueError("The selected column has no valid values.")

    return px.bar(
        counts,
        x=column,
        y="Count",
        title=f"Distribution of {column}",
        template="plotly_white"
    )


def create_correlation_heatmap(
    dataframe: pd.DataFrame
):
    """Create a correlation heatmap for numerical columns."""

    numeric_dataframe = dataframe.select_dtypes(
        include="number"
    )

    if numeric_dataframe.shape[1] < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation_matrix = numeric_dataframe.corr()

    return px.imshow(
        correlation_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap",
        template="plotly_white"
    )


def create_box_plot(
    dataframe: pd.DataFrame,
    column: str
):
    """Create a box plot for a numerical column."""

    if column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(dataframe[column]):
        raise ValueError("Box plot requires a numerical column.")

    if dataframe[column].dropna().empty:
        raise ValueError("The selected column has no valid values.")

    return px.box(
        dataframe,
        y=column,
        title=f"Box Plot of {column}",
        template="plotly_white"
    )


def create_missing_values_chart(
    dataframe: pd.DataFrame
):
    """Create a bar chart showing missing values per column."""

    missing_counts = dataframe.isna().sum()

    missing_dataframe = missing_counts.reset_index()

    missing_dataframe.columns = ["Column", "Missing Values"]

    missing_dataframe = missing_dataframe[
        missing_dataframe["Missing Values"] > 0
    ]

    if missing_dataframe.empty:
        raise ValueError("The dataset contains no missing values.")

    return px.bar(
        missing_dataframe,
        x="Column",
        y="Missing Values",
        title="Missing Values by Column",
        template="plotly_white"
    )


def create_line_chart(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str
):
    """Create a line chart using selected X and Y columns."""

    if x_column not in dataframe.columns:
        raise ValueError(f"Column '{x_column}' does not exist.")

    if y_column not in dataframe.columns:
        raise ValueError(f"Column '{y_column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(dataframe[y_column]):
        raise ValueError("The Y-axis column must be numerical.")

    if dataframe[x_column].isna().all():
        raise ValueError("The X-axis column has no valid values.")

    if dataframe[y_column].isna().all():
        raise ValueError("The Y-axis column has no valid values.")

    chart_dataframe = dataframe[[x_column, y_column]].dropna()

    if chart_dataframe.empty:
        raise ValueError("No valid data is available for the line chart.")

    return px.line(
        chart_dataframe,
        x=x_column,
        y=y_column,
        title=f"{y_column} vs {x_column}",
        template="plotly_white"
    )
