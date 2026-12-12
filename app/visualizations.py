
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.visualization import (
    create_histogram,
    create_bar_chart,
    create_correlation_heatmap,
    create_box_plot,
    create_missing_values_chart,
    create_line_chart,
)


def apply_dark_chart_theme(figure):
    """
    Apply DataPilot's dark theme to a Plotly figure.
    """

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(
            color="#F1F5F9",
            family="Arial, sans-serif",
        ),
        title=dict(
            font=dict(
                size=20,
                color="#F8FAFC",
            )
        ),
        margin=dict(
            l=40,
            r=30,
            t=70,
            b=40,
        ),
    )

    figure.update_xaxes(
        gridcolor="#263449",
        zerolinecolor="#334155",
    )

    figure.update_yaxes(
        gridcolor="#263449",
        zerolinecolor="#334155",
    )

    return figure


def render_chart_description(chart_type):
    """
    Display a short explanation of the selected chart.
    """

    descriptions = {
        "Histogram": (
            "Visualize the distribution of a numerical variable. "
            "Useful for understanding spread, concentration and skewness."
        ),
        "Bar Chart": (
            "Compare the frequency of different categories in a column."
        ),
        "Correlation Heatmap": (
            "Explore relationships between numerical variables. "
            "Values closer to +1 or -1 indicate stronger correlations."
        ),
        "Box Plot": (
            "Understand the median, quartiles, spread and potential "
            "outliers in a numerical variable."
        ),
        "Missing Values Chart": (
            "Identify which columns contain missing values and "
            "compare their missing-value counts."
        ),
        "Line Chart": (
            "Visualize how a numerical variable changes across "
            "another variable."
        ),
    }

    st.caption(descriptions[chart_type])


def render_visualizations():
    """
    Render DataPilot's interactive visualization workspace.
    """

    st.title("Data Visualizations")

    st.caption(
        "Explore your dataset using interactive charts "
        "and visual analytics."
    )

    # --------------------------------------------------
    # CHECK DATASET AVAILABILITY
    # --------------------------------------------------

    original_df = st.session_state.get("dataframe")

    if original_df is None:
        st.info(
            "Please upload a CSV dataset from the Overview page "
            "before creating visualizations."
        )
        return

    # Use the cleaned working dataset when available.
    dataframe = st.session_state.get(
        "working_dataframe",
        original_df
    )

    dataset_name = st.session_state.get(
        "dataset_name",
        "Uploaded dataset"
    )

    st.markdown(f"**Dataset:** {dataset_name}")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Total Rows", f"{len(dataframe):,}")
    metric2.metric("Total Columns", f"{len(dataframe.columns):,}")

    metric3.metric(
        "Numeric Columns",
        f"{len(dataframe.select_dtypes(include='number').columns):,}"
    )

    st.divider()

    # --------------------------------------------------
    # CHART SELECTION
    # --------------------------------------------------

    st.subheader("Chart Configuration")

    chart_types = [
        "Histogram",
        "Bar Chart",
        "Correlation Heatmap",
        "Box Plot",
        "Missing Values Chart",
        "Line Chart",
    ]

    selected_chart = st.selectbox(
        "Choose a visualization",
        chart_types,
        key="visualization_chart_type",
    )

    render_chart_description(selected_chart)

    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = dataframe.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # --------------------------------------------------
    # CHART-SPECIFIC CONFIGURATION
    # --------------------------------------------------

    selected_column = None
    x_column = None
    y_column = None

    if selected_chart == "Histogram":

        if not numeric_columns:
            st.warning(
                "This dataset does not contain numerical columns."
            )
            return

        selected_column = st.selectbox(
            "Select numerical column",
            numeric_columns,
            key="histogram_column",
        )

    elif selected_chart == "Bar Chart":

        available_columns = [
            column
            for column in dataframe.columns
            if dataframe[column].notna().any()
        ]

        if not available_columns:
            st.warning("No columns contain valid values.")
            return

        selected_column = st.selectbox(
            "Select categorical column",
            available_columns,
            key="bar_chart_column",
        )

    elif selected_chart == "Correlation Heatmap":

        if len(numeric_columns) < 2:
            st.warning(
                "At least two numerical columns are required "
                "to create a correlation heatmap."
            )
            return

        st.info(
            "The heatmap automatically uses all numerical columns."
        )

    elif selected_chart == "Box Plot":

        if not numeric_columns:
            st.warning(
                "This dataset does not contain numerical columns."
            )
            return

        selected_column = st.selectbox(
            "Select numerical column",
            numeric_columns,
            key="box_plot_column",
        )

    elif selected_chart == "Missing Values Chart":

        if not dataframe.isna().any().any():
            st.info(
                "Your current dataset has no missing values. "
                "No missing-value chart is available."
            )
            return

        st.info(
            "The chart automatically identifies missing values "
            "across all columns."
        )

    elif selected_chart == "Line Chart":

        if not numeric_columns:
            st.warning(
                "A line chart requires at least one numerical "
                "column for the Y-axis."
            )
            return

        x_column = st.selectbox(
            "Select X-axis column",
            dataframe.columns.tolist(),
            key="line_chart_x",
        )

        y_column = st.selectbox(
            "Select Y-axis numerical column",
            numeric_columns,
            key="line_chart_y",
        )

    st.divider()

    # --------------------------------------------------
    # GENERATE CHART
    # --------------------------------------------------

    if st.button(
        "Generate Chart",
        use_container_width=True,
        type="primary",
    ):

        try:

            with st.spinner("Generating visualization..."):

                if selected_chart == "Histogram":

                    figure = create_histogram(
                        dataframe,
                        selected_column,
                    )

                elif selected_chart == "Bar Chart":

                    figure = create_bar_chart(
                        dataframe,
                        selected_column,
                    )

                elif selected_chart == "Correlation Heatmap":

                    figure = create_correlation_heatmap(
                        dataframe,
                    )

                elif selected_chart == "Box Plot":

                    figure = create_box_plot(
                        dataframe,
                        selected_column,
                    )

                elif selected_chart == "Missing Values Chart":

                    figure = create_missing_values_chart(
                        dataframe,
                    )

                elif selected_chart == "Line Chart":

                    figure = create_line_chart(
                        dataframe,
                        x_column,
                        y_column,
                    )

                figure = apply_dark_chart_theme(figure)

                st.session_state["generated_chart"] = figure
                st.session_state["generated_chart_type"] = selected_chart

        except (ValueError, TypeError) as error:

            st.error(f"Unable to generate chart: {error}")

        except Exception as error:

            st.error(
                f"An unexpected visualization error occurred: {error}"
            )

    # --------------------------------------------------
    # DISPLAY GENERATED CHART
    # --------------------------------------------------

    generated_chart = st.session_state.get("generated_chart")
    generated_chart_type = st.session_state.get(
        "generated_chart_type"
    )

    if generated_chart is not None:

        st.divider()

        st.subheader("Visualization Result")

        st.plotly_chart(
            generated_chart,
            use_container_width=True,
            key="generated_plotly_chart",
        )

        st.caption(
            f"Chart type: {generated_chart_type}"
        )

        if st.button("Clear Generated Chart"):
            st.session_state.pop("generated_chart", None)
            st.session_state.pop("generated_chart_type", None)
            st.rerun()
