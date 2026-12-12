
import streamlit as st
import pandas as pd

from src.analysis.descriptive_stats import (
    calculate_descriptive_statistics,
)

from src.analysis.groupby_analysis import (
    groupby_analysis,
    top_n_analysis,
)

from src.analysis.correlation import (
    calculate_correlation,
)

from src.analysis.outlier_detection import (
    detect_outliers,
)

from src.analysis.hypothesis_testing import (
    perform_hypothesis_test,
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def get_analysis_dataframe():
    """
    Return the working dataset if available.
    Otherwise, return the original uploaded dataset.
    """

    working_df = st.session_state.get("working_dataframe")
    original_df = st.session_state.get("dataframe")

    if isinstance(working_df, pd.DataFrame):
        return working_df

    return original_df


def get_numeric_columns(dataframe):
    """Return numerical columns."""

    return dataframe.select_dtypes(
        include="number"
    ).columns.tolist()


def get_categorical_columns(dataframe):
    """Return non-numerical columns."""

    return dataframe.select_dtypes(
        exclude="number"
    ).columns.tolist()


def display_analysis_error(error):
    """Display a user-friendly analysis error."""

    st.error(f"Unable to perform analysis: {error}")


# ==================================================
# 1. DESCRIPTIVE STATISTICS
# ==================================================

def render_descriptive_statistics(dataframe):

    st.subheader("Descriptive Statistics")

    st.caption(
        "Understand the distribution and characteristics "
        "of your dataset."
    )

    top_n = st.number_input(
        "Number of frequent categorical values to display",
        min_value=1,
        max_value=50,
        value=10,
        step=1,
        key="descriptive_top_n",
    )

    if st.button(
        "Calculate Descriptive Statistics",
        type="primary",
        key="calculate_descriptive",
    ):

        try:

            with st.spinner("Calculating statistics..."):

                result = calculate_descriptive_statistics(
                    dataframe,
                    top_n=int(top_n),
                )

                st.session_state["descriptive_result"] = result

        except (ValueError, TypeError) as error:
            display_analysis_error(error)

    result = st.session_state.get("descriptive_result")

    if result is None:
        st.info(
            "Click Calculate Descriptive Statistics to "
            "analyse your dataset."
        )
        return

    summary = result["dataset_summary"]

    st.divider()
    st.markdown("### Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", f'{summary["row_count"]:,}')
    col2.metric("Columns", f'{summary["column_count"]:,}')
    col3.metric(
        "Numerical Columns",
        summary["numeric_column_count"],
    )
    col4.metric(
        "Categorical Columns",
        summary["categorical_column_count"],
    )

    # Numerical statistics

    st.divider()
    st.markdown("### Numerical Statistics")

    numeric_summary = result["numeric_summary"]

    if numeric_summary:

        numeric_df = pd.DataFrame(
            numeric_summary
        ).T

        numeric_df.index.name = "Column"

        st.dataframe(
            numeric_df,
            use_container_width=True,
        )

    else:

        st.info("No numerical columns are available.")

    # Categorical statistics

    st.divider()
    st.markdown("### Categorical Statistics")

    categorical_summary = result["categorical_summary"]

    if categorical_summary:

        for column, frequencies in categorical_summary.items():

            with st.expander(
                f"Frequency distribution: {column}"
            ):

                frequency_df = pd.DataFrame(frequencies)

                st.dataframe(
                    frequency_df,
                    use_container_width=True,
                    hide_index=True,
                )

    else:

        st.info("No categorical columns are available.")

    # All-null columns

    if result["all_null_columns"]:

        st.warning(
            "Columns containing only missing values: "
            + ", ".join(result["all_null_columns"])
        )


# ==================================================
# 2. GROUP-BY AND TOP-N ANALYSIS
# ==================================================

def render_groupby_analysis(dataframe):

    st.subheader("Group-by and Top-N Analysis")

    st.caption(
        "Aggregate numerical data by categories "
        "or identify the most frequent values."
    )

    all_columns = dataframe.columns.tolist()
    numeric_columns = get_numeric_columns(dataframe)

    mode = st.radio(
        "Choose analysis type",
        [
            "Group-by Analysis",
            "Top-N Analysis",
        ],
        horizontal=True,
        key="groupby_mode",
    )

    if mode == "Group-by Analysis":

        st.markdown("### Group-by Configuration")

        group_column = st.selectbox(
            "Group records by",
            all_columns,
            key="groupby_group_column",
        )

        aggregation = st.selectbox(
            "Aggregation method",
            ["sum", "mean", "median", "count", "min", "max"],
            key="groupby_aggregation",
        )

        if aggregation in {"sum", "mean", "median"}:

            value_options = numeric_columns

        else:

            value_options = all_columns

        if not value_options:

            st.warning(
                "No suitable columns are available "
                "for the selected aggregation."
            )
            return

        value_column = st.selectbox(
            "Column to aggregate",
            value_options,
            key="groupby_value_column",
        )

        if st.button(
            "Run Group-by Analysis",
            type="primary",
            key="run_groupby",
        ):

            try:

                with st.spinner("Performing group-by analysis..."):

                    result = groupby_analysis(
                        dataframe=dataframe,
                        group_column=group_column,
                        value_column=value_column,
                        aggregation=aggregation,
                    )

                    st.session_state["groupby_result"] = result

            except (ValueError, TypeError) as error:
                display_analysis_error(error)

        result = st.session_state.get("groupby_result")

        if result is not None:

            st.divider()
            st.markdown("### Group-by Results")

            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Group-by Results",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="groupby_results.csv",
                mime="text/csv",
                key="download_groupby",
            )

    else:

        st.markdown("### Top-N Configuration")

        category_column = st.selectbox(
            "Select category column",
            all_columns,
            key="topn_category_column",
        )

        analysis_mode = st.radio(
            "Rank categories by",
            [
                "Frequency",
                "Aggregated metric",
            ],
            horizontal=True,
            key="topn_analysis_mode",
        )

        n = st.number_input(
            "Number of results (N)",
            min_value=1,
            max_value=100,
            value=5,
            step=1,
            key="topn_n",
        )

        metric_column = None
        aggregation = "sum"

        if analysis_mode == "Aggregated metric":

            if not numeric_columns:

                st.warning(
                    "No numerical columns are available."
                )
                return

            metric_column = st.selectbox(
                "Select numerical metric",
                numeric_columns,
                key="topn_metric_column",
            )

            aggregation = st.selectbox(
                "Aggregation method",
                ["sum", "mean", "median", "count", "min", "max"],
                key="topn_aggregation",
            )

        if st.button(
            "Run Top-N Analysis",
            type="primary",
            key="run_topn",
        ):

            try:

                with st.spinner("Finding top results..."):

                    result = top_n_analysis(
                        dataframe=dataframe,
                        column=category_column,
                        n=int(n),
                        metric_column=metric_column,
                        aggregation=aggregation,
                    )

                    st.session_state["topn_result"] = result

            except (ValueError, TypeError) as error:
                display_analysis_error(error)

        result = st.session_state.get("topn_result")

        if result is not None:

            st.divider()
            st.markdown("### Top-N Results")

            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Top-N Results",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="top_n_results.csv",
                mime="text/csv",
                key="download_topn",
            )


# ==================================================
# 3. CORRELATION ANALYSIS
# ==================================================

def render_correlation_analysis(dataframe):

    st.subheader("Correlation Analysis")

    st.caption(
        "Measure relationships between numerical variables "
        "using Pearson or Spearman correlation."
    )

    numeric_columns = get_numeric_columns(dataframe)

    if len(numeric_columns) < 2:

        st.warning(
            "At least two numerical columns are required."
        )
        return

    method = st.selectbox(
        "Correlation method",
        ["pearson", "spearman"],
        format_func=lambda value: value.capitalize(),
        key="correlation_method",
    )

    selected_columns = st.multiselect(
        "Select numerical columns",
        numeric_columns,
        default=numeric_columns,
        key="correlation_columns",
    )

    st.caption(
        "Identifier columns should generally be excluded "
        "unless they have meaningful numerical values."
    )

    if st.button(
        "Calculate Correlation",
        type="primary",
        key="run_correlation",
    ):

        try:

            with st.spinner("Calculating correlations..."):

                result = calculate_correlation(
                    dataframe=dataframe,
                    method=method,
                    columns=selected_columns,
                )

                st.session_state["correlation_result"] = result

        except (ValueError, TypeError) as error:
            display_analysis_error(error)

    result = st.session_state.get("correlation_result")

    if result is None:
        return

    st.divider()
    st.markdown("### Correlation Matrix")

    matrix = pd.DataFrame(
        result["correlation_matrix"]
    )

    st.dataframe(
        matrix.style.format("{:.4f}"),
        use_container_width=True,
    )

    st.markdown("### Strongest Relationships")

    positive = result["strongest_positive"]
    negative = result["strongest_negative"]

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Strongest Positive Correlation**")

        if positive:

            st.metric(
                f'{positive["column_1"]} vs {positive["column_2"]}',
                positive["correlation"],
            )

        else:

            st.info("No positive correlation pairs found.")

    with col2:

        st.markdown("**Strongest Negative Correlation**")

        if negative:

            st.metric(
                f'{negative["column_1"]} vs {negative["column_2"]}',
                negative["correlation"],
            )

        else:

            st.info("No negative correlation pairs found.")

    st.markdown("### All Correlation Pairs")

    pairs = result["correlation_pairs"]

    if pairs:

        pairs_df = pd.DataFrame(pairs)

        st.dataframe(
            pairs_df,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("No valid correlation pairs were found.")


# ==================================================
# 4. OUTLIER DETECTION
# ==================================================

def render_outlier_detection(dataframe):

    st.subheader("Outlier Detection")

    st.caption(
        "Identify unusually low or high numerical observations "
        "using IQR or Z-score."
    )

    numeric_columns = get_numeric_columns(dataframe)

    if not numeric_columns:

        st.warning(
            "No numerical columns are available for outlier detection."
        )
        return

    column = st.selectbox(
        "Select numerical column",
        numeric_columns,
        key="outlier_column",
    )

    method = st.selectbox(
        "Detection method",
        ["iqr", "zscore"],
        format_func=lambda value: (
            "Interquartile Range (IQR)"
            if value == "iqr"
            else "Z-score"
        ),
        key="outlier_method",
    )

    default_threshold = 1.5 if method == "iqr" else 3.0

    threshold = st.number_input(
        "Detection threshold",
        min_value=0.1,
        max_value=10.0,
        value=default_threshold,
        step=0.1,
        key=f"outlier_threshold_{method}",
    )

    if st.button(
        "Detect Outliers",
        type="primary",
        key="run_outliers",
    ):

        try:

            with st.spinner("Detecting outliers..."):

                result = detect_outliers(
                    dataframe=dataframe,
                    column=column,
                    method=method,
                    threshold=float(threshold),
                )

                st.session_state["outlier_result"] = result

        except (ValueError, TypeError) as error:
            display_analysis_error(error)

    result = st.session_state.get("outlier_result")

    if result is None:
        return

    st.divider()
    st.markdown("### Detection Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Outliers Detected",
        result["outlier_count"],
    )

    col2.metric(
        "Lower Boundary",
        f'{result["lower_bound"]:,.4f}',
    )

    col3.metric(
        "Upper Boundary",
        f'{result["upper_bound"]:,.4f}',
    )

    st.write(f'**Method:** {result["method"].upper()}')
    st.write(f'**Column:** {result["column"]}')
    st.write(f'**Threshold:** {result["threshold"]}')

    if result["outlier_count"] > 0:

        outlier_df = pd.DataFrame({
            "Row Index": result["outlier_indices"],
            "Outlier Value": result["outlier_values"],
        })

        st.markdown("### Identified Outliers")

        st.dataframe(
            outlier_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Outlier Results",
            data=outlier_df.to_csv(index=False).encode("utf-8"),
            file_name="outlier_results.csv",
            mime="text/csv",
            key="download_outliers",
        )

    else:

        st.success("No outliers were detected using this threshold.")


# ==================================================
# 5. HYPOTHESIS TESTING
# ==================================================

def render_hypothesis_testing(dataframe):

    st.subheader("Hypothesis Testing")

    st.caption(
        "Test statistical hypotheses using t-test, "
        "Chi-square or one-way ANOVA."
    )

    test_labels = {
        "Independent t-test": "t_test",
        "Chi-square test": "chi_square",
        "One-way ANOVA": "anova",
    }

    selected_test = st.selectbox(
        "Select statistical test",
        list(test_labels.keys()),
        key="hypothesis_test_type",
    )

    test_type = test_labels[selected_test]

    numeric_columns = get_numeric_columns(dataframe)
    categorical_columns = get_categorical_columns(dataframe)

    if test_type in {"t_test", "anova"}:

        if not numeric_columns or not categorical_columns:

            st.warning(
                "This test requires both numerical and categorical columns."
            )
            return

        target = st.selectbox(
            "Numerical target variable",
            numeric_columns,
            key="hypothesis_numeric_target",
        )

        group_column = st.selectbox(
            "Categorical grouping variable",
            categorical_columns,
            key="hypothesis_group_column",
        )

        feature_column = None

        st.info(
            "The t-test requires exactly two groups. "
            "ANOVA requires at least three groups."
        )

    else:

        if len(categorical_columns) < 2:

            st.warning(
                "The Chi-square test requires at least two categorical columns."
            )
            return

        target = st.selectbox(
            "First categorical variable",
            categorical_columns,
            key="chi_square_target",
        )

        feature_options = [
            column
            for column in categorical_columns
            if column != target
        ]

        feature_column = st.selectbox(
            "Second categorical variable",
            feature_options,
            key="chi_square_feature",
        )

        group_column = None

    alpha = st.select_slider(
        "Significance level (alpha)",
        options=[0.01, 0.05, 0.10],
        value=0.05,
        key="hypothesis_alpha",
    )

    if st.button(
        "Perform Hypothesis Test",
        type="primary",
        key="run_hypothesis_test",
    ):

        try:

            with st.spinner("Performing statistical test..."):

                result = perform_hypothesis_test(
                    dataframe=dataframe,
                    test_type=test_type,
                    target=target,
                    group_column=group_column,
                    feature_column=feature_column,
                    alpha=alpha,
                )

                st.session_state["hypothesis_result"] = result

        except (ValueError, TypeError) as error:
            display_analysis_error(error)

    result = st.session_state.get("hypothesis_result")

    if result is None:
        return

    st.divider()
    st.markdown("### Hypothesis Test Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test Statistic",
        f'{result["statistic"]:,.6f}',
    )

    col2.metric(
        "P-value",
        f'{result["p_value"]:.8f}',
    )

    col3.metric(
        "Significance Level",
        result["alpha"],
    )

    if result["is_significant"]:

        st.success(
            "Statistically significant: reject the null hypothesis."
        )

    else:

        st.info(
            "Not statistically significant: fail to reject "
            "the null hypothesis."
        )

    st.markdown("### Interpretation")

    st.write(result["interpretation"])

    st.markdown("### Sample Information")

    sample_information = result["sample_information"]

    if "groups" in sample_information:

        st.write("**Group sample sizes**")

        st.json(sample_information["groups"])

    if "group_means" in sample_information:

        st.write("**Group means**")

        st.json(sample_information["group_means"])

    if "contingency_table" in sample_information:

        st.write("**Contingency Table**")

        contingency_df = pd.DataFrame(
            sample_information["contingency_table"]
        )

        st.dataframe(
            contingency_df,
            use_container_width=True,
        )

        st.write(
            "Degrees of freedom:",
            sample_information["degrees_of_freedom"],
        )

        st.write(
            "Cells with expected frequency below 5:",
            sample_information[
                "cells_with_expected_count_below_5"
            ],
        )

    if "sample_size" in sample_information:

        st.write(
            "Total sample size:",
            sample_information["sample_size"],
        )

    st.markdown("### Statistical Caveats")

    for caveat in result["caveats"]:

        st.markdown(f"- {caveat}")


# ==================================================
# MAIN STATISTICAL ANALYSIS PAGE
# ==================================================

def render_statistical_analysis():

    st.title("Statistical Analysis")

    st.caption(
        "Explore your dataset using statistical methods "
        "and analytical techniques."
    )

    dataframe = get_analysis_dataframe()

    if dataframe is None:

        st.info(
            "Please upload a CSV dataset from the Overview page "
            "before performing statistical analysis."
        )
        return

    if dataframe.empty:

        st.warning("The selected dataset is empty.")
        return

    dataset_name = st.session_state.get(
        "dataset_name",
        "Uploaded dataset",
    )

    st.markdown(f"**Dataset:** {dataset_name}")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{len(dataframe):,}")
    col2.metric("Columns", f"{len(dataframe.columns):,}")
    col3.metric(
        "Numerical Columns",
        len(get_numeric_columns(dataframe)),
    )

    st.divider()

    tabs = st.tabs([
        "Descriptive Statistics",
        "Group-by & Top-N",
        "Correlation",
        "Outlier Detection",
        "Hypothesis Testing",
    ])

    with tabs[0]:
        render_descriptive_statistics(dataframe)

    with tabs[1]:
        render_groupby_analysis(dataframe)

    with tabs[2]:
        render_correlation_analysis(dataframe)

    with tabs[3]:
        render_outlier_detection(dataframe)

    with tabs[4]:
        render_hypothesis_testing(dataframe)
