
import streamlit as st
import pandas as pd

from src.data_profiler import profile_dataframe
from src.data_cleaning import (
    remove_missing_rows,
    fill_missing_values,
    remove_duplicate_rows,
)


def initialize_working_dataset(original_df):
    """
    Initialize or reset the working dataset when a new
    original dataset is uploaded.
    """

    source_id = id(original_df)

    if st.session_state.get("_data_explorer_source_id") != source_id:
        st.session_state["working_dataframe"] = original_df.copy()
        st.session_state["_data_explorer_source_id"] = source_id
        st.session_state["cleaning_history"] = []


def render_dataset_preview(dataframe):
    st.subheader("Dataset Preview")
    st.caption("Inspect the records and columns in your working dataset.")

    search_column, search_value = st.columns([1, 2])

    with search_column:
        selected_column = st.selectbox(
            "Search column",
            ["None"] + dataframe.columns.tolist(),
            key="explorer_search_column",
        )

    with search_value:
        search_text = st.text_input(
            "Search value",
            placeholder="Enter a value to filter records...",
            key="explorer_search_value",
        )

    display_df = dataframe.copy()

    if selected_column != "None" and search_text.strip():
        display_df = display_df[
            display_df[selected_column]
            .astype(str)
            .str.contains(search_text, case=False, na=False)
        ]

    st.caption(
        f"Showing {len(display_df):,} of {len(dataframe):,} records."
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=420,
    )

    st.markdown("#### Column Information")

    column_information = pd.DataFrame({
        "Column": dataframe.columns,
        "Data Type": [
            str(dataframe[column].dtype)
            for column in dataframe.columns
        ],
        "Non-Missing": [
            int(dataframe[column].notna().sum())
            for column in dataframe.columns
        ],
        "Missing": [
            int(dataframe[column].isna().sum())
            for column in dataframe.columns
        ],
        "Unique Values": [
            int(dataframe[column].nunique())
            for column in dataframe.columns
        ],
    })

    st.dataframe(
        column_information,
        use_container_width=True,
        hide_index=True,
    )


def render_data_quality(dataframe):
    st.subheader("Data Quality Analysis")

    profile = profile_dataframe(dataframe)

    total_missing = sum(
        item["count"]
        for item in profile["missing_by_column"].values()
    )

    total_cells = dataframe.shape[0] * dataframe.shape[1]

    missing_percentage = (
        (total_missing / total_cells) * 100
        if total_cells > 0
        else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Missing Values", f"{total_missing:,}")
    col2.metric("Missing Percentage", f"{missing_percentage:.2f}%")
    col3.metric("Duplicate Rows", f"{profile['duplicate_rows']:,}")

    st.markdown("#### Missing Values by Column")

    missing_table = pd.DataFrame([
        {
            "Column": column,
            "Missing Count": values["count"],
            "Missing Percentage": values["percentage"],
        }
        for column, values in profile["missing_by_column"].items()
    ])

    st.dataframe(
        missing_table,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Data Quality Warnings")

    if profile["warnings"]:
        for warning in profile["warnings"]:
            st.warning(warning)
    else:
        st.success("No potential data quality issues were detected.")

    st.caption(
        "These warnings identify potential issues. For example, "
        "duplicate records may be legitimate and should be reviewed "
        "before removal."
    )


def render_data_cleaning(dataframe):
    st.subheader("Data Cleaning")
    st.caption(
        "Apply cleaning operations to a separate working copy. "
        "Your original uploaded dataset will remain unchanged."
    )

    working_df = st.session_state["working_dataframe"]

    st.markdown("#### Choose a Cleaning Operation")

    operation = st.selectbox(
        "Cleaning operation",
        [
            "Select an operation",
            "Remove rows with missing values",
            "Fill missing values",
            "Remove duplicate rows",
        ],
        key="cleaning_operation",
    )

    if operation == "Select an operation":
        st.info("Choose a cleaning operation to see its settings.")

    else:
        with st.form("cleaning_form"):

            if operation == "Remove rows with missing values":
                st.write(
                    "This removes every row containing at least "
                    "one missing value."
                )

                st.warning(
                    "This operation may remove a significant number "
                    "of records."
                )

            elif operation == "Fill missing values":
                st.write(
                    "Select a column and choose how its missing "
                    "values should be filled."
                )

                selected_column = st.selectbox(
                    "Select column",
                    working_df.columns.tolist(),
                )

                is_numeric = pd.api.types.is_numeric_dtype(
                    working_df[selected_column]
                )

                methods = (
                    ["mean", "median", "mode"]
                    if is_numeric
                    else ["mode"]
                )

                selected_method = st.selectbox(
                    "Filling method",
                    methods,
                )

                if selected_method == "mean":
                    st.caption(
                        "Missing values will be replaced with "
                        "the column's mean."
                    )
                elif selected_method == "median":
                    st.caption(
                        "Missing values will be replaced with "
                        "the column's median."
                    )
                else:
                    st.caption(
                        "Missing values will be replaced with "
                        "the most frequent value."
                    )

            elif operation == "Remove duplicate rows":
                st.write(
                    "This removes duplicate records while keeping "
                    "the first occurrence."
                )

                st.warning(
                    "Review duplicate records before removing them. "
                    "Some repeated records may be legitimate."
                )

            apply_cleaning = st.form_submit_button(
                "Apply Cleaning Operation",
                use_container_width=True,
                type="primary",
            )

        if apply_cleaning:

            try:
                previous_rows = len(working_df)

                if operation == "Remove rows with missing values":
                    cleaned_df = remove_missing_rows(working_df)

                elif operation == "Fill missing values":
                    cleaned_df = fill_missing_values(
                        working_df,
                        selected_column,
                        selected_method,
                    )

                elif operation == "Remove duplicate rows":
                    cleaned_df = remove_duplicate_rows(working_df)

                st.session_state["working_dataframe"] = cleaned_df

                affected_rows = previous_rows - len(cleaned_df)

                history_entry = {
                    "Operation": operation,
                    "Rows Before": previous_rows,
                    "Rows After": len(cleaned_df),
                    "Rows Removed": affected_rows,
                }

                if operation == "Fill missing values":
                    history_entry["Operation"] = (
                        f"Fill '{selected_column}' using "
                        f"{selected_method}"
                    )

                st.session_state["cleaning_history"].append(
                    history_entry
                )

                st.success("Cleaning operation completed successfully.")

                if operation == "Fill missing values":
                    st.info(
                        f"Missing values in '{selected_column}' "
                        "have been filled."
                    )
                else:
                    st.info(
                        f"Rows removed: {affected_rows:,}"
                    )

                st.rerun()

            except (ValueError, TypeError) as error:
                st.error(f"Cleaning could not be completed: {error}")

    st.divider()

    st.markdown("#### Cleaning History")

    history = st.session_state.get("cleaning_history", [])

    if history:
        st.dataframe(
            pd.DataFrame(history),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No cleaning operations have been performed yet.")

    if st.button("Reset to Original Dataset"):
        original_df = st.session_state["dataframe"]

        st.session_state["working_dataframe"] = original_df.copy()
        st.session_state["cleaning_history"] = []

        st.success("Working dataset has been reset.")
        st.rerun()


def render_export(dataframe):
    st.subheader("Export Cleaned Dataset")

    original_df = st.session_state["dataframe"]

    working_rows, working_columns = dataframe.shape

    original_rows, original_columns = original_df.shape

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Dataset**")
        st.metric("Rows", f"{original_rows:,}")
        st.metric("Columns", f"{original_columns:,}")

    with col2:
        st.markdown("**Working Dataset**")
        st.metric("Rows", f"{working_rows:,}")
        st.metric("Columns", f"{working_columns:,}")

    st.divider()

    try:
        csv_data = dataframe.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            label="Download Cleaned CSV",
            data=csv_data,
            file_name="datapilot_cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )

        st.caption(
            "The downloaded file contains your current working "
            "dataset. Downloading does not modify the original file."
        )

    except Exception as error:
        st.error(f"Could not prepare the CSV file: {error}")


def render_data_explorer():
    st.title("Data Explorer")
    st.caption(
        "Inspect, understand and clean your uploaded dataset."
    )

    original_df = st.session_state.get("dataframe")

    if original_df is None:
        st.info(
            "Please upload a dataset from the Overview page "
            "before opening Data Explorer."
        )
        return

    initialize_working_dataset(original_df)

    working_df = st.session_state["working_dataframe"]

    st.markdown(
        f"**Dataset:** {st.session_state.get('dataset_name', 'Uploaded dataset')}"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset Preview",
        "Data Quality",
        "Data Cleaning",
        "Export",
    ])

    with tab1:
        render_dataset_preview(working_df)

    with tab2:
        render_data_quality(working_df)

    with tab3:
        render_data_cleaning(working_df)

    with tab4:
        render_export(working_df)
