
import streamlit as st
import pandas as pd

from src.data_loader import load_csv, DataLoadError


def render_dashboard():
    """
    Render the DataPilot overview dashboard.

    Allows users to upload a CSV file and displays
    dataset information, data quality and a preview.
    """

    # --------------------------------------------------
    # DASHBOARD HEADER
    # --------------------------------------------------

    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <h2 style="margin-bottom: 5px;">Dataset Overview</h2>
            <p style="color: #94A3B8;">
                Upload your dataset and get an instant overview
                of its structure and quality.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # CSV UPLOAD
    # --------------------------------------------------

    st.markdown("### Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a CSV dataset to begin your analysis."
    )

    if uploaded_file is not None:

        try:
            dataframe = load_csv(uploaded_file)

            # Store the dataset in Streamlit session state.
            st.session_state["dataframe"] = dataframe
            st.session_state["dataset_name"] = uploaded_file.name

            st.success(
                f"Successfully loaded {uploaded_file.name}"
            )

        except DataLoadError as error:

            st.error(f"Unable to load dataset: {error}")

            st.session_state.pop("dataframe", None)
            st.session_state.pop("dataset_name", None)

            return

        except Exception as error:

            st.error(f"An unexpected error occurred: {error}")

            return

    # --------------------------------------------------
    # CHECK WHETHER A DATASET IS AVAILABLE
    # --------------------------------------------------

    if "dataframe" not in st.session_state:

        st.markdown(
            """
            <div style="
                background-color: #111827;
                border: 1px dashed #334155;
                border-radius: 12px;
                padding: 35px;
                text-align: center;
                margin-top: 20px;
            ">
                <div style="font-size: 38px;">📂</div>
                <h3 style="color: #F1F5F9;">
                    No Dataset Uploaded
                </h3>
                <p style="color: #94A3B8;">
                    Upload a CSV file above to start exploring
                    your data with DataPilot.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        return

    # Retrieve the currently uploaded dataset.
    dataframe = st.session_state["dataframe"]
    dataset_name = st.session_state["dataset_name"]

    # --------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------

    st.divider()

    st.markdown("### Dataset Information")

    st.caption(f"Currently analysing: {dataset_name}")

    total_rows = dataframe.shape[0]
    total_columns = dataframe.shape[1]

    numeric_columns = len(
        dataframe.select_dtypes(include="number").columns
    )

    categorical_columns = total_columns - numeric_columns

    # --------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Rows",
            value=f"{total_rows:,}"
        )

    with col2:
        st.metric(
            label="Total Columns",
            value=f"{total_columns:,}"
        )

    with col3:
        st.metric(
            label="Numeric Columns",
            value=f"{numeric_columns:,}"
        )

    with col4:
        st.metric(
            label="Categorical Columns",
            value=f"{categorical_columns:,}"
        )

    # --------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------

    st.divider()

    st.markdown("### Data Quality")

    total_missing = int(dataframe.isna().sum().sum())

    duplicate_rows = int(
        dataframe.duplicated().sum()
    )

    total_cells = total_rows * total_columns

    if total_cells > 0:
        missing_percentage = (
            total_missing / total_cells
        ) * 100
    else:
        missing_percentage = 0

    quality_col1, quality_col2, quality_col3 = st.columns(3)

    with quality_col1:
        st.metric(
            label="Missing Values",
            value=f"{total_missing:,}",
            delta=f"{missing_percentage:.2f}% of cells",
            delta_color="inverse"
        )

    with quality_col2:
        st.metric(
            label="Duplicate Rows",
            value=f"{duplicate_rows:,}",
            delta=(
                "Duplicates found"
                if duplicate_rows > 0
                else "No duplicates found"
            ),
            delta_color="inverse"
        )

    with quality_col3:

        if total_missing == 0 and duplicate_rows == 0:
            quality_status = "Good"
        elif missing_percentage < 5 and duplicate_rows == 0:
            quality_status = "Fair"
        else:
            quality_status = "Needs Review"

        st.metric(
            label="Data Quality Status",
            value=quality_status
        )

    # --------------------------------------------------
    # MISSING VALUES BY COLUMN
    # --------------------------------------------------

    missing_by_column = dataframe.isna().sum()

    columns_with_missing = missing_by_column[
        missing_by_column > 0
    ]

    if not columns_with_missing.empty:

        st.markdown("#### Missing Values by Column")

        missing_dataframe = pd.DataFrame({
            "Column": columns_with_missing.index,
            "Missing Values": columns_with_missing.values
        })

        st.dataframe(
            missing_dataframe,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------
    # DATASET PREVIEW
    # --------------------------------------------------

    st.divider()

    st.markdown("### Dataset Preview")

    st.caption(
        f"Showing the first {min(10, total_rows)} records "
        f"from {total_rows:,} total records."
    )

    st.dataframe(
        dataframe.head(10),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # COLUMN INFORMATION
    # --------------------------------------------------

    with st.expander("View Column Information"):

        column_information = pd.DataFrame({
            "Column Name": dataframe.columns,
            "Data Type": dataframe.dtypes.astype(str).values,
            "Non-Missing Values": dataframe.notna().sum().values,
            "Missing Values": dataframe.isna().sum().values,
            "Unique Values": dataframe.nunique().values
        })

        st.dataframe(
            column_information,
            use_container_width=True,
            hide_index=True
        )
