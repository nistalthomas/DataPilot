
import streamlit as st

from app.dashboard import render_dashboard
from app.data_explorer import render_data_explorer
from app.visualizations import render_visualizations


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DataPilot | AI Data Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM DARK THEME
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stSidebar"] h1 {
        color: #60A5FA;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #F8FAFC;
    }

    p, label {
        color: #CBD5E1;
    }

    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #263449;
        padding: 15px;
        border-radius: 10px;
    }

    div[data-testid="stMetricValue"] {
        color: #60A5FA;
    }

    div[data-testid="stMetricLabel"] {
        color: #CBD5E1;
    }

    div.stButton > button {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
        border: none;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# ◈ DataPilot")

    st.caption("AI-Powered Data Analytics")

    st.divider()

    st.markdown("### WORKSPACE")

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Data Explorer",
            "Visualizations",
            "Statistical Analysis",
            "AI Analyst",
            "Reports",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("DataPilot | Version 1.0")


# --------------------------------------------------
# PAGE ROUTING
# --------------------------------------------------

if selected_page == "Overview":

    render_dashboard()


elif selected_page == "Data Explorer":

    render_data_explorer()


elif selected_page == "Visualizations":

    render_visualizations()


elif selected_page == "Statistical Analysis":

    st.title("Statistical Analysis")

    st.info(
        "Statistical Analysis workspace will be implemented next."
    )


elif selected_page == "AI Analyst":

    st.title("AI Analyst")

    st.info(
        "Your AI-powered data analyst will be implemented here."
    )


elif selected_page == "Reports":

    st.title("Reports")

    st.info(
        "Automated analytical reports will be implemented here."
    )
