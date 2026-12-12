
import streamlit as st

from app.dashboard import render_dashboard
from app.data_explorer import render_data_explorer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DataPilot | AI Data Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DARK PRO THEME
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
        border-right: 1px solid #1E293B;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #F8FAFC;
    }

    p, label {
        color: #CBD5E1;
    }

    .brand-title {
        font-size: 27px;
        font-weight: 700;
        color: #60A5FA;
        margin-bottom: 0;
    }

    .brand-subtitle {
        font-size: 12px;
        color: #94A3B8;
        margin-top: 2px;
    }

    .section-label {
        color: #94A3B8;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.5px;
        margin-top: 30px;
        margin-bottom: 10px;
    }

    hr {
        border-color: #263449;
    }

    .stButton > button {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
        border: none;
    }

    [data-testid="stSidebar"] .stRadio label {
        color: #CBD5E1;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div class="brand-title">◈ DataPilot</div>
        <div class="brand-subtitle">
            AI-POWERED DATA ANALYTICS
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Data Explorer",
            "Visualizations",
            "Statistical Analysis",
            "AI Analyst",
            "Reports"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="font-size:12px; color:#64748B;">
            DataPilot v1.0<br>
            Built with Python and Streamlit
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# PAGE ROUTING
# --------------------------------------------------

if selected_page == "Overview":

    render_dashboard()


elif selected_page == "Data Explorer":

    render_data_explorer()


elif selected_page == "Visualizations":

    st.title("Visualizations")
    st.info("Interactive charts will appear here.")


elif selected_page == "Statistical Analysis":

    st.title("Statistical Analysis")
    st.info("Statistical analysis tools will appear here.")


elif selected_page == "AI Analyst":

    st.title("AI Analyst")
    st.info("Your Gemini and Groq-powered AI assistant will appear here.")


elif selected_page == "Reports":

    st.title("Reports")
    st.info("Your downloadable analysis reports will appear here.")
