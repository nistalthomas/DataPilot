
import streamlit as st
import pandas as pd

from src.agent.agent import process_question


# --------------------------------------------------
# DATASET SELECTION
# --------------------------------------------------

def get_chat_dataframe():
    """
    Return the active dataset.

    Prefer the cleaned working dataset when available.
    Otherwise, use the originally uploaded dataset.
    """

    working_df = st.session_state.get("working_dataframe")

    if isinstance(working_df, pd.DataFrame):
        return working_df

    original_df = st.session_state.get("dataframe")

    if isinstance(original_df, pd.DataFrame):
        return original_df

    return None


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

def initialize_chat_history(dataframe):
    """
    Initialize chat history and reset it when
    the active dataset changes.
    """

    dataset_id = id(dataframe)

    previous_dataset_id = st.session_state.get(
        "_ai_chat_dataset_id"
    )

    if previous_dataset_id != dataset_id:
        st.session_state["ai_chat_history"] = []
        st.session_state["_ai_chat_dataset_id"] = dataset_id

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []


# --------------------------------------------------
# DISPLAY CHAT MESSAGES
# --------------------------------------------------

def display_chat_history():
    """
    Display all previous messages in the conversation.
    """

    for message in st.session_state["ai_chat_history"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("tool_name"):
                st.caption(
                    f"Analysis tool: {message['tool_name']}"
                )

            if message.get("cache_hit"):
                st.caption("⚡ Retrieved from cache")

            if message.get("result") is not None:
                with st.expander("View verified analysis results"):
                    st.json(
                        message["result"],
                        expanded=False,
                    )


# --------------------------------------------------
# PROCESS USER QUESTION
# --------------------------------------------------

def handle_user_question(question, dataframe):
    """
    Send the question to the existing AI agent
    and prepare its response for the chat interface.
    """

    st.session_state["ai_chat_history"].append({
        "role": "user",
        "content": question,
    })

    try:
        with st.spinner("DataPilot is analysing your question..."):

            response = process_question(
                question=question,
                dataframe=dataframe,
            )

        if not response.get("success"):

            assistant_message = {
                "role": "assistant",
                "content": response.get(
                    "message",
                    "The analysis could not be completed.",
                ),
            }

        elif response.get("needs_clarification"):

            assistant_message = {
                "role": "assistant",
                "content": response.get(
                    "message",
                    "Could you clarify your question?",
                ),
            }

        else:

            explanation = response.get(
                "explanation",
                "The analysis was completed.",
            )

            assistant_message = {
                "role": "assistant",
                "content": explanation,
                "tool_name": response.get("tool_name"),
                "result": response.get("result"),
                "cache_hit": response.get("cache_hit", False),
            }

        st.session_state["ai_chat_history"].append(
            assistant_message
        )

    except Exception:
        st.session_state["ai_chat_history"].append({
            "role": "assistant",
            "content": (
                "Something went wrong while processing your question. "
                "Please try again."
            ),
        })


# --------------------------------------------------
# MAIN AI ANALYST INTERFACE
# --------------------------------------------------

def render_chat_interface():

    st.title("AI Analyst")

    st.markdown(
        """
        Ask questions about your dataset using natural language.
        DataPilot will perform the analysis using Python and explain
        the verified results.
        """
    )

    dataframe = get_chat_dataframe()

    # ----------------------------------------------
    # CHECK DATASET AVAILABILITY
    # ----------------------------------------------

    if dataframe is None or dataframe.empty:

        st.warning(
            "Please upload a dataset in the Overview section "
            "before using the AI Analyst."
        )

        return

    initialize_chat_history(dataframe)

    # ----------------------------------------------
    # DATASET INFORMATION
    # ----------------------------------------------

    dataset_name = st.session_state.get(
        "dataset_name",
        "Uploaded dataset",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", dataset_name)

    with col2:
        st.metric("Rows", f"{len(dataframe):,}")

    with col3:
        st.metric("Columns", len(dataframe.columns))

    st.divider()

    # ----------------------------------------------
    # CHAT CONTROLS
    # ----------------------------------------------

    col1, col2 = st.columns([5, 1])

    with col1:
        st.markdown("### Conversation")

    with col2:
        if st.button(
            "Clear Chat",
            use_container_width=True,
        ):
            st.session_state["ai_chat_history"] = []
            st.rerun()

    # ----------------------------------------------
    # WELCOME MESSAGE
    # ----------------------------------------------

    if not st.session_state["ai_chat_history"]:

        with st.chat_message("assistant"):

            st.markdown(
                """
                Hello! I'm **DataPilot AI Analyst**.

                I can help you explore your dataset, identify patterns,
                perform statistical analysis and understand your results.

                **Try asking:**

                - Give me a summary of this dataset.
                - Which columns contain missing values?
                - Which department has the highest average marks?
                - Find the strongest correlations in this dataset.
                - Identify outliers in the Marks column.
                """
            )

    # ----------------------------------------------
    # DISPLAY PREVIOUS MESSAGES
    # ----------------------------------------------

    display_chat_history()

    # ----------------------------------------------
    # USER INPUT
    # ----------------------------------------------

    question = st.chat_input(
        "Ask a question about your dataset..."
    )

    if question:

        handle_user_question(
            question=question,
            dataframe=dataframe,
        )

        st.rerun()
