from __future__ import annotations

import hashlib
import io
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import ask_agent, create_cardcheck_agent


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

load_dotenv()

MAX_FILE_SIZE_MB = 5
MAX_TRANSACTIONS = 5000
MAX_QUESTION_LENGTH = 500

REQUIRED_COLUMNS = {
    "date",
    "merchant",
    "amount",
    "category",
}


st.set_page_config(
    page_title="CardCheck AI",
    page_icon="💳",
    layout="wide",
)

st.title("💳 CardCheck AI")
st.caption(
    "An agentic credit-card statement reviewer powered by "
    "LangChain, Mistral AI, pandas, and Streamlit."
)

st.warning(
    "Privacy notice: Upload only sample or anonymized transaction data. "
    "Do not upload card numbers, account numbers, CVVs, passwords, "
    "or other sensitive banking information."
)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def initialize_session_state() -> None:
    """Initialize Streamlit session state."""

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "uploaded_file_hash" not in st.session_state:
        st.session_state.uploaded_file_hash = None


def reset_chat() -> None:
    """Clear the current conversation."""

    st.session_state.messages = []


def load_uploaded_csv(
    uploaded_file_bytes: bytes,
) -> pd.DataFrame:
    """Load, validate, and normalize the uploaded CSV."""

    dataframe = pd.read_csv(
        io.BytesIO(uploaded_file_bytes)
    )

    missing_columns = (
        REQUIRED_COLUMNS - set(dataframe.columns)
    )

    if missing_columns:
        missing_text = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            f"Missing required columns: {missing_text}"
        )

    dataframe = dataframe.copy()

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="raise",
    )

    dataframe["amount"] = pd.to_numeric(
        dataframe["amount"],
        errors="raise",
    )

    dataframe["merchant"] = (
        dataframe["merchant"]
        .astype(str)
        .str.strip()
    )

    dataframe["category"] = (
        dataframe["category"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if dataframe["amount"].isna().any():
        raise ValueError(
            "The amount column contains missing values."
        )

    if (dataframe["amount"] < 0).any():
        raise ValueError(
            "Transaction amounts cannot be negative."
        )

    if (dataframe["merchant"] == "").any():
        raise ValueError(
            "Merchant names cannot be empty."
        )

    if (dataframe["category"] == "").any():
        raise ValueError(
            "Transaction categories cannot be empty."
        )

    dataframe = dataframe.sort_values(
        "date"
    ).reset_index(drop=True)

    return dataframe


initialize_session_state()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.header("Application")

    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):
        reset_chat()
        st.rerun()

    st.divider()

    st.markdown(
        """
        **Required CSV columns**

        - `date`
        - `merchant`
        - `amount`
        - `category`
        """
    )


# ---------------------------------------------------------
# File upload
# ---------------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your credit-card transaction CSV",
    type=["csv"],
    help=(
        "The CSV must contain date, merchant, amount, "
        "and category columns."
    ),
)

if uploaded_file is None:
    st.info(
        "Upload a transaction CSV file to begin."
    )

    st.markdown(
        """
        ### Example CSV

        ```csv
        date,merchant,amount,category
        2026-06-05,Swiggy,520,food
        2026-06-10,Amazon,2499,shopping
        2026-07-02,Netflix,649,entertainment
        ```
        """
    )

    st.stop()


# ---------------------------------------------------------
# File-size validation
# ---------------------------------------------------------

file_size_mb = uploaded_file.size / (
    1024 * 1024
)

if file_size_mb > MAX_FILE_SIZE_MB:
    st.error(
        f"The uploaded file is {file_size_mb:.2f} MB. "
        f"The maximum allowed size is "
        f"{MAX_FILE_SIZE_MB} MB."
    )
    st.stop()


# ---------------------------------------------------------
# Load and validate CSV
# ---------------------------------------------------------

try:
    uploaded_file_bytes = uploaded_file.getvalue()

    current_file_hash = hashlib.sha256(
        uploaded_file_bytes
    ).hexdigest()

    # Reset chat when the user uploads a different file.
    if (
        st.session_state.uploaded_file_hash
        != current_file_hash
    ):
        st.session_state.uploaded_file_hash = (
            current_file_hash
        )

        reset_chat()

    dataframe = load_uploaded_csv(
        uploaded_file_bytes
    )

except (
    ValueError,
    pd.errors.ParserError,
    UnicodeDecodeError,
) as error:
    st.error(
        f"Invalid CSV file: {error}"
    )
    st.stop()

except Exception as error:
    st.error(
        f"Unable to process the uploaded CSV: {error}"
    )
    st.stop()


# ---------------------------------------------------------
# Transaction-count validation
# ---------------------------------------------------------

if dataframe.empty:
    st.error(
        "The uploaded CSV does not contain any transactions."
    )
    st.stop()

if len(dataframe) > MAX_TRANSACTIONS:
    st.error(
        f"The uploaded statement contains "
        f"{len(dataframe):,} transactions. "
        f"A maximum of {MAX_TRANSACTIONS:,} "
        f"transactions is allowed."
    )
    st.stop()


st.success(
    f"Successfully loaded "
    f"{len(dataframe):,} transactions."
)


# ---------------------------------------------------------
# Display uploaded data
# ---------------------------------------------------------

with st.expander(
    "View uploaded transactions",
    expanded=False,
):
    display_dataframe = dataframe.copy()

    display_dataframe["date"] = (
        display_dataframe["date"]
        .dt.strftime("%Y-%m-%d")
    )

    st.dataframe(
        display_dataframe,
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------
# Basic statement overview
# ---------------------------------------------------------

total_spending = float(
    dataframe["amount"].sum()
)

average_transaction = float(
    dataframe["amount"].mean()
)

highest_transaction = float(
    dataframe["amount"].max()
)

overview_columns = st.columns(3)

overview_columns[0].metric(
    "Total Spending",
    f"₹{total_spending:,.2f}",
)

overview_columns[1].metric(
    "Average Transaction",
    f"₹{average_transaction:,.2f}",
)

overview_columns[2].metric(
    "Highest Transaction",
    f"₹{highest_transaction:,.2f}",
)


# ---------------------------------------------------------
# Verify server API-key configuration
# ---------------------------------------------------------

mistral_api_key = os.getenv(
    "MISTRAL_API_KEY",
    "",
).strip()

if not mistral_api_key:
    st.error(
        "The Mistral API key is not configured. "
        "Add `MISTRAL_API_KEY` to your `.env` file "
        "and restart the application."
    )
    st.stop()


# ---------------------------------------------------------
# Create agent
# ---------------------------------------------------------

try:
    agent = create_cardcheck_agent(
        dataframe
    )

except Exception as error:
    st.error(
        f"Unable to initialize the AI agent: {error}"
    )
    st.stop()


# ---------------------------------------------------------
# Chat interface
# ---------------------------------------------------------

st.divider()
st.subheader("Ask CardCheck AI")

with st.expander(
    "Example questions",
    expanded=False,
):
    st.write(
        "• Where did I spend the most money?"
    )
    st.write(
        "• Was I charged twice anywhere?"
    )
    st.write(
        "• What subscriptions am I paying for?"
    )
    st.write(
        "• Review my complete credit-card statement."
    )


# Display previous conversation messages.
for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.write(
            message["content"]
        )


question = st.chat_input(
    "Ask a question about your credit-card statement"
)


# ---------------------------------------------------------
# Question-length validation and agent invocation
# ---------------------------------------------------------

if question:
    clean_question = question.strip()

    if not clean_question:
        st.warning(
            "Please enter a valid question."
        )
        st.stop()

    if (
        len(clean_question)
        > MAX_QUESTION_LENGTH
    ):
        st.error(
            f"Questions must contain no more than "
            f"{MAX_QUESTION_LENGTH} characters. "
            f"Your question contains "
            f"{len(clean_question)} characters."
        )
        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": clean_question,
        }
    )

    with st.chat_message("user"):
        st.write(
            clean_question
        )

    try:
        with st.chat_message("assistant"):
            with st.spinner(
                "Reviewing your statement..."
            ):
                answer = ask_agent(
                    agent,
                    clean_question,
                )

            st.write(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

    except Exception as error:
        error_message = (
            "The agent could not complete the request. "
            f"Error: {error}"
        )

        with st.chat_message("assistant"):
            st.error(
                error_message
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )