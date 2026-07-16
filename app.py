from __future__ import annotations

import hashlib
import io
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import ask_agent, create_cardcheck_agent
from src.analytics import (
    calculate_financial_health_score,
    check_category_budgets,
    compare_monthly_spending,
)


# -------------------------------------------------------------------
# Application configuration
# -------------------------------------------------------------------

load_dotenv()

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


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def load_and_validate_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Load and validate the uploaded transaction CSV.

    Required columns:
    - date
    - merchant
    - amount
    - category
    """

    dataframe = pd.read_csv(io.BytesIO(file_bytes))

    required_columns = {
        "date",
        "merchant",
        "amount",
        "category",
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))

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

    if dataframe["amount"].isna().any():
        raise ValueError(
            "The amount column contains empty or invalid values."
        )

    if (dataframe["amount"] < 0).any():
        raise ValueError(
            "Transaction amounts cannot be negative."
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

    dataframe = dataframe.sort_values(
        "date"
    ).reset_index(drop=True)

    return dataframe


def format_rupees(value: float | int) -> str:
    """Format a numeric value as Indian rupees."""

    return f"₹{float(value):,.2f}"


def display_agent_trace(trace: list[dict[str, Any]]) -> None:
    """
    Display observable tool activity.

    This shows tool calls and tool outputs. It does not expose
    hidden model reasoning.
    """

    if not trace:
        st.info(
            "The agent returned an answer without calling "
            "a financial tool."
        )
        return

    for index, event in enumerate(trace, start=1):
        event_type = event.get("event")

        if event_type == "tool_call":
            tool_name = event.get(
                "tool",
                "unknown_tool",
            )

            st.markdown(
                f"#### {index}. Tool selected: `{tool_name}`"
            )

            arguments = event.get(
                "arguments",
                {},
            )

            if arguments:
                st.caption("Arguments passed to the tool")

                st.json(arguments)
            else:
                st.caption(
                    "This tool did not require additional arguments."
                )

        elif event_type == "tool_result":
            tool_name = event.get(
                "tool",
                "tool",
            )

            st.markdown(
                f"#### {index}. Result returned by `{tool_name}`"
            )

            result_preview = event.get(
                "result_preview",
                "No result preview available.",
            )

            st.code(
                result_preview,
                language="json",
            )


def initialize_session_state() -> None:
    """Create required Streamlit session-state values."""

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "uploaded_file_hash" not in st.session_state:
        st.session_state.uploaded_file_hash = None


def reset_chat() -> None:
    """Clear the saved conversation."""

    st.session_state.messages = []


initialize_session_state()


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration")

    environment_api_key = os.getenv(
        "MISTRAL_API_KEY",
        "",
    )

    entered_api_key = st.text_input(
        "Mistral API key",
        value="",
        type="password",
        help=(
            "You can enter the key here or add "
            "MISTRAL_API_KEY to your .env file."
        ),
    )

    mistral_api_key = (
        entered_api_key.strip()
        or environment_api_key.strip()
    )

    if mistral_api_key:
        os.environ["MISTRAL_API_KEY"] = (
            mistral_api_key
        )

        st.success("Mistral API key configured.")
    else:
        st.warning(
            "The dashboard works without an API key, "
            "but agent chat requires Mistral AI."
        )

    st.divider()

    if st.button(
        "Clear conversation",
        use_container_width=True,
    ):
        reset_chat()
        st.rerun()


# -------------------------------------------------------------------
# File upload
# -------------------------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your credit-card transaction CSV",
    type=["csv"],
    help=(
        "Required columns: date, merchant, amount, category"
    ),
)

if uploaded_file is None:
    st.info(
        "Upload a transaction CSV file to begin."
    )

    st.markdown(
        """
        ### Required CSV format

        ```csv
        date,merchant,amount,category
        2026-06-05,Swiggy,520,food
        2026-06-10,Amazon,2499,shopping
        2026-07-02,Netflix,649,entertainment
        ```
        """
    )

    st.stop()


# -------------------------------------------------------------------
# Load and validate the CSV
# -------------------------------------------------------------------

try:
    uploaded_file_bytes = uploaded_file.getvalue()

    current_file_hash = hashlib.sha256(
        uploaded_file_bytes
    ).hexdigest()

    if (
        st.session_state.uploaded_file_hash
        != current_file_hash
    ):
        st.session_state.uploaded_file_hash = (
            current_file_hash
        )

        # Reset conversation when a different statement is uploaded.
        reset_chat()

    dataframe = load_and_validate_csv(
        uploaded_file_bytes
    )

except Exception as error:
    st.error(
        f"Unable to process the uploaded CSV: {error}"
    )

    st.stop()


st.success(
    f"Loaded {len(dataframe)} valid transactions."
)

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


# -------------------------------------------------------------------
# User financial inputs
# -------------------------------------------------------------------

with st.sidebar:
    st.divider()
    st.header("Card information")

    current_bill = st.number_input(
        "Current credit-card bill",
        min_value=0.0,
        value=18500.0,
        step=500.0,
        format="%.2f",
    )

    credit_limit = st.number_input(
        "Credit limit",
        min_value=1.0,
        value=40000.0,
        step=1000.0,
        format="%.2f",
    )

    st.divider()
    st.header("Monthly budgets")

    food_budget = st.number_input(
        "Food budget",
        min_value=0.0,
        value=5000.0,
        step=500.0,
        format="%.2f",
    )

    shopping_budget = st.number_input(
        "Shopping budget",
        min_value=0.0,
        value=5000.0,
        step=500.0,
        format="%.2f",
    )

    entertainment_budget = st.number_input(
        "Entertainment budget",
        min_value=0.0,
        value=2000.0,
        step=250.0,
        format="%.2f",
    )

    groceries_budget = st.number_input(
        "Groceries budget",
        min_value=0.0,
        value=4000.0,
        step=500.0,
        format="%.2f",
    )

    travel_budget = st.number_input(
        "Travel budget",
        min_value=0.0,
        value=5000.0,
        step=500.0,
        format="%.2f",
    )

    utilities_budget = st.number_input(
        "Utilities budget",
        min_value=0.0,
        value=3000.0,
        step=500.0,
        format="%.2f",
    )


budgets = {
    "food": food_budget,
    "shopping": shopping_budget,
    "entertainment": entertainment_budget,
    "groceries": groceries_budget,
    "travel": travel_budget,
    "utilities": utilities_budget,
}


# -------------------------------------------------------------------
# Generate deterministic financial reports
# -------------------------------------------------------------------

try:
    monthly_report = compare_monthly_spending(
        dataframe
    )

    budget_report = check_category_budgets(
        df=dataframe,
        budgets=budgets,
    )

    health_report = calculate_financial_health_score(
        df=dataframe,
        budgets=budgets,
        current_bill=current_bill,
        credit_limit=credit_limit,
    )

except Exception as error:
    st.error(
        f"Unable to calculate financial reports: {error}"
    )

    st.stop()


# -------------------------------------------------------------------
# Financial overview
# -------------------------------------------------------------------

st.divider()
st.subheader("Financial overview")

overview_columns = st.columns(4)

health_score = health_report.get(
    "score",
    0,
)

health_rating = health_report.get(
    "rating",
    "unknown",
).replace("_", " ").title()

overview_columns[0].metric(
    label="Financial Health Score",
    value=f"{health_score}/100",
)

latest_month_spending = monthly_report.get(
    "current_total",
    float(dataframe["amount"].sum()),
)

monthly_percentage_change = monthly_report.get(
    "percentage_change",
)

overview_columns[1].metric(
    label="Latest Month Spending",
    value=format_rupees(
        latest_month_spending
    ),
    delta=(
        f"{monthly_percentage_change:+.2f}%"
        if monthly_percentage_change is not None
        else None
    ),
    delta_color="inverse",
)

credit_utilization = (
    current_bill / credit_limit
) * 100

overview_columns[2].metric(
    label="Credit Utilization",
    value=f"{credit_utilization:.2f}%",
)

overview_columns[3].metric(
    label="Budgets Exceeded",
    value=budget_report.get(
        "exceeded_count",
        0,
    ),
)

st.caption(
    f"Health rating: **{health_rating}**. "
    "This is an application-generated financial wellness score, "
    "not a CIBIL score or official credit score."
)


# -------------------------------------------------------------------
# Tabs for dashboard features
# -------------------------------------------------------------------

health_tab, monthly_tab, budget_tab = st.tabs(
    [
        "Health Score",
        "Monthly Comparison",
        "Budget Alerts",
    ]
)


# -------------------------------------------------------------------
# Financial health score tab
# -------------------------------------------------------------------

with health_tab:
    left_column, right_column = st.columns(
        [1, 2]
    )

    with left_column:
        st.metric(
            "Financial Health Score",
            f"{health_score}/100",
        )

        st.write(
            f"**Rating:** {health_rating}"
        )

        st.write(
            "**Credit utilization:** "
            f"{health_report.get('credit_utilization_percent', 0):.2f}%"
        )

        st.write(
            "**Estimated monthly subscriptions:** "
            f"{format_rupees(health_report.get('monthly_subscription_cost', 0))}"
        )

    with right_column:
        st.markdown("#### Score factors")

        factors = health_report.get(
            "factors",
            [],
        )

        if not factors:
            st.success(
                "No score deductions were applied."
            )
        else:
            for factor in factors:
                points = factor.get(
                    "points_deducted",
                    0,
                )

                reason = factor.get(
                    "reason",
                    "No explanation available.",
                )

                st.warning(
                    f"−{points} points: {reason}"
                )

    st.info(
        health_report.get(
            "disclaimer",
            (
                "This is an application-generated financial "
                "wellness score."
            ),
        )
    )


# -------------------------------------------------------------------
# Monthly spending comparison tab
# -------------------------------------------------------------------

with monthly_tab:
    if "error" in monthly_report:
        st.info(monthly_report["error"])

    else:
        comparison_columns = st.columns(3)

        comparison_columns[0].metric(
            label=(
                f"Previous month "
                f"({monthly_report['previous_month']})"
            ),
            value=format_rupees(
                monthly_report["previous_total"]
            ),
        )

        comparison_columns[1].metric(
            label=(
                f"Latest month "
                f"({monthly_report['current_month']})"
            ),
            value=format_rupees(
                monthly_report["current_total"]
            ),
        )

        comparison_columns[2].metric(
            label="Monthly change",
            value=format_rupees(
                monthly_report["amount_change"]
            ),
            delta=(
                f"{monthly_report['percentage_change']:+.2f}%"
            ),
            delta_color="inverse",
        )

        monthly_chart_dataframe = pd.DataFrame(
            {
                "Month": [
                    monthly_report[
                        "previous_month"
                    ],
                    monthly_report[
                        "current_month"
                    ],
                ],
                "Spending": [
                    monthly_report[
                        "previous_total"
                    ],
                    monthly_report[
                        "current_total"
                    ],
                ],
            }
        ).set_index("Month")

        st.bar_chart(
            monthly_chart_dataframe
        )

        largest_change = monthly_report.get(
            "largest_category_change",
            {},
        )

        if largest_change:
            st.markdown(
                "#### Largest category change"
            )

            st.write(
                f"**{largest_change.get('category', 'Unknown').title()}** "
                f"changed by "
                f"**{format_rupees(largest_change.get('change', 0))}**."
            )

        category_comparison = monthly_report.get(
            "category_comparison",
            [],
        )

        if category_comparison:
            category_dataframe = pd.DataFrame(
                category_comparison
            )

            category_dataframe = (
                category_dataframe.rename(
                    columns={
                        "category": "Category",
                        "previous_spending": (
                            "Previous Spending"
                        ),
                        "current_spending": (
                            "Current Spending"
                        ),
                        "change": "Change",
                    }
                )
            )

            st.dataframe(
                category_dataframe,
                use_container_width=True,
                hide_index=True,
            )


# -------------------------------------------------------------------
# Category budget alerts tab
# -------------------------------------------------------------------

with budget_tab:
    budget_items = budget_report.get(
        "budget_status",
        [],
    )

    if not budget_items:
        st.info(
            "Configure at least one budget above ₹0 "
            "to view budget alerts."
        )

    else:
        exceeded_count = budget_report.get(
            "exceeded_count",
            0,
        )

        near_limit_count = budget_report.get(
            "near_limit_count",
            0,
        )

        alert_columns = st.columns(3)

        alert_columns[0].metric(
            "Exceeded",
            exceeded_count,
        )

        alert_columns[1].metric(
            "Near limit",
            near_limit_count,
        )

        alert_columns[2].metric(
            "On track",
            sum(
                item.get("status") == "on_track"
                for item in budget_items
            ),
        )

        for item in budget_items:
            category = item.get(
                "category",
                "unknown",
            ).title()

            status = item.get(
                "status",
                "unknown",
            )

            spent = item.get(
                "spent",
                0,
            )

            budget = item.get(
                "budget",
                0,
            )

            percentage_used = item.get(
                "percentage_used",
                0,
            )

            remaining = item.get(
                "remaining",
                0,
            )

            st.markdown(
                f"#### {category}"
            )

            st.progress(
                min(
                    percentage_used / 100,
                    1.0,
                )
            )

            st.write(
                f"Spent **{format_rupees(spent)}** "
                f"out of **{format_rupees(budget)}** "
                f"({percentage_used:.2f}%)."
            )

            if status == "exceeded":
                st.error(
                    f"Budget exceeded by "
                    f"{format_rupees(abs(remaining))}."
                )

            elif status == "near_limit":
                st.warning(
                    f"Near the budget limit. "
                    f"{format_rupees(remaining)} remains."
                )

            else:
                st.success(
                    f"On track. "
                    f"{format_rupees(remaining)} remains."
                )

        budget_dataframe = pd.DataFrame(
            budget_items
        )

        budget_dataframe = budget_dataframe.rename(
            columns={
                "category": "Category",
                "budget": "Budget",
                "spent": "Spent",
                "remaining": "Remaining",
                "percentage_used": "Used %",
                "status": "Status",
            }
        )

        st.dataframe(
            budget_dataframe,
            use_container_width=True,
            hide_index=True,
        )


# -------------------------------------------------------------------
# Agent chat interface
# -------------------------------------------------------------------

st.divider()
st.subheader("Ask CardCheck AI")

st.write(
    "The agent can dynamically select tools for spending analysis, "
    "charge review, subscriptions, monthly comparison, budget alerts, "
    "and financial health scoring."
)

example_questions = [
    "How did my spending change compared with last month?",
    "Which category budgets have I exceeded?",
    "What is my financial health score and why?",
    "Was I charged twice anywhere?",
    "What subscriptions am I paying for?",
]

with st.expander(
    "Example questions",
    expanded=False,
):
    for example in example_questions:
        st.write(f"- {example}")


# Display existing conversation messages.
for message in st.session_state.messages:
    role = message.get(
        "role",
        "assistant",
    )

    content = message.get(
        "content",
        "",
    )

    with st.chat_message(role):
        st.write(content)

        if (
            role == "assistant"
            and message.get("trace")
        ):
            with st.expander(
                "View agent tool trace",
                expanded=False,
            ):
                display_agent_trace(
                    message["trace"]
                )


complete_review_prompt = """
Review my complete credit-card statement.

Use the available financial tools to analyze:

1. Overall spending
2. Possible duplicate, unusual, or fee-related transactions
3. Recurring subscriptions
4. Monthly spending changes
5. Category budget alerts
6. Financial health score

Give me a clear and prioritized action plan based only on verified
tool results. Do not describe possible duplicate transactions as
confirmed fraud.
"""


button_column, information_column = st.columns(
    [1, 2]
)

with button_column:
    complete_review_clicked = st.button(
        "Generate Complete Financial Review",
        type="primary",
        use_container_width=True,
    )

with information_column:
    st.caption(
        "This asks the agent to call multiple financial tools "
        "and combine their results."
    )


chat_question = st.chat_input(
    "Ask a question about your statement"
)

question: str | None = None
visible_user_message: str | None = None

if complete_review_clicked:
    question = complete_review_prompt

    visible_user_message = (
        "Generate a complete financial review."
    )

elif chat_question:
    question = chat_question
    visible_user_message = chat_question


# -------------------------------------------------------------------
# Process the user question
# -------------------------------------------------------------------

if question and visible_user_message:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": visible_user_message,
        }
    )

    with st.chat_message("user"):
        st.write(visible_user_message)

    if not mistral_api_key:
        missing_key_message = (
            "Mistral API key is missing. Add `MISTRAL_API_KEY` "
            "to your `.env` file or enter it in the sidebar."
        )

        with st.chat_message("assistant"):
            st.error(missing_key_message)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": missing_key_message,
                "trace": [],
            }
        )

    else:
        try:
            agent = create_cardcheck_agent(
                df=dataframe,
                budgets=budgets,
                current_bill=current_bill,
                credit_limit=credit_limit,
            )

            with st.chat_message("assistant"):
                with st.spinner(
                    "Analyzing your statement..."
                ):
                    result = ask_agent(
                        agent,
                        question,
                    )

                answer = result.get(
                    "answer",
                    "The agent did not return an answer.",
                )

                trace = result.get(
                    "trace",
                    [],
                )

                st.write(answer)

                with st.expander(
                    "View agent tool trace",
                    expanded=False,
                ):
                    display_agent_trace(trace)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "trace": trace,
                }
            )

        except Exception as error:
            error_message = (
                f"The agent could not complete the request: {error}"
            )

            with st.chat_message("assistant"):
                st.error(error_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "trace": [],
                }
            )