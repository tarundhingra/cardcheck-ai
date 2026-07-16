from __future__ import annotations

import json

import pandas as pd
from langchain.tools import tool

from src.analytics import (
    detect_subscriptions,
    get_spending_summary,
    review_charges,
)


def create_financial_tools(
    df: pd.DataFrame,
) -> list:
    """Create financial tools using uploaded transactions."""

    @tool
    def spending_summary() -> str:
        """
        Calculate total spending, category totals, merchant totals,
        average transaction, and highest transaction.

        Use this tool for questions about overall spending,
        categories, merchants, or highest expenses.
        """

        result = get_spending_summary(df)

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )

    @tool
    def charge_review() -> str:
        """
        Review transactions for possible duplicate charges,
        unusually high transactions, and fee-related charges.

        Use this tool when the user asks about duplicate,
        repeated, unusual, suspicious, or fee-related transactions.
        """

        result = review_charges(df)

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )

    @tool
    def subscription_review() -> str:
        """
        Identify possible recurring subscriptions and estimate
        their monthly and annual costs.

        Use this tool for questions about subscriptions,
        recurring payments, memberships, or services.
        """

        result = detect_subscriptions(df)

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )

    return [
        spending_summary,
        charge_review,
        subscription_review,
    ]