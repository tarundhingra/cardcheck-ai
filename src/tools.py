from __future__ import annotations

import json

import pandas as pd
from langchain.tools import tool

from src.analytics import (
    calculate_financial_health_score,
    check_category_budgets,
    compare_monthly_spending,
    detect_subscriptions,
    get_spending_summary,
    review_charges,
)


def create_financial_tools(
    df: pd.DataFrame,
    budgets: dict[str, float],
    current_bill: float,credit_limit: float,) -> list:
    """Create tools that have access to the uploaded transaction data."""

    @tool
    def spending_summary() -> str:
        """
        Calculate the user's total spending, category totals, merchant totals,
        average transaction and highest transaction.

        Use this tool for questions about spending patterns, categories,
        merchants or general spending summaries.
        """
        result = get_spending_summary(df)
        return json.dumps(result, default=str)

    @tool
    def charge_review() -> str:
        """
        Review transactions for possible duplicate charges, unusually high
        transactions and fee-related charges.

        Use this tool when the user asks about duplicate, suspicious, unusual,
        repeated or fee-related transactions.
        """
        result = review_charges(df)
        return json.dumps(result, default=str)

    @tool
    def subscription_review() -> str:
        """
        Identify possible recurring subscriptions and estimate their monthly
        and annual cost.

        Use this tool when the user asks about subscriptions, recurring
        payments or services that may be cancelled.
        """
        result = detect_subscriptions(df)
        return json.dumps(result, default=str)




    @tool
    def monthly_spending_comparison() -> str:
        """
        Compare spending in the latest month with the previous month.

        Use this tool when the user asks whether spending increased,
        decreased, changed between months, or which category changed most.
        """
        result = compare_monthly_spending(df)

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )

    @tool
    def category_budget_alerts() -> str:
        """
        Check the user's latest-month category spending against their
        configured budgets.

        Use this tool for questions about budgets, limits, overspending,
        remaining category budgets, or categories near their limits.
        """
        result = check_category_budgets(
            df=df,
            budgets=budgets,
        )

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )

    @tool
    def financial_health_score() -> str:
        """
        Calculate a transparent financial wellness score from transaction
        findings, category budgets, spending changes, subscriptions,
        current bill, and credit utilization.

        Use this tool when the user asks for a health score, wellness score,
        overall financial condition, or complete review. This is not a
        CIBIL score or official credit score.
        """
        result = calculate_financial_health_score(
            df=df,
            budgets=budgets,
            current_bill=current_bill,
            credit_limit=credit_limit,
        )

        return json.dumps(
            result,
            default=str,
            ensure_ascii=False,
        )
    

    return [
        spending_summary,
        charge_review,
        subscription_review,
        monthly_spending_comparison,
        category_budget_alerts,
        financial_health_score,
    ]