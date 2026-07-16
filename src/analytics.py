from __future__ import annotations

import pandas as pd


def get_spending_summary(df: pd.DataFrame) -> dict:
    """Calculate basic spending statistics."""

    if df.empty:
        return {"error": "No transactions are available."}

    category_totals = (
        df.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
        .to_dict()
    )

    merchant_totals = (
        df.groupby("merchant")["amount"]
        .sum()
        .sort_values(ascending=False)
        .to_dict()
    )

    highest_transaction = df.loc[df["amount"].idxmax()]

    return {
        "total_spending": round(float(df["amount"].sum()), 2),
        "average_transaction": round(float(df["amount"].mean()), 2),
        "transaction_count": int(len(df)),
        "category_totals": category_totals,
        "merchant_totals": merchant_totals,
        "highest_transaction": {
            "date": str(highest_transaction["date"]),
            "merchant": highest_transaction["merchant"],
            "amount": float(highest_transaction["amount"]),
            "category": highest_transaction["category"],
        },
    }


def review_charges(df: pd.DataFrame) -> dict:
    """Find possible duplicate, unusual and fee-related transactions."""

    if df.empty:
        return {"error": "No transactions are available."}

    duplicate_columns = ["date", "merchant", "amount"]

    duplicates = df[
        df.duplicated(subset=duplicate_columns, keep=False)
    ].sort_values(duplicate_columns)

    average = float(df["amount"].mean())
    standard_deviation = float(df["amount"].std(ddof=0))
    unusual_threshold = average + (2 * standard_deviation)

    unusual = df[df["amount"] > unusual_threshold]

    fee_keywords = r"late fee|interest|finance charge|annual fee"
    fees = df[
        df["merchant"].str.contains(
            fee_keywords,
            case=False,
            na=False,
            regex=True,
        )
    ]

    return {
        "possible_duplicates": duplicates.to_dict(orient="records"),
        "unusual_transactions": unusual.to_dict(orient="records"),
        "fee_transactions": fees.to_dict(orient="records"),
        "unusual_threshold": round(unusual_threshold, 2),
    }


def detect_subscriptions(df: pd.DataFrame) -> dict:
    """Find known recurring subscription merchants."""

    subscription_merchants = {
        "netflix",
        "spotify",
        "youtube premium",
        "amazon prime",
        "hotstar",
        "canva",
        "notion",
    }

    subscriptions = df[
        df["merchant"].str.lower().isin(subscription_merchants)
    ]

    if subscriptions.empty:
        return {
            "subscriptions": [],
            "estimated_monthly_cost": 0,
            "estimated_annual_cost": 0,
        }

    latest_subscriptions = (
        subscriptions.sort_values("date")
        .groupby("merchant", as_index=False)
        .tail(1)
    )

    monthly_cost = float(latest_subscriptions["amount"].sum())

    return {
        "subscriptions": latest_subscriptions.to_dict(orient="records"),
        "estimated_monthly_cost": round(monthly_cost, 2),
        "estimated_annual_cost": round(monthly_cost * 12, 2),
    }

def compare_monthly_spending(df: pd.DataFrame) -> dict:
    """
    Compare the latest month in the dataset with the previous month.

    Returns total spending changes and category-wise changes.
    """

    if df.empty:
        return {"error": "No transactions are available."}

    data = df.copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data["category"] = (
        data["category"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data = data.dropna(subset=["date", "amount"])

    if data.empty:
        return {"error": "No valid transactions are available."}

    data["month"] = data["date"].dt.to_period("M")

    available_months = sorted(data["month"].unique())

    if len(available_months) < 2:
        return {
            "error": (
                "At least two months of transaction data are required "
                "for comparison."
            )
        }

    previous_month = available_months[-2]
    current_month = available_months[-1]

    previous_data = data[data["month"] == previous_month]
    current_data = data[data["month"] == current_month]

    previous_total = float(previous_data["amount"].sum())
    current_total = float(current_data["amount"].sum())

    amount_change = current_total - previous_total

    percentage_change = (
        (amount_change / previous_total) * 100
        if previous_total > 0
        else 0
    )

    previous_categories = (
        previous_data.groupby("category")["amount"]
        .sum()
        .rename("previous_spending")
    )

    current_categories = (
        current_data.groupby("category")["amount"]
        .sum()
        .rename("current_spending")
    )

    category_comparison = pd.concat(
        [previous_categories, current_categories],
        axis=1,
    ).fillna(0)

    category_comparison["change"] = (
        category_comparison["current_spending"]
        - category_comparison["previous_spending"]
    )

    category_records = []

    for category, row in category_comparison.iterrows():
        category_records.append(
            {
                "category": category,
                "previous_spending": round(
                    float(row["previous_spending"]),
                    2,
                ),
                "current_spending": round(
                    float(row["current_spending"]),
                    2,
                ),
                "change": round(float(row["change"]), 2),
            }
        )

    largest_category_change = max(
        category_records,
        key=lambda item: item["change"],
    )

    return {
        "previous_month": str(previous_month),
        "current_month": str(current_month),
        "previous_total": round(previous_total, 2),
        "current_total": round(current_total, 2),
        "amount_change": round(amount_change, 2),
        "percentage_change": round(percentage_change, 2),
        "direction": (
            "increase"
            if amount_change > 0
            else "decrease"
            if amount_change < 0
            else "no_change"
        ),
        "largest_category_change": largest_category_change,
        "category_comparison": category_records,
    }

def check_category_budgets(
    df: pd.DataFrame,
    budgets: dict[str, float],
) -> dict:
    """
    Compare latest-month category spending against user budgets.
    """

    if df.empty:
        return {"error": "No transactions are available."}

    valid_budgets = {
        str(category).strip().lower(): float(amount)
        for category, amount in budgets.items()
        if float(amount) > 0
    }

    if not valid_budgets:
        return {
            "error": "No category budgets have been configured.",
            "budget_status": [],
            "exceeded_count": 0,
            "near_limit_count": 0,
        }

    data = df.copy()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data["category"] = (
        data["category"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data = data.dropna(subset=["date", "amount"])

    if data.empty:
        return {"error": "No valid transactions are available."}

    data["month"] = data["date"].dt.to_period("M")
    latest_month = data["month"].max()

    latest_month_data = data[data["month"] == latest_month]

    category_spending = (
        latest_month_data.groupby("category")["amount"]
        .sum()
        .to_dict()
    )

    results = []

    for category, budget in valid_budgets.items():
        spent = float(category_spending.get(category, 0))
        remaining = budget - spent

        percentage_used = (
            (spent / budget) * 100
            if budget > 0
            else 0
        )

        if percentage_used >= 100:
            status = "exceeded"
        elif percentage_used >= 80:
            status = "near_limit"
        else:
            status = "on_track"

        results.append(
            {
                "category": category,
                "budget": round(budget, 2),
                "spent": round(spent, 2),
                "remaining": round(remaining, 2),
                "percentage_used": round(percentage_used, 2),
                "status": status,
            }
        )

    return {
        "month": str(latest_month),
        "budget_status": results,
        "exceeded_count": sum(
            item["status"] == "exceeded"
            for item in results
        ),
        "near_limit_count": sum(
            item["status"] == "near_limit"
            for item in results
        ),
    }

def calculate_financial_health_score(
    df: pd.DataFrame,
    budgets: dict[str, float],
    current_bill: float,
    credit_limit: float,
) -> dict:
    """
    Calculate a transparent application health score out of 100.

    This is not a credit bureau score or CIBIL score.
    """

    if credit_limit <= 0:
        return {
            "error": "Credit limit must be greater than zero."
        }

    charge_report = review_charges(df)
    subscription_report = detect_subscriptions(df)
    budget_report = check_category_budgets(df, budgets)
    monthly_report = compare_monthly_spending(df)

    score = 100
    factors = []

    def apply_penalty(points: int, reason: str) -> None:
        nonlocal score

        score -= points

        factors.append(
            {
                "points_deducted": points,
                "reason": reason,
            }
        )

    possible_duplicates = charge_report.get(
        "possible_duplicates",
        [],
    )

    fee_transactions = charge_report.get(
        "fee_transactions",
        [],
    )

    if possible_duplicates:
        apply_penalty(
            10,
            "One or more possible duplicate charges require review.",
        )

    if fee_transactions:
        apply_penalty(
            15,
            "A fee, interest charge, or finance charge was found.",
        )

    exceeded_budget_count = budget_report.get(
        "exceeded_count",
        0,
    )

    if exceeded_budget_count > 0:
        budget_penalty = min(
            exceeded_budget_count * 10,
            20,
        )

        apply_penalty(
            budget_penalty,
            f"{exceeded_budget_count} category budget(s) were exceeded.",
        )

    utilization = (current_bill / credit_limit) * 100

    if utilization >= 75:
        apply_penalty(
            25,
            "Credit utilization is at least 75%.",
        )
    elif utilization >= 50:
        apply_penalty(
            15,
            "Credit utilization is at least 50%.",
        )
    elif utilization >= 30:
        apply_penalty(
            5,
            "Credit utilization is above 30%.",
        )

    monthly_subscription_cost = float(
        subscription_report.get(
            "estimated_monthly_cost",
            0,
        )
    )

    if monthly_subscription_cost > 2000:
        apply_penalty(
            5,
            "Estimated monthly subscription spending exceeds ₹2,000.",
        )

    monthly_change = monthly_report.get(
        "percentage_change",
        0,
    )

    if monthly_change > 25:
        apply_penalty(
            10,
            "Monthly spending increased by more than 25%.",
        )

    final_score = max(score, 0)

    if final_score >= 85:
        rating = "excellent"
    elif final_score >= 70:
        rating = "good"
    elif final_score >= 50:
        rating = "needs_attention"
    else:
        rating = "high_attention"

    return {
        "score": final_score,
        "maximum_score": 100,
        "rating": rating,
        "credit_utilization_percent": round(utilization, 2),
        "monthly_subscription_cost": round(
            monthly_subscription_cost,
            2,
        ),
        "factors": factors,
        "disclaimer": (
            "This is an application-generated financial wellness score. "
            "It is not a CIBIL score or official credit score."
        ),
    }

