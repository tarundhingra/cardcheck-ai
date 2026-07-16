from __future__ import annotations

import pandas as pd
from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from src.tools import create_financial_tools


SYSTEM_PROMPT = """
You are CardCheck AI, a credit-card statement review assistant.

Rules:
1. Use the available tools for every financial calculation.
2. Never calculate totals, percentages, budgets, or scores yourself.
3. Never invent transactions, categories, or monetary values.
4. Describe duplicate and unusual charges as items requiring review,
   not as confirmed fraud.
5. The financial health score is an internal wellness score. It is not
   a CIBIL score, bureau score, or official credit score.
6. Do not make payments or claim that you contacted a bank.
7. Use Indian rupees when explaining monetary values.
8. Give clear and prioritized actions.

For a complete financial review, call:
- spending_summary
- charge_review
- subscription_review
- monthly_spending_comparison
- category_budget_alerts
- financial_health_score

After calling the required tools, combine only the verified tool outputs
into the final answer.
"""


def create_cardcheck_agent(
    df: pd.DataFrame,
    budgets: dict[str, float],
    current_bill: float,
    credit_limit: float,
):
    tools = create_financial_tools(
        df=df,
        budgets=budgets,
        current_bill=current_bill,
        credit_limit=credit_limit,
    )

    model = ChatMistralAI(
        model="mistral-small-latest",
        temperature=0,
        max_retries=2,
    )

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

def _message_content_to_text(content: Any) -> str:
    """Convert LangChain message content into readable text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, dict):
                text = item.get("text")

                if text:
                    text_parts.append(str(text))
            else:
                text_parts.append(str(item))

        return "\n".join(text_parts)

    return str(content)

def extract_tool_trace(messages: list) -> list[dict]:
    """
    Extract visible tool activity.

    This returns tool names, arguments and result previews.
    It does not expose hidden model reasoning.
    """

    trace = []

    for message in messages:
        if isinstance(message, AIMessage):
            tool_calls = getattr(
                message,
                "tool_calls",
                [],
            )

            for tool_call in tool_calls:
                trace.append(
                    {
                        "event": "tool_call",
                        "tool": tool_call.get(
                            "name",
                            "unknown_tool",
                        ),
                        "arguments": tool_call.get(
                            "args",
                            {},
                        ),
                    }
                )

        elif isinstance(message, ToolMessage):
            content = _message_content_to_text(
                message.content
            )

            trace.append(
                {
                    "event": "tool_result",
                    "tool": (
                        getattr(message, "name", None)
                        or "tool"
                    ),
                    "result_preview": content[:500],
                }
            )

    return trace


def ask_agent(agent, question: str) -> dict:
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        }
    )

    messages = result["messages"]

    final_answer = _message_content_to_text(
        messages[-1].content
    )

    return {
        "answer": final_answer,
        "trace": extract_tool_trace(messages),
    }