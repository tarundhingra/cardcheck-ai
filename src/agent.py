from __future__ import annotations

import os

import pandas as pd
from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI

from src.tools import create_financial_tools


SYSTEM_PROMPT = """
You are CardCheck AI, a credit-card statement review assistant.

Rules:

1. Use the available tools for all financial calculations.
2. Never invent transactions, amounts, merchants, or totals.
3. Do not calculate financial values yourself.
4. Describe duplicate or unusual transactions as items requiring review,
   not as confirmed fraud.
5. Do not make payments or claim to contact a bank.
6. Explain results clearly using Indian rupees.
7. Give practical and concise recommendations.

When the user asks for a complete statement review, call all relevant tools.
"""


def create_cardcheck_agent(df: pd.DataFrame):
    """Create the CardCheck AI agent."""

    api_key = os.getenv(
        "MISTRAL_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is not configured."
        )

    tools = create_financial_tools(df)

    model = ChatMistralAI(
        model=os.getenv(
            "MISTRAL_MODEL",
            "mistral-small-latest",
        ),
        temperature=0,
        max_retries=2,
    )

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


def ask_agent(agent, question: str) -> str:
    """Send the user's question to the agent."""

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

    final_message = result["messages"][-1]

    content = final_message.content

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