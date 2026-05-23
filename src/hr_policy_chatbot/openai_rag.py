from __future__ import annotations

import os
from pathlib import Path


def require_openai_key() -> str:
    """Read OPENAI_API_KEY from the environment.

    The repo intentionally avoids interactive API-key input so credentials do
    not end up in notebooks, shell history, or committed files.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in your environment before using OpenAI mode.")
    return api_key


def answer_with_openai(question: str, context: str, model: str = "gpt-3.5-turbo") -> str:
    """Generate a grounded answer with OpenAI Chat Completions."""
    from openai import OpenAI

    client = OpenAI(api_key=require_openai_key())
    messages = [
        {
            "role": "system",
            "content": (
                "You are an HR policy assistant. Answer only using the provided context. "
                "If the answer is not in the context, say that you do not know based on the policy document. "
                "Keep the answer concise and include no unsupported claims."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        },
    ]
    response = client.chat.completions.create(model=model, messages=messages, temperature=0.1)
    return response.choices[0].message.content.strip()
