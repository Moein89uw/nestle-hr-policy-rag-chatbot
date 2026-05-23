#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr

from hr_policy_chatbot import TfidfPolicyIndex, answer_from_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch a local Gradio HR policy chatbot.")
    parser.add_argument("--index-dir", default="outputs/vector_index")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = TfidfPolicyIndex.load(args.index_dir)

    def chat_fn(message: str, history):
        results = index.query(message, k=4)
        return answer_from_retrieval(message, results)

    demo = gr.ChatInterface(
        fn=chat_fn,
        title="HR Policy RAG Chatbot",
        description=(
            "Ask questions about the indexed HR policy document. The default mode uses "
            "local TF-IDF retrieval and extractive answers so it runs without API keys."
        ),
        examples=[
            "Who is responsible for hiring decisions?",
            "What does the policy say about harassment and discrimination?",
            "What is included in total rewards?",
            "Who shares responsibility for training and development?",
        ],
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
