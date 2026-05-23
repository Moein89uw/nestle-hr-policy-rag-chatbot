#!/usr/bin/env python
from __future__ import annotations

import argparse

from hr_policy_chatbot import TfidfPolicyIndex
from hr_policy_chatbot.openai_rag import answer_with_openai


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a question using local retrieval and OpenAI answer generation.")
    parser.add_argument("--index-dir", default="outputs/vector_index")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", default="gpt-3.5-turbo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = TfidfPolicyIndex.load(args.index_dir)
    results = index.query(args.question, k=args.top_k)
    context = "\n\n---\n\n".join(f"[Page {r['page']}]\n{r['text']}" for r in results)
    answer = answer_with_openai(args.question, context=context, model=args.model)
    pages = ", ".join(f"p.{r['page']}" for r in results)
    print(f"{answer}\n\nSources: {pages}")


if __name__ == "__main__":
    main()
