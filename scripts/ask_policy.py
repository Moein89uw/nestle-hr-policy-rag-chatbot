#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from hr_policy_chatbot import TfidfPolicyIndex, answer_from_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a question against a built local HR policy index.")
    parser.add_argument("--index-dir", default="outputs/vector_index")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    index = TfidfPolicyIndex.load(args.index_dir)
    results = index.query(args.question, k=args.top_k)
    print(answer_from_retrieval(args.question, results))


if __name__ == "__main__":
    main()
