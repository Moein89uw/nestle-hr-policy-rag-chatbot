#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hr_policy_chatbot import load_document, chunk_pages, TfidfPolicyIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local TF-IDF retrieval index for an HR policy document.")
    parser.add_argument("--source", default="data/sample/sample_hr_policy.txt", help="Path to PDF or TXT policy document.")
    parser.add_argument("--index-dir", default="outputs/vector_index", help="Directory where the index will be saved.")
    parser.add_argument("--chunk-size-words", type=int, default=180)
    parser.add_argument("--overlap-words", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pages = load_document(args.source)
    chunks = chunk_pages(pages, chunk_size_words=args.chunk_size_words, overlap_words=args.overlap_words)
    index = TfidfPolicyIndex().build(chunks)
    index.save(args.index_dir)

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    report = {
        "source": args.source,
        "page_or_section_count": len(pages),
        "chunk_count": len(chunks),
        "index_dir": args.index_dir,
    }
    Path("outputs/reports/index_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
