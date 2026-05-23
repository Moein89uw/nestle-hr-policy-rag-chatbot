#!/usr/bin/env python
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

QUESTIONS = [
    "Who is responsible for hiring decisions?",
    "What does the policy say about harassment and discrimination?",
    "What is included in total rewards?",
    "Who shares responsibility for training and development?",
]


def main() -> None:
    index_dir = Path("outputs/vector_index")
    subprocess.run(
        [sys.executable, "scripts/build_index.py", "--source", "data/sample/sample_hr_policy.txt", "--index-dir", str(index_dir)],
        check=True,
    )

    from hr_policy_chatbot import TfidfPolicyIndex, answer_from_retrieval

    index = TfidfPolicyIndex.load(index_dir)
    sample_answers = []
    for question in QUESTIONS:
        results = index.query(question, k=4)
        answer = answer_from_retrieval(question, results)
        sample_answers.append({"question": question, "answer": answer})

    Path("outputs/sample_runs").mkdir(parents=True, exist_ok=True)
    Path("outputs/sample_runs/sample_answers.json").write_text(json.dumps(sample_answers, indent=2), encoding="utf-8")

    report_lines = ["# Sample HR Policy Chatbot Run", ""]
    for item in sample_answers:
        report_lines.append(f"## {item['question']}")
        report_lines.append("")
        report_lines.append(item["answer"])
        report_lines.append("")
    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    Path("outputs/reports/sample_run_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Wrote outputs/sample_runs/sample_answers.json and outputs/reports/sample_run_report.md")


if __name__ == "__main__":
    main()
