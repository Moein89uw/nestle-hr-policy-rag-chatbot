# HR Policy RAG Chatbot

This repository contains a retrieval-augmented generation (RAG) chatbot project for answering questions from an HR policy document. The original assignment was framed around Nestle's HR policy PDF and asked for PDF loading, text chunking, vector representations, answer retrieval, prompt design, and a Gradio chatbot interface.

The GitHub version is built to be reproducible and safe to publish:

- it includes a local TF-IDF retrieval baseline that runs without paid APIs;
- it includes optional OpenAI answer generation for a fuller RAG workflow;
- it includes a Gradio chatbot interface;
- it does not commit API keys;
- it does not redistribute the full policy PDF.

## Why the PDF is not included

The original policy PDF is a copyrighted policy document. Keep it local and place it at:

```text
data/raw/the_nestle_hr_policy_pdf_2012.pdf
```

The repo includes a small synthetic sample file for tests and demos:

```text
data/sample/sample_hr_policy.txt
```

## Repository structure

```text
nestle-hr-policy-rag-chatbot/
  data/
    raw/                         # local-only PDF location
    sample/                      # synthetic sample text
  docs/
    archive/                     # original notebook and assignment brief
    data_handling.md
    project_brief.md
  notebooks/
    hr_policy_rag_chatbot.ipynb
  outputs/
    reports/
    sample_runs/
  scripts/
    build_index.py
    ask_policy.py
    ask_policy_openai_optional.py
    launch_app.py
    run_demo.py
  src/hr_policy_chatbot/
  tests/
```

## Quick start

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install -e .
```

Run the demo with the sample policy text:

```bash
python scripts/run_demo.py
```

Ask a question from the built sample index:

```bash
python scripts/ask_policy.py --question "What is included in total rewards?"
```

Launch the local Gradio chatbot:

```bash
python scripts/launch_app.py
```

## Run with the real policy PDF

Place the PDF locally:

```text
data/raw/the_nestle_hr_policy_pdf_2012.pdf
```

Build the retrieval index:

```bash
python scripts/build_index.py --source data/raw/the_nestle_hr_policy_pdf_2012.pdf
```

Ask a question:

```bash
python scripts/ask_policy.py --question "Who makes people-related decisions: HR or line managers?"
```

Launch the chatbot:

```bash
python scripts/launch_app.py
```

## Optional OpenAI mode

The default workflow does not need OpenAI. To use OpenAI for answer generation after local retrieval:

```bash
pip install -r requirements-openai.txt
export OPENAI_API_KEY="your_key_here"
python scripts/ask_policy_openai_optional.py --question "What does the policy say about learning and development?"
```

Do not put your API key in a notebook or commit it to GitHub.

## Methodology

1. Load a PDF or text file.
2. Normalize extracted text.
3. Split text into overlapping chunks.
4. Build a vector index over the chunks.
5. Retrieve the most relevant chunks for each user question.
6. Generate a grounded answer with page citations.
7. Provide a Gradio UI for user interaction.

## Notes on the local baseline

The local baseline uses `TfidfVectorizer` instead of OpenAI embeddings. This is intentional: it keeps the repository runnable without paid services and allows tests to pass in a clean environment. For production use, an embedding model and vector database such as OpenAI embeddings plus Chroma can replace the local baseline.

## Testing

```bash
pytest
```

## License

The code in this repository is released under the MIT License. The original policy PDF is not included and remains subject to its own ownership and usage restrictions.
