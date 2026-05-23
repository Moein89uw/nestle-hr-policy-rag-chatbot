# Project brief

The project asks for an AI-powered HR assistant that answers user questions using an HR policy PDF. The assignment workflow includes loading a PDF, splitting it into chunks, converting text chunks into vector representations, retrieving relevant passages, producing grounded answers, and building a user-facing Gradio chatbot interface.

The original assignment specifically references PDF loading with `PyPDFLoader`, vector storage using Chroma, OpenAI embeddings, GPT-3.5 Turbo for answer generation, prompt templates, and Gradio for the chatbot UI.

This GitHub version keeps that architecture but makes the repo reproducible without exposing an API key or redistributing the full policy PDF. It provides:

- a local TF-IDF retrieval baseline that runs without paid APIs;
- optional OpenAI/Chroma scripts for the full RAG workflow;
- a Gradio interface;
- sample policy text for tests and demo runs;
- instructions for adding the real policy PDF locally.
