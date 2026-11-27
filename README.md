
# Deep Citation RAG

A Retrieval-Augmented Generation demo that provides
answers with precise, verifiable source citations.

## Features

- PDF, HTML, and Markdown ingestion
- Metadata-aware text chunking
- Embedding generation
- ChromaDB vector indexing
- Configurable top-k retrieval
- Optional cross-encoder reranking
- Gemini-based answer generation
- Inline numbered citations
- Exact source passage display
- Retrieval and generation observability
- Evaluation notebook

## Technology Stack

- Python 3.12
- LangChain
- Gemini
- Sentence Transformers
- ChromaDB
- Streamlit

## Setup

Create a virtual environment:

    py -3.12 -m venv ai_venv

Activate it:

    .\ai_venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Install the project:

    python -m pip install -e .

Configure environment variables:

    Copy-Item .env.example .env

Add your Gemini API key to `.env`.

## Configuration Check

    python -m deep_citation_rag.main

## Project Status

Phase 1: Project setup and configuration.
