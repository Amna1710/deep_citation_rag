
from typing import Optional, TypedDict

from langchain_core.documents import Document

from deep_citation_rag.generation.answer_models import (
    AnswerGenerationResult,
)


class RAGState(TypedDict, total=False):
    """Shared state for the Deep Citation RAG workflow."""

    # User input
    question: str
    top_k: Optional[int]
    filters: Optional[dict]

    # Retrieval output
    documents: list[Document]
    retrieval_count: int

    # Generation output
    answer_result: AnswerGenerationResult

    # Final response fields
    answer: str
    citations: list[dict]
    citation_panel: list[dict]
    insufficient_evidence: bool
