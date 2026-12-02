
from typing import Optional, TypedDict

from langchain_core.documents import Document

from deep_citation_rag.generation.answer_models import (
    AnswerGenerationResult,
)


class RAGState(TypedDict, total=False):

    question: str
    top_k: Optional[int]
    filters: Optional[dict]

    sub_queries: list[str]

    documents: list[Document]
    retrieval_count: int

    evidence_assessment: list[dict]
    evidence_coverage_summary: dict

    answer_result: AnswerGenerationResult
    generation_question: str

    answer: str
    citations: list[dict]
    citation_panel: list[dict]

    insufficient_evidence: bool

    # Optional answer/source comparison score (0-10).
    comparison_score: Optional[int]
