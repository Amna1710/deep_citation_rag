
from typing import Any, Optional

from pydantic import BaseModel, Field


class IngestionResponse(BaseModel):

    directory: Optional[str] = None
    file: Optional[str] = None
    status: Optional[str] = None

    total_files: int = 0
    successful_files: int = 0
    failed_files: int = 0
    skipped_files: int = 0
    unchanged_files: int = 0

    loaded_sections: int = 0
    chunks_created: int = 0
    chunks_stored: int = 0

    total_chunks_created: int = 0
    total_chunks_stored: int = 0

    document_ids: list[str] = Field(
        default_factory=list
    )

    results: list[dict[str, Any]] = Field(
        default_factory=list
    )

    reason: Optional[str] = None
    error: Optional[str] = None


class DocumentStatsResponse(BaseModel):

    documents_directory: str
    total_files: int
    total_chunks: int
    collection_name: str


class DocumentDeleteResponse(BaseModel):

    filename: str
    deleted: bool
    message: str


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=5000,
        description="Question to ask the RAG system.",
    )

    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of retrieved chunks to use.",
    )

    filters: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional ChromaDB metadata filters.",
    )


class ChatResponse(BaseModel):

    # Original response fields — retained for compatibility.
    question: str
    answer: str
    insufficient_evidence: bool
    retrieval_count: int

    citations: list[dict[str, Any]] = Field(
        default_factory=list
    )

    citation_panel: list[dict[str, Any]] = Field(
        default_factory=list
    )

    # Multi-query retrieval information.
    sub_queries: list[str] = Field(
        default_factory=list,
        description=(
            "Focused sub-questions generated "
            "from the original question."
        ),
    )

    # Evidence assessment for each sub-question.
    evidence_assessment: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Evidence support status for each sub-question."
        ),
    )

    # Aggregate evidence coverage.
    evidence_coverage_summary: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Summary of evidence coverage across sub-questions."
        ),
    )

    # Answer/source comparison score.
    comparison_score: Optional[int] = Field(
        default=None,
        ge=0,
        le=10,
        description=(
            "LLM-based answer quality score from 0 to 10, "
            "evaluated against the original question and "
            "highest-ranked source passage."
        ),
    )


class HealthResponse(BaseModel):

    status: str
    application: str
