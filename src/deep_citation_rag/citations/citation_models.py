
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class CitationRecord(BaseModel):
    """
    Represents one traceable citation to a retrieved document chunk.

    Stores source metadata, the exact supporting passage,
    and its character offsets in the original document.
    """

    citation_id: str = Field(
        description="Citation reference, such as 1."
    )

    source: str = Field(
        description="Original document source name."
    )

    source_path: Optional[str] = Field(
        default=None,
        description="Original document path."
    )

    document_title: Optional[str] = Field(
        default=None,
        description="Title of the original document."
    )

    file_type: Optional[str] = Field(
        default=None,
        description="Document file type, such as PDF or DOCX."
    )

    page_number: Optional[int] = Field(
        default=None,
        ge=1,
        description="Original document page number, when available."
    )

    section: Optional[str] = Field(
        default=None,
        description="Document section containing the cited passage."
    )

    chunk_id: Optional[str] = Field(
        default=None,
        description="Unique identifier of the retrieved chunk."
    )

    chunk_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Position of the chunk in the document."
    )

    start_offset: Optional[int] = Field(
        default=None,
        ge=0,
        description="Starting character offset in the original document."
    )

    end_offset: Optional[int] = Field(
        default=None,
        ge=0,
        description="Ending character offset in the original document."
    )

    snippet: str = Field(
        default="",
        description="Exact supporting text extracted from the source."
    )

    vector_distance: Optional[float] = Field(
        default=None,
        description="Vector similarity distance from retrieval."
    )

    rerank_score: Optional[float] = Field(
        default=None,
        description="Relevance score assigned by the reranker."
    )

    @model_validator(mode="after")
    def validate_offsets(self):
        """
        Ensure character offsets describe a valid range.
        """

        if (
            self.start_offset is not None
            and self.end_offset is not None
            and self.end_offset <= self.start_offset
        ):
            raise ValueError(
                "end_offset must be greater than start_offset."
            )

        return self


class CitationPanel(BaseModel):
    """
    Collection of citations associated with an answer.
    """

    citations: list[CitationRecord] = Field(
        default_factory=list,
        description="Verified citations associated with the answer."
    )

    @property
    def total_citations(self) -> int:
        """Return the total number of citations."""

        return len(self.citations)
