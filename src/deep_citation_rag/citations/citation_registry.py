
import hashlib
from typing import Optional

from langchain_core.documents import Document

from deep_citation_rag.citations.citation_models import (
    CitationPanel,
    CitationRecord,
)


class CitationRegistry:
    """
    Assigns citation references to retrieved LangChain Documents.

    Responsibilities:
    - Assign unique citation IDs.
    - Prevent duplicate chunk citations.
    - Preserve source metadata.
    - Maintain document-to-citation mappings.
    - Provide citation records and citation panels.
    """

    def __init__(self):

        self._citations: dict[str, CitationRecord] = {}

        self._chunk_to_citation: dict[str, str] = {}

    # --------------------------------------------------
    # UNIQUE CHUNK IDENTIFICATION
    # --------------------------------------------------

    @staticmethod
    def _create_unique_key(
        document: Document,
    ) -> str:
        """
        Create a unique key for a retrieved document chunk.

        Prefer chunk_id combined with source_path.
        Fall back to a SHA-256 content hash when chunk_id is missing.
        """

        metadata = document.metadata or {}

        chunk_id = metadata.get("chunk_id")

        source_path = (
            metadata.get("source_path")
            or metadata.get("source")
            or "unknown"
        )

        if chunk_id:

            return (
                f"{source_path}|{chunk_id}"
            )

        # Generate a deterministic hash from the content.
        content_hash = hashlib.sha256(
            document.page_content.encode("utf-8")
        ).hexdigest()

        return (
            f"{source_path}|{content_hash}"
        )

    # --------------------------------------------------
    # METADATA CONVERSION
    # --------------------------------------------------

    @staticmethod
    def _optional_int(value) -> Optional[int]:
        """Safely convert metadata values to integers."""

        if value is None:
            return None

        try:
            return int(value)

        except (TypeError, ValueError):
            return None

    @staticmethod
    def _optional_float(value) -> Optional[float]:
        """Safely convert metadata values to floats."""

        if value is None:
            return None

        try:
            return float(value)

        except (TypeError, ValueError):
            return None

    # --------------------------------------------------
    # REGISTER DOCUMENT
    # --------------------------------------------------

    def register(
        self,
        document: Document,
    ) -> CitationRecord:
        """
        Register a retrieved document and assign a citation ID.

        If the same chunk is already registered, return its existing
        citation record instead of creating a duplicate.
        """

        metadata = document.metadata or {}

        unique_key = self._create_unique_key(
            document
        )

        # ----------------------------------------------
        # CHECK FOR DUPLICATE CHUNK
        # ----------------------------------------------

        existing_citation_id = self._chunk_to_citation.get(
            unique_key
        )

        if existing_citation_id is not None:

            return self._citations[existing_citation_id]

        # ----------------------------------------------
        # ASSIGN CITATION ID
        # ----------------------------------------------

        citation_id = str(
            len(self._citations) + 1
        )

        chunk_id = metadata.get("chunk_id")

        # ----------------------------------------------
        # CREATE CITATION RECORD
        # ----------------------------------------------

        record = CitationRecord(
            citation_id=citation_id,

            source=metadata.get(
                "source",
                "Unknown source",
            ),

            source_path=metadata.get(
                "source_path"
            ),

            document_title=metadata.get(
                "document_title"
            ),

            file_type=metadata.get(
                "file_type"
            ),

            page_number=self._optional_int(
                metadata.get("page_number")
            ),

            section=metadata.get(
                "section"
            ),

            chunk_id=chunk_id,

            chunk_index=self._optional_int(
                metadata.get("chunk_index")
            ),

            start_offset=self._optional_int(
                metadata.get("start_offset")
            ),

            end_offset=self._optional_int(
                metadata.get("end_offset")
            ),

            snippet=document.page_content,

            vector_distance=self._optional_float(
                metadata.get("vector_distance")
            ),

            rerank_score=self._optional_float(
                metadata.get("rerank_score")
            ),
        )

        # ----------------------------------------------
        # STORE CITATION
        # ----------------------------------------------

        self._citations[citation_id] = record

        self._chunk_to_citation[unique_key] = citation_id

        return record

    # --------------------------------------------------
    # REGISTER MULTIPLE DOCUMENTS
    # --------------------------------------------------

    def register_many(
        self,
        documents: list[Document],
    ) -> list[CitationRecord]:
        """
        Register multiple retrieved documents.

        The returned list maintains the same order as the input list.
        Duplicate documents receive their existing citation record.
        """

        return [
            self.register(document)
            for document in documents
        ]

    # --------------------------------------------------
    # GET CITATION
    # --------------------------------------------------

    def get_citation(
        self,
        citation_id: str,
    ) -> Optional[CitationRecord]:
        """Retrieve a citation using its ID."""

        return self._citations.get(
            str(citation_id)
        )

    # --------------------------------------------------
    # GET CITATION PANEL
    # --------------------------------------------------

    def get_panel(self) -> CitationPanel:
        """Return all registered citations as a citation panel."""

        return CitationPanel(
            citations=list(
                self._citations.values()
            )
        )

    # --------------------------------------------------
    # GET ALL CITATIONS
    # --------------------------------------------------

    def get_all(self) -> list[CitationRecord]:
        """Return all registered citation records."""

        return list(
            self._citations.values()
        )

    # --------------------------------------------------
    # RESET REGISTRY
    # --------------------------------------------------

    def reset(self) -> None:
        """Clear all registered citations and chunk mappings."""

        self._citations.clear()

        self._chunk_to_citation.clear()
