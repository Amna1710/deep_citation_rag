
from langchain_core.documents import Document

from deep_citation_rag.citations.citation_models import (
    CitationPanel,
    CitationRecord,
)
from deep_citation_rag.citations.citation_registry import (
    CitationRegistry,
)
from deep_citation_rag.citations.citation_extractor import (
    CitationExtractor,
)


class DeepCitationEngine:
    """
    Main citation engine.

    Responsibilities:
    - Register retrieved documents.
    - Assign citation references.
    - Prepare source context for LLM generation.
    - Create exact quote-based citations.
    - Store verified precise citations.
    - Build a citation panel.
    """

    def __init__(self):
        self.registry = CitationRegistry()

        # Maps citation IDs to their original LangChain Documents.
        self._documents: dict[str, Document] = {}

        # Stores verified citations with exact source offsets.
        self._precise_citations: dict[str, CitationRecord] = {}

    # --------------------------------------------------
    # PREPARE SOURCES
    # --------------------------------------------------

    def prepare_sources(
        self,
        documents: list[Document],
    ) -> str:
        """
        Register retrieved documents and prepare citation-labelled
        context for the generation model.

        Each retrieved document receives a citation ID.
        The original document is retained for quote verification.
        """

        # Clear previous retrieval state.
        self.reset()

        # Register current retrieved documents.
        citation_records = self.registry.register_many(
            documents
        )

        context_parts = []

        for document, citation in zip(
            documents,
            citation_records,
        ):

            citation_id = citation.citation_id

            # Keep the original document for exact quote matching.
            self._documents[citation_id] = document

            # Build source location information.
            location_parts = [citation.source]

            if citation.page_number is not None:
                location_parts.append(
                    f"Page {citation.page_number}"
                )

            if citation.section:
                location_parts.append(
                    f"Section: {citation.section}"
                )

            location = " | ".join(location_parts)

            # Prepare citation-labelled context.
            context_parts.append(
                f"[{citation_id}]\n"
                f"Source: {location}\n"
                f"Content:\n{document.page_content}"
            )

        return "\n\n".join(context_parts)

    # --------------------------------------------------
    # GET CITATION
    # --------------------------------------------------

    def get_citation(
        self,
        citation_id: str,
    ) -> CitationRecord | None:
        """
        Retrieve a registered citation using its citation ID.
        """

        return self.registry.get_citation(
            citation_id
        )

    # --------------------------------------------------
    # CREATE PRECISE CITATION
    # --------------------------------------------------

    def create_precise_citation(
        self,
        citation_id: str,
        quote: str,
    ) -> CitationRecord:
        """
        Create a precise citation from an exact source quotation.

        The quotation is verified against the original document.
        Its original character offsets are retained.

        The verified citation is stored for the citation panel.
        """

        # Retrieve the registered citation.
        citation = self.registry.get_citation(
            citation_id
        )

        if citation is None:
            raise ValueError(
                f"Unknown citation reference: [{citation_id}]"
            )

        # Retrieve the original source document.
        document = self._documents.get(
            citation_id
        )

        if document is None:
            raise ValueError(
                f"Original document for [{citation_id}] not found."
            )

        # Verify the quote and calculate precise offsets.
        precise_citation = CitationExtractor.create_precise_citation(
            citation=citation,
            document=document,
            quote=quote,
        )

        # Store the verified citation.
        self._precise_citations[citation_id] = precise_citation

        return precise_citation

    # --------------------------------------------------
    # GET CITATION PANEL
    # --------------------------------------------------

    def get_citation_panel(self) -> CitationPanel:
        """
        Build a citation panel.

        Precise verified citations are preferred.
        If a citation has not yet been verified, its original
        registered citation record is returned.
        """

        citations = []

        for citation in self.registry.get_all():

            precise_citation = self._precise_citations.get(
                citation.citation_id
            )

            citations.append(
                precise_citation or citation
            )

        return CitationPanel(
            citations=citations
        )

    # --------------------------------------------------
    # RESET ENGINE
    # --------------------------------------------------

    def reset(self) -> None:
        """
        Clear all citation state.

        This should happen before processing a new retrieval result
        so previous citations cannot leak into a new answer.
        """

        self.registry.reset()

        self._documents.clear()

        self._precise_citations.clear()
