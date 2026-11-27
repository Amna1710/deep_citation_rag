
import re

from deep_citation_rag.generation.answer_generator import (
    GroundedAnswerGenerator,
)
from deep_citation_rag.retrieval.retriever import DocumentRetriever
from deep_citation_rag.graph.state import RAGState


class RAGNodes:
    """Contains the individual nodes of the RAG workflow."""

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def __init__(
        self,
        retriever: DocumentRetriever | None = None,
        answer_generator: GroundedAnswerGenerator | None = None,
    ):
        self.retriever = retriever or DocumentRetriever()
        self.answer_generator = (
            answer_generator or GroundedAnswerGenerator()
        )

    def retrieve_node(self, state: RAGState) -> dict:
        """Retrieve relevant document chunks."""

        question = state.get("question", "").strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        documents = self.retriever.retrieve(
            query=question,
            top_k=state.get("top_k"),
            filters=state.get("filters"),
        )

        return {
            "documents": documents,
            "retrieval_count": len(documents),
        }

    def generation_node(self, state: RAGState) -> dict:
        """Generate an answer using the retrieved documents."""

        question = state["question"]
        documents = state.get("documents", [])

        result = self.answer_generator.generate(
            question=question,
            documents=documents,
        )

        return {
            "answer_result": result,
            "answer": result.answer,
            "citations": [
                citation.model_dump()
                for citation in result.citations
            ],
            "citation_panel": result.citation_panel,
            "insufficient_evidence": result.insufficient_evidence,
        }

    def citation_validation_node(self, state: RAGState) -> dict:
        """
        Validate final inline references against the citation panel.

        Exact quote validation is already performed by
        GroundedAnswerGenerator. This node checks the final
        answer and citation panel as a separate workflow stage.
        """

        answer = state.get("answer", "")
        citations = state.get("citations", [])
        citation_panel = state.get("citation_panel", [])
        insufficient = state.get("insufficient_evidence", False)

        inline_ids = set(
            self.CITATION_PATTERN.findall(answer)
        )

        citation_ids = {
            str(citation["citation_id"])
            for citation in citations
        }

        if insufficient:
            if inline_ids or citation_ids:
                raise ValueError(
                    "Insufficient-evidence answers must not contain citations."
                )

            return {}

        if not answer.strip():
            raise ValueError("Generated answer is empty.")

        if inline_ids != citation_ids:
            raise ValueError(
                "Inline citation IDs do not match the citation details."
            )

        panel_by_id = {
            str(item["citation_id"]): item
            for item in citation_panel
        }

        for citation in citations:
            citation_id = str(citation["citation_id"])

            panel_record = panel_by_id.get(citation_id)

            if panel_record is None:
                raise ValueError(
                    f"Citation [{citation_id}] is missing from the citation panel."
                )

            if panel_record.get("snippet") != citation.get("quote"):
                raise ValueError(
                    f"Supporting quote for citation [{citation_id}] "
                    "does not match the validated citation panel."
                )

        return {}
