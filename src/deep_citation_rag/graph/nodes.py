
import re
from typing import Optional

from deep_citation_rag.generation.answer_generator import (
    GroundedAnswerGenerator,
)
from deep_citation_rag.generation.answer_comparator import (
    AnswerSourceComparator,
)
from deep_citation_rag.retrieval.evidence_assessor import (
    EvidenceAssessor,
)
from deep_citation_rag.retrieval.query_decomposer import (
    QueryDecomposer,
)
from deep_citation_rag.retrieval.retriever import (
    DocumentRetriever,
)
from deep_citation_rag.graph.state import RAGState


class RAGNodes:
    """Contains the individual nodes of the RAG workflow."""

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def __init__(
        self,
        retriever: Optional[DocumentRetriever] = None,
        answer_generator: Optional[GroundedAnswerGenerator] = None,
        query_decomposer: Optional[QueryDecomposer] = None,
        evidence_assessor: Optional[EvidenceAssessor] = None,
        answer_comparator: Optional[AnswerSourceComparator] = None,
    ):

        self.retriever = (
            retriever
            if retriever is not None
            else DocumentRetriever()
        )

        self.answer_generator = (
            answer_generator
            if answer_generator is not None
            else GroundedAnswerGenerator()
        )

        # Reuse the answer generator's configured LLM.
        self.query_decomposer = (
            query_decomposer
            if query_decomposer is not None
            else QueryDecomposer(
                model=self.answer_generator.model
            )
        )

        # Reuse the same model for evidence assessment.
        self.evidence_assessor = (
            evidence_assessor
            if evidence_assessor is not None
            else EvidenceAssessor(
                model=self.answer_generator.model
            )
        )

        # Reuse the same model for answer/source comparison.
        self.answer_comparator = (
            answer_comparator
            if answer_comparator is not None
            else AnswerSourceComparator(
                model=self.answer_generator.model
            )
        )

    def decompose_node(self, state: RAGState) -> dict:
        """Decompose the original question into retrieval queries."""

        question = state.get(
            "question",
            "",
        ).strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        sub_queries = self.query_decomposer.decompose(
            question
        )

        return {
            "sub_queries": sub_queries,
        }

    def retrieve_node(self, state: RAGState) -> dict:
        """Retrieve evidence using the original and sub-questions."""

        question = state.get(
            "question",
            "",
        ).strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        documents = self.retriever.retrieve_multi(
            query=question,
            sub_queries=state.get(
                "sub_queries",
                [],
            ),
            top_k=state.get("top_k"),
            filters=state.get("filters"),
        )

        return {
            "documents": documents,
            "retrieval_count": len(documents),
        }

    def evidence_assessment_node(
        self,
        state: RAGState,
    ) -> dict:
        """Evaluate evidence coverage for every sub-question."""

        question = state.get(
            "question",
            "",
        )

        sub_queries = state.get(
            "sub_queries",
            [],
        )

        documents = state.get(
            "documents",
            [],
        )

        # Assess the decomposed questions. If decomposition
        # failed, assess the original question instead.
        questions_to_assess = (
            sub_queries
            if sub_queries
            else [question]
        )

        assessments = self.evidence_assessor.assess(
            questions=questions_to_assess,
            documents=documents,
        )

        status_counts = {
            "supported": 0,
            "partially_supported": 0,
            "unsupported": 0,
            "uncertain": 0,
        }

        for assessment in assessments:

            status = assessment.get(
                "status",
                "uncertain",
            )

            if status not in status_counts:
                status = "uncertain"

            status_counts[status] += 1

        summary = {
            "total_questions": len(assessments),
            **status_counts,
            "all_supported": (
                len(assessments) > 0
                and status_counts["supported"] == len(assessments)
            ),
            "has_unsupported_questions": (
                status_counts["unsupported"] > 0
            ),
            "has_partial_support": (
                status_counts["partially_supported"] > 0
            ),
            "has_uncertain_questions": (
                status_counts["uncertain"] > 0
            ),
        }

        return {
            "evidence_assessment": assessments,
            "evidence_coverage_summary": summary,
        }

    def generation_node(self, state: RAGState) -> dict:
        """Generate an answer and evaluate it against its top source."""

        original_question = state["question"]

        documents = state.get(
            "documents",
            [],
        )

        assessments = state.get(
            "evidence_assessment",
            [],
        )

        guidance = (
            self.evidence_assessor.build_generation_guidance(
                assessments
            )
        )

        # Preserve the original question while adding
        # evidence coverage instructions for generation.
        generation_question = (
            f"ORIGINAL USER QUESTION:\n"
            f"{original_question}\n\n"
            f"{guidance}"
        )

        result = self.answer_generator.generate(
            question=generation_question,
            documents=documents,
        )

        # ------------------------------------------------
        # ANSWER / SOURCE COMPARISON
        # ------------------------------------------------

        comparison_score = None

        citation_panel = result.citation_panel or []

        # Use the first citation in the existing panel.
        # Its position is preserved from the final retrieved
        # document order.
        if (
            not result.insufficient_evidence
            and citation_panel
        ):

            highest_ranked_citation = citation_panel[0]

            source_snippet = (
                highest_ranked_citation.get(
                    "snippet",
                    "",
                )
            )

            if source_snippet:

                comparison_score = (
                    self.answer_comparator.compare(
                        question=original_question,
                        answer=result.answer,
                        source=source_snippet,
                    )
                )

        return {
            "generation_question": generation_question,
            "answer_result": result,
            "answer": result.answer,
            "citations": [
                citation.model_dump()
                for citation in result.citations
            ],
            "citation_panel": result.citation_panel,
            "insufficient_evidence": (
                result.insufficient_evidence
            ),
            "comparison_score": comparison_score,
        }

    def citation_validation_node(
        self,
        state: RAGState,
    ) -> dict:
        """
        Validate final inline references against the citation panel.

        Exact quote validation remains the responsibility of
        GroundedAnswerGenerator.
        """

        answer = state.get(
            "answer",
            "",
        )

        citations = state.get(
            "citations",
            [],
        )

        citation_panel = state.get(
            "citation_panel",
            [],
        )

        insufficient = state.get(
            "insufficient_evidence",
            False,
        )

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
                    "Insufficient-evidence answers must not "
                    "contain citations."
                )

            return {}

        if not answer.strip():
            raise ValueError(
                "Generated answer is empty."
            )

        if inline_ids != citation_ids:
            raise ValueError(
                "Inline citation IDs do not match "
                "the citation details."
            )

        panel_by_id = {
            str(item["citation_id"]): item
            for item in citation_panel
        }

        for citation in citations:

            citation_id = str(
                citation["citation_id"]
            )

            panel_record = panel_by_id.get(
                citation_id
            )

            if panel_record is None:
                raise ValueError(
                    f"Citation [{citation_id}] "
                    "is missing from the citation panel."
                )

            if (
                panel_record.get("snippet")
                != citation.get("quote")
            ):
                raise ValueError(
                    f"Supporting quote for citation "
                    f"[{citation_id}] does not match "
                    "the validated citation panel."
                )

        return {}
