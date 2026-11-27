
from typing import Optional

from langgraph.graph import END, START, StateGraph

from deep_citation_rag.graph.nodes import RAGNodes
from deep_citation_rag.graph.state import RAGState
from deep_citation_rag.generation.answer_generator import (
    GroundedAnswerGenerator,
)
from deep_citation_rag.retrieval.retriever import DocumentRetriever


class RAGWorkflow:
    """Build and execute the Deep Citation RAG workflow."""

    def __init__(
        self,
        retriever: Optional[DocumentRetriever] = None,
        answer_generator: Optional[GroundedAnswerGenerator] = None,
    ):
        self.nodes = RAGNodes(
            retriever=retriever,
            answer_generator=answer_generator,
        )

        self.graph = self._build_graph()

    def _build_graph(self):
        """Create and compile the LangGraph workflow."""

        workflow = StateGraph(RAGState)

        # Register nodes
        workflow.add_node(
            "retrieve",
            self.nodes.retrieve_node,
        )

        workflow.add_node(
            "generate",
            self.nodes.generation_node,
        )

        workflow.add_node(
            "validate_citations",
            self.nodes.citation_validation_node,
        )

        # Connect nodes
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "validate_citations")
        workflow.add_edge("validate_citations", END)

        return workflow.compile()

    def invoke(
        self,
        question: str,
        top_k: Optional[int] = None,
        filters: Optional[dict] = None,
    ) -> dict:
        """Run the complete RAG workflow."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        initial_state: RAGState = {
            "question": question.strip(),
            "top_k": top_k,
            "filters": filters,
        }

        return self.graph.invoke(initial_state)
