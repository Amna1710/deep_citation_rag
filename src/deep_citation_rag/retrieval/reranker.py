
from typing import Optional

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from deep_citation_rag.core.config import settings


class DocumentReranker:
    """
    Reranks retrieved LangChain Documents using a Cross-Encoder.

    Supports:
    - Single-query reranking
    - Multi-query reranking
    - Metadata preservation
    - Query-aware relevance scoring
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
    ):
        self.model_name = (
            model_name or settings.RERANKING_MODEL
        )

        self.model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: Optional[int] = None,
        additional_queries: Optional[list[str]] = None,
    ) -> list[Document]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not documents:
            return []

        selected_top_k = (
            top_k
            if top_k is not None
            else settings.RERANKING_TOP_K
        )

        if selected_top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Include the original question and focused sub-queries.
        queries = [query.strip()]

        seen_queries = {query.strip().casefold()}

        for item in additional_queries or []:

            if not isinstance(item, str) or not item.strip():
                continue

            normalized = item.strip()
            key = normalized.casefold()

            if key not in seen_queries:
                queries.append(normalized)
                seen_queries.add(key)

        # Score every document against every query.
        pairs = [
            (search_query, document.page_content)
            for search_query in queries
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        # Reshape the scores into one list per query.
        query_scores = []

        index = 0

        for _ in queries:
            current_scores = []

            for _ in documents:
                current_scores.append(
                    float(scores[index])
                )
                index += 1

            query_scores.append(current_scores)

        ranked_documents = []

        for document_index, document in enumerate(documents):

            individual_scores = [
                scores_for_query[document_index]
                for scores_for_query in query_scores
            ]

            # Use the strongest query-specific relevance score.
            # This helps retain documents relevant to individual
            # parts of a complex question.
            relevance_score = max(individual_scores)

            metadata = document.metadata.copy()

            metadata["rerank_score"] = float(
                relevance_score
            )

            metadata["rerank_query_scores"] = {
                search_query: float(score)
                for search_query, score in zip(
                    queries,
                    individual_scores,
                )
            }

            ranked_document = Document(
                page_content=document.page_content,
                metadata=metadata,
            )

            ranked_documents.append(
                (ranked_document, relevance_score)
            )

        ranked_documents.sort(
            key=lambda item: (
                item[1],
                item[0].metadata.get("rrf_score", 0.0),
            ),
            reverse=True,
        )

        return [
            document
            for document, _ in ranked_documents[:selected_top_k]
        ]
