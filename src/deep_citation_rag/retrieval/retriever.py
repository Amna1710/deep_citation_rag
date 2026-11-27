
from typing import Any, Optional

from langchain_core.documents import Document

from deep_citation_rag.core.config import settings
from deep_citation_rag.vector_store.chroma_store import (
    ChromaVectorStore,
)


class DocumentRetriever:
    """
    Retrieves relevant document chunks from ChromaDB.

    Supports:
    - Configurable top-k retrieval
    - Metadata filtering
    - Optional Cross-Encoder reranking
    - Citation metadata preservation
    """

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        reranker: Optional[Any] = None,
        reranking_enabled: Optional[bool] = None,
    ):

        self.vector_store = (
            vector_store
            if vector_store is not None
            else ChromaVectorStore()
        )

        self.reranking_enabled = (
            reranking_enabled
            if reranking_enabled is not None
            else settings.RERANKING_ENABLED
        )

        self.reranker = reranker

        # Load the Cross-Encoder only when reranking is enabled.
        if self.reranking_enabled and self.reranker is None:
            from deep_citation_rag.retrieval.reranker import (
                DocumentReranker,
            )

            self.reranker = DocumentReranker()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> list[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: User's search question.
            top_k: Number of final documents to return.
            filters: ChromaDB metadata filters.
            rerank: Override the configured reranking behavior.

        Returns:
            Ranked LangChain Document objects.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        selected_top_k = (
            top_k
            if top_k is not None
            else settings.RETRIEVAL_TOP_K
        )

        if selected_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        should_rerank = (
            rerank
            if rerank is not None
            else self.reranking_enabled
        )

        # Retrieve more candidates when reranking is enabled.
        candidate_k = (
            max(
                selected_top_k,
                settings.RETRIEVAL_CANDIDATE_K,
            )
            if should_rerank
            else selected_top_k
        )

        search_kwargs = {
            "k": candidate_k,
        }

        if filters:
            search_kwargs["filter"] = filters

        # First-stage vector retrieval.
        retrieved_results = (
            self.vector_store.vector_store.similarity_search_with_score(
                query=query,
                **search_kwargs,
            )
        )

        documents = []

        for document, distance in retrieved_results:
            metadata = document.metadata.copy()
            metadata["vector_distance"] = float(distance)

            documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        if not documents:
            return []

        # Second-stage reranking.
        if should_rerank and self.reranker is not None:

            documents = self.reranker.rerank(
                query=query,
                documents=documents,
                top_k=selected_top_k,
            )

        else:
            documents = documents[:selected_top_k]

        return documents
