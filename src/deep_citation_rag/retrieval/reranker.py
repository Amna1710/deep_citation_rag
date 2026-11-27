
from typing import Optional

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from deep_citation_rag.core.config import settings


class DocumentReranker:
    """
    Reranks retrieved LangChain Documents using a Cross-Encoder.

    The model evaluates each query-document pair and sorts
    the candidates by their relevance scores.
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
            raise ValueError("top_k must be greater than zero.")

        # Prepare query-document pairs.
        pairs = [
            (query, document.page_content)
            for document in documents
        ]

        # Calculate relevance scores.
        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        # Combine documents and scores.
        ranked_documents = []

        for document, score in zip(documents, scores):

            # Create a new Document to avoid modifying
            # the original retrieved document.
            metadata = document.metadata.copy()

            metadata["rerank_score"] = float(score)

            ranked_document = Document(
                page_content=document.page_content,
                metadata=metadata,
            )

            ranked_documents.append(
                (ranked_document, float(score))
            )

        # Highest Cross-Encoder score comes first.
        ranked_documents.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            document
            for document, score in ranked_documents[:selected_top_k]
        ]
