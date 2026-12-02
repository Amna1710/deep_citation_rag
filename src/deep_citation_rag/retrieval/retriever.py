
import hashlib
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
    - Single-query retrieval
    - Multi-query retrieval
    - Metadata filtering
    - Reciprocal Rank Fusion
    - Duplicate chunk removal
    - Cross-Encoder reranking
    - Query-aware document selection
    - Citation metadata preservation
    """

    RRF_K = 60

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

        if self.reranking_enabled and self.reranker is None:
            from deep_citation_rag.retrieval.reranker import (
                DocumentReranker,
            )

            self.reranker = DocumentReranker()

    @staticmethod
    def _validate_top_k(top_k: int) -> None:

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

    @staticmethod
    def _document_identity(document: Document) -> str:
        """
        Generate a stable deduplication key.

        Identical text from different source documents
        must not be treated as the same document.
        """

        metadata = document.metadata

        source_path = str(
            metadata.get("source_path")
            or metadata.get("source")
            or metadata.get("file_hash")
            or "unknown"
        )

        chunk_id = (
            metadata.get("chunk_id")
            or metadata.get("id")
        )

        if chunk_id is not None:

            identity = f"{source_path}|{chunk_id}"

        else:

            start_offset = metadata.get("start_offset")
            end_offset = metadata.get("end_offset")

            content_hash = hashlib.sha256(
                document.page_content.encode("utf-8")
            ).hexdigest()

            identity = (
                f"{source_path}|{start_offset}|"
                f"{end_offset}|{content_hash}"
            )

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _copy_document(
        document: Document,
        metadata: dict,
    ) -> Document:

        return Document(
            page_content=document.page_content,
            metadata=metadata,
        )

    def _retrieve_candidates(
        self,
        query: str,
        candidate_k: int,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[Document]:
        """Retrieve candidate chunks for one query."""

        search_kwargs = {
            "k": candidate_k,
        }

        if filters:
            search_kwargs["filter"] = filters

        results = (
            self.vector_store.vector_store
            .similarity_search_with_score(
                query=query,
                **search_kwargs,
            )
        )

        documents = []

        for document, distance in results:

            metadata = document.metadata.copy()
            metadata["vector_distance"] = float(distance)

            documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        return documents

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> list[Document]:
        """
        Retrieve documents using the original single-query flow.

        Preserved for backward compatibility.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        selected_top_k = (
            top_k
            if top_k is not None
            else settings.RETRIEVAL_TOP_K
        )

        self._validate_top_k(selected_top_k)

        should_rerank = (
            rerank
            if rerank is not None
            else self.reranking_enabled
        )

        candidate_k = (
            max(
                selected_top_k,
                settings.RETRIEVAL_CANDIDATE_K,
            )
            if should_rerank
            else selected_top_k
        )

        documents = self._retrieve_candidates(
            query=query,
            candidate_k=candidate_k,
            filters=filters,
        )

        if not documents:
            return []

        if should_rerank and self.reranker is not None:

            return self.reranker.rerank(
                query=query,
                documents=documents,
                top_k=selected_top_k,
            )

        return documents[:selected_top_k]

    @staticmethod
    def _query_relevance(
        document: Document,
        query: str,
    ) -> Optional[float]:
        """
        Get a document's relevance for a particular query.

        Prefer Cross-Encoder scores when available.
        Otherwise, use the original retrieval rank.
        """

        metadata = document.metadata

        query_scores = metadata.get(
            "rerank_query_scores",
            {},
        )

        if query in query_scores:
            return float(query_scores[query])

        retrieval_ranks = metadata.get(
            "retrieval_ranks",
            {},
        )

        if query in retrieval_ranks:
            rank = retrieval_ranks[query]

            return -float(rank)

        return None

    def _select_with_query_coverage(
        self,
        documents: list[Document],
        queries: list[str],
        top_k: int,
    ) -> list[Document]:
        """
        Select documents while prioritizing distinct sub-queries.

        The final result can exceed top_k when necessary to give
        each decomposed query an opportunity to contribute
        a distinct document.

        Remaining slots are filled using global relevance scores.
        """

        if not documents:
            return []

        # The original question is the overall retrieval query.
        # Coverage allocation applies to its decomposed queries.
        sub_queries = queries[1:]

        # Preserve the configured top_k, but expand it when
        # there are more independent sub-questions.
        final_k = min(
            len(documents),
            max(top_k, len(sub_queries)),
        )

        selected = {}
        selected_for_queries = {}

        # ----------------------------------------------------
        # STEP 1: Select one distinct document per sub-query.
        # ----------------------------------------------------

        for sub_query in sub_queries:

            candidates = []

            for document in documents:

                identity = self._document_identity(document)

                relevance = self._query_relevance(
                    document,
                    sub_query,
                )

                if relevance is None:
                    continue

                candidates.append(
                    (
                        document,
                        identity,
                        relevance,
                    )
                )

            candidates.sort(
                key=lambda item: (
                    item[2],
                    item[0].metadata.get(
                        "rrf_score",
                        0.0,
                    ),
                ),
                reverse=True,
            )

            # Find the highest-ranked document not already
            # allocated to another sub-query.
            for document, identity, _ in candidates:

                if identity in selected:
                    continue

                selected[identity] = document

                selected_for_queries[identity] = [
                    sub_query
                ]

                break

        # ----------------------------------------------------
        # STEP 2: Fill remaining slots by global relevance.
        # ----------------------------------------------------

        remaining_documents = sorted(
            documents,
            key=lambda document: (
                document.metadata.get(
                    "rerank_score",
                    0.0,
                ),
                document.metadata.get(
                    "rrf_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        for document in remaining_documents:

            identity = self._document_identity(document)

            if identity in selected:
                continue

            if len(selected) >= final_k:
                break

            selected[identity] = document
            selected_for_queries[identity] = []

        # ----------------------------------------------------
        # STEP 3: Preserve metadata and allocation information.
        # ----------------------------------------------------

        final_documents = []

        for identity, document in selected.items():

            metadata = document.metadata.copy()

            metadata["selected_for_queries"] = (
                selected_for_queries.get(identity, [])
            )

            metadata["query_coverage_selected"] = bool(
                selected_for_queries.get(identity)
            )

            final_documents.append(
                self._copy_document(
                    document,
                    metadata,
                )
            )

        return final_documents

    def retrieve_multi(
        self,
        query: str,
        sub_queries: Optional[list[str]] = None,
        top_k: Optional[int] = None,
        filters: Optional[dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> list[Document]:
        """
        Retrieve and combine documents from multiple queries.

        Process:
        1. Search ChromaDB independently for each query.
        2. Deduplicate retrieved chunks.
        3. Combine rankings using RRF.
        4. Rerank against all queries.
        5. Prioritize distinct sub-query coverage.
        6. Fill remaining result slots by global relevance.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        selected_top_k = (
            top_k
            if top_k is not None
            else settings.RETRIEVAL_TOP_K
        )

        self._validate_top_k(selected_top_k)

        should_rerank = (
            rerank
            if rerank is not None
            else self.reranking_enabled
        )

        candidate_k = (
            max(
                selected_top_k,
                settings.RETRIEVAL_CANDIDATE_K,
            )
            if should_rerank
            else selected_top_k
        )

        # Always include the original question.
        queries = [query.strip()]
        seen_queries = {
            query.strip().casefold()
        }

        for sub_query in sub_queries or []:

            if not isinstance(sub_query, str):
                continue

            normalized = sub_query.strip()

            if not normalized:
                continue

            key = normalized.casefold()

            if key not in seen_queries:
                queries.append(normalized)
                seen_queries.add(key)

        # ----------------------------------------------------
        # STEP 1: Retrieve candidates for every query.
        # ----------------------------------------------------

        combined_documents = {}

        for search_query in queries:

            retrieved_documents = self._retrieve_candidates(
                query=search_query,
                candidate_k=candidate_k,
                filters=filters,
            )

            for rank, document in enumerate(
                retrieved_documents,
                start=1,
            ):

                identity = self._document_identity(
                    document
                )

                rrf_contribution = (
                    1.0 / (self.RRF_K + rank)
                )

                if identity not in combined_documents:

                    metadata = document.metadata.copy()

                    metadata["rrf_score"] = (
                        rrf_contribution
                    )

                    metadata["retrieval_queries"] = [
                        search_query
                    ]

                    metadata["retrieval_ranks"] = {
                        search_query: rank
                    }

                    combined_documents[identity] = {
                        "document": self._copy_document(
                            document,
                            metadata,
                        ),
                        "score": rrf_contribution,
                    }

                else:

                    record = combined_documents[identity]

                    record["score"] += rrf_contribution

                    existing_document = record["document"]

                    metadata = (
                        existing_document.metadata.copy()
                    )

                    if (
                        search_query
                        not in metadata["retrieval_queries"]
                    ):
                        metadata["retrieval_queries"].append(
                            search_query
                        )

                    metadata["retrieval_ranks"][
                        search_query
                    ] = rank

                    current_distance = metadata.get(
                        "vector_distance"
                    )

                    new_distance = document.metadata.get(
                        "vector_distance"
                    )

                    if (
                        new_distance is not None
                        and (
                            current_distance is None
                            or new_distance < current_distance
                        )
                    ):
                        metadata["vector_distance"] = (
                            new_distance
                        )

                    metadata["rrf_score"] = (
                        record["score"]
                    )

                    record["document"] = self._copy_document(
                        existing_document,
                        metadata,
                    )

        if not combined_documents:
            return []

        # ----------------------------------------------------
        # STEP 2: Prepare RRF-ranked candidates.
        # ----------------------------------------------------

        fused_documents = []

        for record in combined_documents.values():

            document = record["document"]

            metadata = document.metadata.copy()

            metadata["rrf_score"] = float(
                record["score"]
            )

            fused_documents.append(
                self._copy_document(
                    document,
                    metadata,
                )
            )

        fused_documents.sort(
            key=lambda document: document.metadata.get(
                "rrf_score",
                0.0,
            ),
            reverse=True,
        )

        # ----------------------------------------------------
        # STEP 3: Rerank all combined candidates.
        # ----------------------------------------------------

        if should_rerank and self.reranker is not None:

            fused_documents = self.reranker.rerank(
                query=query,
                documents=fused_documents,
                top_k=len(fused_documents),
                additional_queries=queries[1:],
            )

        # ----------------------------------------------------
        # STEP 4: Allocate documents across sub-queries.
        # ----------------------------------------------------

        return self._select_with_query_coverage(
            documents=fused_documents,
            queries=queries,
            top_k=selected_top_k,
        )
