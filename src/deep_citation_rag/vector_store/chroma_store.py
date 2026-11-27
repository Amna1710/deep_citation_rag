
import hashlib
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from deep_citation_rag.core.config import settings
from deep_citation_rag.embeddings.embedding_factory import EmbeddingFactory


class ChromaVectorStore:
    """
    Manages persistent ChromaDB vector storage.

    Supports:
    - Adding LangChain Documents
    - Similarity search
    - Similarity search with scores
    - Deleting documents by ID
    - Deleting documents by source
    - Deleting documents by source path
    - Checking whether a source exists
    - Collection management
    """

    SUPPORTED_METRICS = {"cosine", "l2", "ip"}

    def __init__(
        self,
        embeddings: Optional[Embeddings] = None,
    ):

        self.embeddings = (
            embeddings
            if embeddings is not None
            else EmbeddingFactory.get_embeddings()
        )

        self.persist_directory = str(
            settings.VECTOR_STORE_PATH
        )

        self.collection_name = settings.COLLECTION_NAME

        self.distance_metric = (
            settings.VECTOR_DISTANCE_METRIC.lower().strip()
        )

        if self.distance_metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported distance metric: {self.distance_metric}. "
                f"Choose from: {self.SUPPORTED_METRICS}"
            )

        # Ensure the persistent storage directory exists.

        settings.VECTOR_STORE_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Initialize or connect to the persistent collection.

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
            collection_metadata={
                "hnsw:space": self.distance_metric,
            },
        )

    # ==========================================
    # DOCUMENT PREPARATION
    # ==========================================

    @staticmethod
    def _prepare_document(
        document: Document,
    ) -> Document:
        """
        Prepare metadata for ChromaDB.

        ChromaDB does not accept None values in metadata.
        """

        metadata = {
            key: value
            for key, value in document.metadata.items()
            if value is not None
        }

        return Document(
            page_content=document.page_content,
            metadata=metadata,
        )

    # ==========================================
    # DOCUMENT ID GENERATION
    # ==========================================

    @staticmethod
    def _generate_document_id(
        document: Document,
    ) -> str:
        """
        Generate a deterministic ID if chunk_id is missing.
        """

        chunk_id = document.metadata.get("chunk_id")

        if chunk_id:
            return str(chunk_id)

        source = document.metadata.get(
            "source",
            "unknown",
        )

        source_path = document.metadata.get(
            "source_path",
            "",
        )

        file_hash = document.metadata.get(
            "file_hash",
            "",
        )

        content = (
            f"{source}|{source_path}|{file_hash}|"
            f"{document.page_content}"
        )

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()[:32]

    # ==========================================
    # ADD DOCUMENTS
    # ==========================================

    def add_documents(
        self,
        documents: list[Document],
    ) -> list[str]:
        """
        Add chunked LangChain Documents to ChromaDB.

        Returns the IDs assigned to the stored documents.
        """

        if not documents:
            return []

        prepared_documents = [
            self._prepare_document(document)
            for document in documents
            if document.page_content.strip()
        ]

        if not prepared_documents:
            return []

        document_ids = [
            self._generate_document_id(document)
            for document in prepared_documents
        ]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError(
                "Duplicate document IDs detected. "
                "Each chunk must have a unique ID."
            )

        self.vector_store.add_documents(
            documents=prepared_documents,
            ids=document_ids,
        )

        return document_ids

    # ==========================================
    # SIMILARITY SEARCH
    # ==========================================

    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> list[Document]:

        if not query or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        top_k = (
            k
            if k is not None
            else settings.RETRIEVAL_TOP_K
        )

        if top_k <= 0:
            raise ValueError(
                "k must be greater than zero."
            )

        return self.vector_store.similarity_search(
            query=query,
            k=top_k,
        )

    # ==========================================
    # SIMILARITY SEARCH WITH SCORE
    # ==========================================

    def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> list[tuple[Document, float]]:

        if not query or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        top_k = (
            k
            if k is not None
            else settings.RETRIEVAL_TOP_K
        )

        if top_k <= 0:
            raise ValueError(
                "k must be greater than zero."
            )

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
        )

    # ==========================================
    # DELETE BY IDS
    # ==========================================

    def delete_by_ids(
        self,
        document_ids: list[str],
    ) -> None:

        if not document_ids:
            return

        self.vector_store.delete(
            ids=document_ids
        )

    # ==========================================
    # DELETE BY SOURCE NAME
    # ==========================================

    def delete_by_source(
        self,
        source: str,
    ) -> None:
        """
        Delete all chunks belonging to a source filename.
        """

        if not source or not source.strip():
            raise ValueError(
                "Source filename cannot be empty."
            )

        self.vector_store.delete(
            where={"source": source}
        )

    # ==========================================
    # GET IDS BY SOURCE PATH
    # ==========================================

    def get_ids_by_source_path(
        self,
        source_path: str,
    ) -> list[str]:
        """
        Return all stored chunk IDs belonging to an exact file path.
        """

        if not source_path or not source_path.strip():
            raise ValueError(
                "Source path cannot be empty."
            )

        result = self.vector_store._collection.get(
            where={
                "source_path": source_path
            },
            include=["metadatas"],
        )

        return result.get("ids", [])

    # ==========================================
    # CHECK SOURCE EXISTS
    # ==========================================

    def source_exists(
        self,
        source_path: str,
    ) -> bool:
        """
        Check whether a source file has indexed chunks.
        """

        return bool(
            self.get_ids_by_source_path(source_path)
        )

    # ==========================================
    # DELETE BY SOURCE PATH
    # ==========================================

    def delete_by_source_path(
        self,
        source_path: str,
    ) -> None:
        """
        Delete all chunks belonging to an exact source file path.
        """

        if not source_path or not source_path.strip():
            raise ValueError(
                "Source path cannot be empty."
            )

        self.vector_store.delete(
            where={
                "source_path": source_path
            }
        )

    # ==========================================
    # COLLECTION COUNT
    # ==========================================

    def get_collection_count(self) -> int:
        """
        Return the number of stored chunks.
        """

        return self.vector_store._collection.count()

    # ==========================================
    # RETRIEVER
    # ==========================================

    def get_retriever(
        self,
        k: Optional[int] = None,
    ):
        """
        Return a LangChain retriever for use in RAG chains
        and LangGraph nodes.
        """

        top_k = (
            k
            if k is not None
            else settings.RETRIEVAL_TOP_K
        )

        if top_k <= 0:
            raise ValueError(
                "k must be greater than zero."
            )

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": top_k
            },
        )

    # ==========================================
    # DELETE COLLECTION
    # ==========================================

    def delete_collection(self) -> None:
        """
        Delete the entire ChromaDB collection.

        This permanently removes all chunks in the collection.
        """

        self.vector_store.delete_collection()
