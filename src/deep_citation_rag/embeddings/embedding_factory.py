
from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from deep_citation_rag.core.config import settings


class EmbeddingFactory:
    """
    Creates and configures Hugging Face embedding models.

    The returned object implements LangChain's Embeddings interface
    and can be used directly with ChromaDB and other vector stores.
    """

    @staticmethod
    def get_embeddings(
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> Embeddings:

        selected_model = (
            model_name or settings.EMBEDDING_MODEL
        )

        selected_device = (
            device or settings.EMBEDDING_DEVICE
        )

        selected_batch_size = (
            batch_size
            if batch_size is not None
            else settings.EMBEDDING_BATCH_SIZE
        )

        if selected_batch_size <= 0:
            raise ValueError(
                "Embedding batch size must be greater than zero."
            )

        return HuggingFaceEmbeddings(
            model_name=selected_model,
            model_kwargs={
                "device": selected_device,
            },
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": selected_batch_size,
            },
        )

    @staticmethod
    def get_embedding_dimensions() -> int:
        """
        Returns the configured embedding vector dimensions.
        """

        return settings.EMBEDDING_DIMENSIONS
