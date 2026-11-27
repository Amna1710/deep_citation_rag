
import os
from pathlib import Path

from dotenv import load_dotenv


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


class Settings:

    # ==========================================
    # APPLICATION
    # ==========================================

    APP_ENV = os.getenv("APP_ENV", "development")

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper().strip()

    LOG_DIRECTORY = PROJECT_ROOT / os.getenv(
        "LOG_DIRECTORY",
        "logs"
    )

    LOG_FILE_NAME = os.getenv(
        "LOG_FILE_NAME",
        "deep_citation_rag.log"
    )

    LOG_FILE_PATH = LOG_DIRECTORY / LOG_FILE_NAME

    LOG_MAX_BYTES = int(
        os.getenv("LOG_MAX_BYTES", str(5 * 1024 * 1024))
    )

    LOG_BACKUP_COUNT = int(
        os.getenv("LOG_BACKUP_COUNT", "5")
    )

    # ==========================================
    # LLM PROVIDER
    # ==========================================

    LLM_PROVIDER = os.getenv(
        "LLM_PROVIDER",
        "gemini"
    ).lower().strip()

    LLM_TEMPERATURE = float(
        os.getenv("LLM_TEMPERATURE", "0.2")
    )

    # ==========================================
    # GEMINI
    # ==========================================

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    # ==========================================
    # OPENAI
    # ==========================================

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    OPENAI_MODEL = os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    )

    # ==========================================
    # OLLAMA
    # ==========================================

    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )

    OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL",
        "llama3.2"
    )

    # ==========================================
    # EMBEDDINGS
    # ==========================================

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    EMBEDDING_DIMENSIONS = int(
        os.getenv("EMBEDDING_DIMENSIONS", "384")
    )

    EMBEDDING_DEVICE = os.getenv(
        "EMBEDDING_DEVICE",
        "cpu"
    )

    EMBEDDING_BATCH_SIZE = int(
        os.getenv("EMBEDDING_BATCH_SIZE", "32")
    )

    # ==========================================
    # VECTOR DATABASE
    # ==========================================

    VECTOR_STORE_PATH = PROJECT_ROOT / os.getenv(
        "VECTOR_STORE_PATH",
        "data/chroma_db"
    )

    COLLECTION_NAME = os.getenv(
        "COLLECTION_NAME",
        "deep_citation_documents"
    )

    VECTOR_DISTANCE_METRIC = os.getenv(
        "VECTOR_DISTANCE_METRIC",
        "cosine"
    )

    # ==========================================
    # CHUNKING
    # ==========================================

    CHUNK_SIZE = int(
        os.getenv("CHUNK_SIZE", "800")
    )

    CHUNK_OVERLAP = int(
        os.getenv("CHUNK_OVERLAP", "150")
    )

    # ==========================================
    # RETRIEVAL
    # ==========================================

    RETRIEVAL_TOP_K = int(
        os.getenv("RETRIEVAL_TOP_K", "4")
    )

    RETRIEVAL_CANDIDATE_K = int(
        os.getenv("RETRIEVAL_CANDIDATE_K", "12")
    )

    # ==========================================
    # RERANKING
    # ==========================================

    RERANKING_ENABLED = (
        os.getenv("RERANKING_ENABLED", "true").lower() == "true"
    )

    RERANKING_MODEL = os.getenv(
        "RERANKING_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    RERANKING_TOP_K = int(
        os.getenv("RERANKING_TOP_K", "4")
    )

    # ==========================================
    # INGESTION
    # ==========================================

    INGESTION_RECURSIVE = (
        os.getenv("INGESTION_RECURSIVE", "true").lower() == "true"
    )

    # Document ingestion directory
    DOCUMENTS_PATH = PROJECT_ROOT / os.getenv(
        "DOCUMENTS_PATH",
        "data/documents/Rag Data"
    )


settings = Settings()
