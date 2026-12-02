
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from deep_citation_rag.core.config import settings
from deep_citation_rag.graph.builder import RAGWorkflow
from deep_citation_rag.ingestion.ingestion_pipeline import (
    DocumentIngestionPipeline,
)

from deep_citation_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentDeleteResponse,
    DocumentStatsResponse,
    IngestionResponse,
)


router = APIRouter(prefix="/api/v1")


# ==========================================
# PIPELINE FACTORIES
# ==========================================

@lru_cache(maxsize=1)
def get_ingestion_pipeline() -> DocumentIngestionPipeline:
    """
    Create and reuse the document ingestion pipeline.
    """
    return DocumentIngestionPipeline()


@lru_cache(maxsize=1)
def get_rag_workflow() -> RAGWorkflow:
    """
    Create and reuse the LangGraph RAG workflow.
    """
    return RAGWorkflow()


# ==========================================
# FILENAME VALIDATION
# ==========================================

def _get_safe_filename(
    filename: str | None,
) -> str:
    """
    Remove directory components from an uploaded filename.
    """
    if not filename or not filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required.",
        )

    safe_name = Path(
        filename.replace("\\", "/")
    ).name

    if safe_name in {"", ".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    return safe_name


# ==========================================
# DOCUMENT UPLOAD
# ==========================================

@router.post(
    "/documents/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
):
    """
    Upload and immediately ingest one supported document.
    """
    filename = _get_safe_filename(
        file.filename
    )

    extension = Path(filename).suffix.lower()

    if extension not in DocumentIngestionPipeline.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type: {extension}. "
                "Supported formats: PDF, Markdown, HTML, and DOCX."
            ),
        )

    # Use the configured document directory.
    # Default: data/document/Rag Data
    documents_directory = Path(
        settings.DOCUMENTS_PATH
    ).resolve()

    documents_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        documents_directory / filename
    ).resolve()

    # Ensure the destination stays inside the documents directory.
    if destination.parent != documents_directory:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid upload destination.",
        )

    if destination.exists():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "A file with this name already exists. "
                "Delete the existing document before uploading a replacement."
            ),
        )

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty.",
            )

        destination.write_bytes(content)

        result = get_ingestion_pipeline().ingest_file(
            destination
        )

        return IngestionResponse(
            file=result["file"],
            status=result["status"],
            loaded_sections=result.get("loaded_sections", 0),
            chunks_created=result.get("chunks_created", 0),
            chunks_stored=result.get("chunks_stored", 0),
            document_ids=result.get("document_ids", []),
            reason=result.get("reason"),
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


# ==========================================
# DIRECTORY INGESTION
# ==========================================

@router.post(
    "/documents/ingest",
    response_model=IngestionResponse,
)
def ingest_documents():
    """
    Ingest all supported files in the documents directory.
    """
    try:
        result = get_ingestion_pipeline().ingest_directory()

        return IngestionResponse(
            **result
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Directory ingestion failed: {str(exc)}",
        ) from exc


# ==========================================
# DOCUMENT STATISTICS
# ==========================================

@router.get(
    "/documents/stats",
    response_model=DocumentStatsResponse,
)
def get_document_stats():
    """
    Return document and vector chunk counts.
    """
    try:
        directory = Path(
            settings.DOCUMENTS_PATH
        )

        files = (
            get_ingestion_pipeline().discover_files()
            if directory.exists()
            else []
        )

        total_chunks = (
            get_ingestion_pipeline().get_stored_document_count()
        )

        return DocumentStatsResponse(
            documents_directory=str(directory),
            total_files=len(files),
            total_chunks=total_chunks,
            collection_name=settings.COLLECTION_NAME,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve document statistics: {str(exc)}",
        ) from exc


# ==========================================
# DELETE DOCUMENT
# ==========================================

@router.delete(
    "/documents/source",
    response_model=DocumentDeleteResponse,
)
def delete_document(
    filename: str,
):
    """
    Delete a document and all its stored chunks.
    """
    safe_name = _get_safe_filename(filename)

    documents_directory = Path(
        settings.DOCUMENTS_PATH
    ).resolve()

    source_path = (
        documents_directory / safe_name
    ).resolve()

    if source_path.parent != documents_directory:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document path.",
        )

    if not source_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file was not found.",
        )

    if not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The requested path is not a file.",
        )

    try:
        # Delete vectors and remove the manifest record.
        get_ingestion_pipeline().delete_document(
            str(source_path)
        )

        # Delete the physical document.
        source_path.unlink()

        return DocumentDeleteResponse(
            filename=safe_name,
            deleted=True,
            message="Document and its stored chunks were deleted.",
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not delete document: {str(exc)}",
        ) from exc


# ==========================================
# CHAT / RAG ANSWER
# ==========================================

@router.post(
    "/chat/answer",
    response_model=ChatResponse,
)
def get_answer(
    request: ChatRequest,
):
    """
    Run the multi-query LangGraph RAG workflow
    and return an evidence-assessed, cited answer.
    """
    try:
        result = get_rag_workflow().invoke(
            question=request.question,
            top_k=request.top_k,
            filters=request.filters,
        )

        return ChatResponse(
            # Original response fields.
            question=request.question,
            answer=result.get("answer", ""),
            insufficient_evidence=result.get(
                "insufficient_evidence",
                True,
            ),
            retrieval_count=result.get(
                "retrieval_count",
                0,
            ),
            citations=result.get(
                "citations",
                [],
            ),
            citation_panel=result.get(
                "citation_panel",
                [],
            ),

            # Multi-query retrieval information.
            sub_queries=result.get(
                "sub_queries",
                [],
            ),

            # Evidence assessment.
            evidence_assessment=result.get(
                "evidence_assessment",
                [],
            ),

            evidence_coverage_summary=result.get(
                "evidence_coverage_summary",
                {},
            ),
            comparison_score=result.get("comparison_score"),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG request failed: {str(exc)}",
        ) from exc
