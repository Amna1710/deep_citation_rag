
import hashlib
import json
import logging

from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from deep_citation_rag.chunking.text_splitter import DocumentChunker
from deep_citation_rag.core.config import settings
from deep_citation_rag.ingestion.document_loader import DocumentLoader
from deep_citation_rag.vector_store.chroma_store import ChromaVectorStore


logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """
    Loads, chunks, and stores documents in ChromaDB.

    Supports incremental ingestion using SHA-256 file hashes.

    New documents are ingested.
    Modified documents have their old vectors replaced.
    Unchanged documents are skipped.
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".md",
        ".markdown",
        ".html",
        ".htm",
        ".docx",
    }

    MANIFEST_FILENAME = ".ingestion_manifest.json"

    def __init__(
        self,
        loader: Optional[DocumentLoader] = None,
        chunker: Optional[DocumentChunker] = None,
        vector_store: Optional[ChromaVectorStore] = None,
    ):

        self.loader = loader or DocumentLoader()
        self.chunker = chunker or DocumentChunker()
        self.vector_store = vector_store or ChromaVectorStore()

        self.documents_directory = Path(
            settings.DOCUMENTS_PATH
        ).resolve()

        self.manifest_path = (
            self.documents_directory / self.MANIFEST_FILENAME
        )

    # ==========================================
    # FILE DISCOVERY
    # ==========================================

    def discover_files(
        self,
        directory: Optional[Path] = None,
        recursive: Optional[bool] = None,
    ) -> list[Path]:
        """
        Find supported documents in a directory.
        """

        source_directory = Path(
            directory or settings.DOCUMENTS_PATH
        ).resolve()

        if recursive is None:
            recursive = settings.INGESTION_RECURSIVE

        if not source_directory.exists():
            raise FileNotFoundError(
                f"Documents directory does not exist: {source_directory}"
            )

        if not source_directory.is_dir():
            raise NotADirectoryError(
                f"Expected a directory, received: {source_directory}"
            )

        iterator = (
            source_directory.rglob("*")
            if recursive
            else source_directory.iterdir()
        )

        files = [
            path
            for path in iterator
            if path.is_file()
            and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]

        return sorted(files)

    # ==========================================
    # FILE HASHING
    # ==========================================

    @staticmethod
    def calculate_file_hash(
        file_path: Path,
    ) -> str:
        """
        Calculate SHA-256 hash of a file.

        Reading in blocks avoids loading large files into memory.
        """

        sha256 = hashlib.sha256()

        with file_path.open("rb") as file:

            for block in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                sha256.update(block)

        return sha256.hexdigest()

    # ==========================================
    # MANIFEST MANAGEMENT
    # ==========================================

    def _load_manifest(self) -> dict:
        """
        Load previously ingested file hashes.

        The manifest is persistent across application restarts.
        """

        if not self.manifest_path.exists():
            return {}

        try:

            with self.manifest_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                manifest = json.load(file)

            if not isinstance(manifest, dict):

                logger.warning(
                    "Invalid ingestion manifest structure. "
                    "Starting with an empty manifest."
                )

                return {}

            return manifest

        except (json.JSONDecodeError, OSError) as exc:

            logger.warning(
                "Could not read ingestion manifest: %s",
                exc,
            )

            return {}

    def _save_manifest(
        self,
        manifest: dict,
    ) -> None:
        """
        Save ingestion information atomically.

        This prevents partially written manifest files.
        """

        self.manifest_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = self.manifest_path.with_suffix(
            ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4,
            )

        temporary_path.replace(self.manifest_path)

    # ==========================================
    # SINGLE FILE INGESTION
    # ==========================================

    def ingest_file(
        self,
        file_path: str | Path,
    ) -> dict:
        """
        Ingest one document.

        This method forces ingestion even if the file
        was previously ingested.
        """

        path = Path(file_path).resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"Document does not exist: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Expected a file, received: {path}"
            )

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {path.suffix}"
            )

        file_hash = self.calculate_file_hash(path)

        result = self._process_file(
            path=path,
            file_hash=file_hash,
        )

        if result["status"] == "success":

            manifest = self._load_manifest()

            manifest[str(path)] = {
                "file_hash": file_hash,
                "file_name": path.name,
            }

            self._save_manifest(manifest)

        return result

    # ==========================================
    # PROCESS SINGLE FILE
    # ==========================================

    def _process_file(
        self,
        path: Path,
        file_hash: str,
    ) -> dict:
        """
        Load, chunk, and store a document.

        New vectors are stored before old vectors are removed.
        """

        # --------------------------------------
        # STEP 1: LOAD DOCUMENT
        # --------------------------------------

        loaded_documents = self.loader.load(path)

        if not loaded_documents:

            return {
                "file": path.name,
                "status": "skipped",
                "reason": "No readable text was extracted.",
                "loaded_sections": 0,
                "chunks_created": 0,
                "chunks_stored": 0,
            }

        # Add file metadata to each document.

        for document in loaded_documents:

            document.metadata.update(
                {
                    "file_hash": file_hash,
                    "source": path.name,
                    "source_path": str(path),
                }
            )

        # --------------------------------------
        # STEP 2: SPLIT INTO CHUNKS
        # --------------------------------------

        chunks = self.chunker.split_documents(
            loaded_documents
        )

        if not chunks:

            return {
                "file": path.name,
                "status": "skipped",
                "reason": "No chunks were generated.",
                "loaded_sections": len(loaded_documents),
                "chunks_created": 0,
                "chunks_stored": 0,
            }

        # --------------------------------------
        # STEP 3: GET OLD VECTOR IDS
        # --------------------------------------

        old_document_ids = (
            self.vector_store.get_ids_by_source_path(
                str(path)
            )
        )

        # --------------------------------------
        # STEP 4: STORE NEW CHUNKS
        # --------------------------------------

        stored_ids = self.vector_store.add_documents(
            chunks
        )

        if not stored_ids:

            raise RuntimeError(
                f"No chunks were stored for document: {path.name}"
            )

        # --------------------------------------
        # STEP 5: DELETE OLD VERSION
        # --------------------------------------

        new_document_ids = set(stored_ids)

        obsolete_ids = [
            document_id
            for document_id in old_document_ids
            if document_id not in new_document_ids
        ]

        if obsolete_ids:

            self.vector_store.delete_by_ids(
                obsolete_ids
            )

        # --------------------------------------
        # STEP 6: RETURN RESULT
        # --------------------------------------

        return {
            "file": path.name,
            "status": "success",
            "loaded_sections": len(loaded_documents),
            "chunks_created": len(chunks),
            "chunks_stored": len(stored_ids),
            "document_ids": stored_ids,
        }

    # ==========================================
    # INCREMENTAL DIRECTORY INGESTION
    # ==========================================

    def ingest_directory(
        self,
        directory: Optional[str | Path] = None,
        recursive: Optional[bool] = None,
    ) -> dict:
        """
        Ingest only new or modified documents.

        Unchanged documents are skipped using SHA-256 hashes.

        The ChromaDB source is also checked before skipping.
        """

        source_directory = Path(
            directory or settings.DOCUMENTS_PATH
        ).resolve()

        files = self.discover_files(
            directory=source_directory,
            recursive=recursive,
        )

        manifest = self._load_manifest()

        results = []

        for file_path in files:

            try:

                path = file_path.resolve()
                path_key = str(path)

                # ----------------------------------
                # STEP 1: CALCULATE FILE HASH
                # ----------------------------------

                current_hash = self.calculate_file_hash(
                    path
                )

                previous_record = manifest.get(
                    path_key,
                    {},
                )

                if not isinstance(previous_record, dict):
                    previous_record = {}

                previous_hash = previous_record.get(
                    "file_hash"
                )

                # ----------------------------------
                # STEP 2: CHECK UNCHANGED DOCUMENT
                # ----------------------------------

                if previous_hash == current_hash:

                    vectors_exist = (
                        self.vector_store.source_exists(
                            path_key
                        )
                    )

                    if vectors_exist:

                        logger.info(
                            "Skipping unchanged document: %s",
                            path.name,
                        )

                        results.append(
                            {
                                "file": path.name,
                                "status": "unchanged",
                                "reason": "Document has not changed.",
                                "loaded_sections": 0,
                                "chunks_created": 0,
                                "chunks_stored": 0,
                            }
                        )

                        continue

                    logger.warning(
                        "Manifest exists but ChromaDB vectors "
                        "are missing. Re-ingesting: %s",
                        path.name,
                    )

                # ----------------------------------
                # STEP 3: NEW OR MODIFIED DOCUMENT
                # ----------------------------------

                if previous_hash is None:

                    logger.info(
                        "New document detected: %s",
                        path.name,
                    )

                else:

                    logger.info(
                        "Modified document detected: %s",
                        path.name,
                    )

                result = self._process_file(
                    path=path,
                    file_hash=current_hash,
                )

                results.append(result)

                # ----------------------------------
                # STEP 4: UPDATE MANIFEST
                # ----------------------------------

                if result["status"] == "success":

                    manifest[path_key] = {
                        "file_hash": current_hash,
                        "file_name": path.name,
                    }

                    self._save_manifest(manifest)

            except Exception as exc:

                logger.exception(
                    "Failed to ingest document: %s",
                    file_path.name,
                )

                results.append(
                    {
                        "file": file_path.name,
                        "status": "failed",
                        "error": str(exc),
                        "loaded_sections": 0,
                        "chunks_created": 0,
                        "chunks_stored": 0,
                    }
                )

        # ======================================
        # SUMMARY
        # ======================================

        successful = [
            item
            for item in results
            if item["status"] == "success"
        ]

        failed = [
            item
            for item in results
            if item["status"] == "failed"
        ]

        skipped = [
            item
            for item in results
            if item["status"] == "skipped"
        ]

        unchanged = [
            item
            for item in results
            if item["status"] == "unchanged"
        ]

        return {
            "directory": str(source_directory),
            "total_files": len(files),
            "successful_files": len(successful),
            "failed_files": len(failed),
            "skipped_files": len(skipped),
            "unchanged_files": len(unchanged),
            "total_chunks_created": sum(
                item["chunks_created"]
                for item in results
            ),
            "total_chunks_stored": sum(
                item["chunks_stored"]
                for item in results
            ),
            "results": results,
        }

    # ==========================================
    # VECTOR STORE OPERATIONS
    # ==========================================

    def get_stored_document_count(self) -> int:
        """
        Return the number of chunks stored in ChromaDB.
        """

        return self.vector_store.get_collection_count()

    # ==========================================
    # DELETE DOCUMENT
    # ==========================================

    def delete_document(
        self,
        source: str,
    ) -> None:
        """
        Delete all stored chunks belonging to a source.

        Accepts either a full file path or a filename.
        """

        if not source or not source.strip():
            raise ValueError(
                "Document source cannot be empty."
            )

        source_path = Path(source)

        manifest = self._load_manifest()

        if source_path.is_absolute():

            resolved_path = str(
                source_path.resolve()
            )

            self.vector_store.delete_by_source_path(
                resolved_path
            )

            matching_keys = [
                key
                for key in manifest
                if key == resolved_path
            ]

        else:

            self.vector_store.delete_by_source(
                source
            )

            matching_keys = [
                key
                for key, value in manifest.items()
                if isinstance(value, dict)
                and value.get("file_name") == source
            ]

        for key in matching_keys:
            manifest.pop(key, None)

        self._save_manifest(manifest)
