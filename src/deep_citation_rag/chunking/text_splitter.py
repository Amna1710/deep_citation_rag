
import hashlib
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from deep_citation_rag.core.config import settings


class DocumentChunker:
    """
    Splits LangChain Documents into smaller chunks.

    Preserves original document metadata and adds:
    - chunk_id
    - chunk_index
    - start_offset
    - end_offset
    - original_text_length

    Chunk IDs include the document file hash so that
    modified document versions receive different IDs.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):

        self.chunk_size = (
            chunk_size
            if chunk_size is not None
            else settings.CHUNK_SIZE
        )

        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else settings.CHUNK_OVERLAP
        )

        if self.chunk_size <= 0:
            raise ValueError(
                "chunk_size must be greater than zero."
            )

        if self.chunk_overlap < 0:
            raise ValueError(
                "chunk_overlap cannot be negative."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
            add_start_index=True,
        )

    # ==========================================
    # CHUNK ID GENERATION
    # ==========================================

    @staticmethod
    def _generate_chunk_id(
        document: Document,
        document_index: int,
        chunk_index: int,
        start_offset: int,
    ) -> str:

        source = document.metadata.get("source", "unknown")
        source_path = document.metadata.get("source_path", "")
        file_hash = document.metadata.get("file_hash", "")
        page = document.metadata.get("page_number", "")
        section = document.metadata.get("section", "")

        unique_value = (
            f"{source}|{source_path}|{file_hash}|"
            f"{document_index}|{page}|{section}|"
            f"{chunk_index}|{start_offset}"
        )

        return hashlib.sha256(
            unique_value.encode("utf-8")
        ).hexdigest()[:32]

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:

        chunked_documents = []

        for document_index, document in enumerate(documents):

            if not document.page_content.strip():
                continue

            original_text = document.page_content

            chunks = self.splitter.split_documents(
                [document]
            )

            for chunk_index, chunk in enumerate(chunks):

                start_offset = chunk.metadata.pop(
                    "start_index",
                    None,
                )

                if start_offset is None:
                    start_offset = -1
                    end_offset = -1
                else:
                    end_offset = (
                        start_offset + len(chunk.page_content)
                    )

                chunk_id = self._generate_chunk_id(
                    document=document,
                    document_index=document_index,
                    chunk_index=chunk_index,
                    start_offset=start_offset,
                )

                chunk.metadata.update(
                    {
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_index,
                        "start_offset": start_offset,
                        "end_offset": end_offset,
                        "original_text_length": len(original_text),
                    }
                )

                chunked_documents.append(chunk)

        return chunked_documents
