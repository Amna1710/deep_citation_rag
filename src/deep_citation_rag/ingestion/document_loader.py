
from pathlib import Path

import pymupdf
import markdown

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P

from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".docx",
}


class DocumentLoader:
    """
    Loads PDF, Markdown, HTML, and DOCX documents.

    Returns LangChain Document objects with source metadata.
    """

    @staticmethod
    def load(file_path: str | Path) -> list[Document]:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Expected a file, received: {path}"
            )

        extension = path.suffix.lower()

        if extension == ".pdf":
            return DocumentLoader._load_pdf(path)

        elif extension in {".md", ".markdown"}:
            return DocumentLoader._load_markdown(path)

        elif extension in {".html", ".htm"}:
            return DocumentLoader._load_html(path)

        elif extension == ".docx":
            return DocumentLoader._load_docx(path)

        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # ==========================================
    # PDF
    # ==========================================

    @staticmethod
    def _load_pdf(path: Path) -> list[Document]:

        documents = []

        with pymupdf.open(path) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "file_type": "pdf",
                            "page_number": page_number,
                            "section": None,
                        },
                    )
                )

        return documents

    # ==========================================
    # MARKDOWN
    # ==========================================

    @staticmethod
    def _load_markdown(path: Path) -> list[Document]:

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            return []

        html_content = markdown.markdown(
            text,
            extensions=["extra", "toc"],
        )

        soup = BeautifulSoup(
            html_content,
            "html.parser",
        )

        documents = []

        current_section = "Introduction"
        section_content = []

        def save_section():

            content = "\n".join(
                section_content
            ).strip()

            if content:

                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "file_type": "markdown",
                            "page_number": None,
                            "section": current_section,
                        },
                    )
                )

        for element in soup.find_all(
            [
                "h1", "h2", "h3",
                "h4", "h5", "h6",
                "p", "li", "pre", "blockquote",
            ]
        ):

            element_text = element.get_text(
                " ",
                strip=True,
            )

            if not element_text:
                continue

            if element.name in {
                "h1", "h2", "h3",
                "h4", "h5", "h6",
            }:

                save_section()

                current_section = element_text
                section_content = []

            else:
                section_content.append(element_text)

        save_section()

        return documents

    # ==========================================
    # HTML
    # ==========================================

    @staticmethod
    def _load_html(path: Path) -> list[Document]:

        html_content = path.read_text(
            encoding="utf-8"
        )

        soup = BeautifulSoup(
            html_content,
            "html.parser",
        )

        for element in soup(
            ["script", "style", "noscript", "svg"]
        ):
            element.decompose()

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else path.stem
        )

        documents = []

        current_section = title
        section_content = []

        def save_section():

            content = "\n".join(
                section_content
            ).strip()

            if content:

                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "file_type": "html",
                            "page_number": None,
                            "section": current_section,
                            "document_title": title,
                        },
                    )
                )

        body = soup.body if soup.body else soup

        for element in body.find_all(
            [
                "h1", "h2", "h3",
                "h4", "h5", "h6",
                "p", "li", "pre", "blockquote",
            ]
        ):

            element_text = element.get_text(
                " ",
                strip=True,
            )

            if not element_text:
                continue

            if element.name in {
                "h1", "h2", "h3",
                "h4", "h5", "h6",
            }:

                save_section()

                current_section = element_text
                section_content = []

            else:
                section_content.append(element_text)

        save_section()

        return documents

    # ==========================================
    # DOCX
    # ==========================================

    @staticmethod
    def _load_docx(path: Path) -> list[Document]:

        docx_file = DocxDocument(path)

        documents = []

        current_section = "Introduction"
        section_content = []

        def save_section():

            content = "\n".join(
                section_content
            ).strip()

            if content:

                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "file_type": "docx",
                            "page_number": None,
                            "section": current_section,
                        },
                    )
                )

        # Process paragraphs and tables in their original
        # document-body order.

        for element in docx_file.element.body.iterchildren():

            # --------------------------------------
            # PARAGRAPH
            # --------------------------------------

            if isinstance(element, CT_P):

                paragraph = Paragraph(
                    element,
                    docx_file,
                )

                text = paragraph.text.strip()

                if not text:
                    continue

                style_name = (
                    paragraph.style.name
                    if paragraph.style
                    else ""
                )

                if style_name.startswith("Heading"):

                    save_section()

                    current_section = text
                    section_content = []

                else:
                    section_content.append(text)

            # --------------------------------------
            # TABLE
            # --------------------------------------

            elif isinstance(element, CT_Tbl):

                table = Table(
                    element,
                    docx_file,
                )

                for row in table.rows:

                    cells = []

                    for cell in row.cells:

                        cell_text = " / ".join(
                            paragraph.text.strip()
                            for paragraph in cell.paragraphs
                            if paragraph.text.strip()
                        )

                        if cell_text:
                            cells.append(cell_text)

                    row_text = " | ".join(cells)

                    if row_text:
                        section_content.append(row_text)

        save_section()

        return documents
