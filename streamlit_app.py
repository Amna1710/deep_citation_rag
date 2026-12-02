
import json
import time
from datetime import datetime
from html import escape
from io import BytesIO
from typing import Any, Optional

import requests
import streamlit as st

from google_sheets_logger import append_chat_history


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Deep Citation RAG",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Deep Citation RAG")
st.caption(
    "Document ingestion, semantic retrieval, reranking, "
    "and source-grounded answers"
)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_API_BASE_URL = st.secrets.get(
    "API_BASE",
    "http://127.0.0.1:8000"
).rstrip("/")

SUPPORTED_FILE_TYPES = [
    "pdf",
    "html",
    "docx",
    "md",
    "txt",
]


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_SESSION_STATE = {
    "messages": [],
    "last_response": None,
    "document_stats": None,
    "request_history": [],
    "api_response": None,
}

for key, value in DEFAULT_SESSION_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = DEFAULT_API_BASE_URL


# ============================================================
# API URL HELPERS
# ============================================================

def normalize_base_url(base_url: str) -> str:
    """Remove trailing slashes from the API base URL."""
    return base_url.strip().rstrip("/")


def get_api_root(base_url: str) -> str:
    """
    Convert:
        http://127.0.0.1:8000/api/v1
    Into:
        http://127.0.0.1:8000
    """
    base_url = normalize_base_url(base_url)

    if base_url.endswith("/api/v1"):
        return base_url[:-7]

    return base_url


def build_endpoint_url(
    base_url: str,
    endpoint: str,
) -> str:
    """Build a complete API endpoint URL."""

    base_url = normalize_base_url(base_url)
    endpoint = endpoint.strip()

    if not endpoint.startswith("/"):
        endpoint = f"/{endpoint}"

    return f"{base_url}{endpoint}"


# ============================================================
# GENERAL API REQUEST FUNCTION
# ============================================================

def api_request(
    method: str,
    endpoint: str,
    *,
    base_url: Optional[str] = None,
    params: Optional[dict] = None,
    json_body: Optional[dict] = None,
    files: Optional[dict] = None,
    data: Optional[dict] = None,
    headers: Optional[dict] = None,
    timeout: int = 300,
) -> dict:
    """
    Send an HTTP request and return a consistent response object.

    HTTP errors are returned as response data instead of being
    raised, so Streamlit can display the API's error message.
    """

    selected_base_url = (
        base_url
        or st.session_state.get(
            "api_base_url",
            DEFAULT_API_BASE_URL,
        )
    )

    url = build_endpoint_url(
        selected_base_url,
        endpoint,
    )

    request_headers = headers or {}

    start_time = time.perf_counter()

    try:
        response = requests.request(
            method=method.upper(),
            url=url,
            params=params,
            json=json_body,
            files=files,
            data=data,
            headers=request_headers,
            timeout=timeout,
        )

        elapsed_time = time.perf_counter() - start_time

        try:
            response_body = response.json()
            response_type = "json"

        except ValueError:
            response_body = response.text
            response_type = "text"

        result = {
            "success": response.ok,
            "status_code": response.status_code,
            "method": method.upper(),
            "url": response.url,
            "elapsed_time": round(elapsed_time, 3),
            "response_type": response_type,
            "body": response_body,
            "headers": dict(response.headers),
        }

    except requests.exceptions.Timeout:
        elapsed_time = time.perf_counter() - start_time

        result = {
            "success": False,
            "status_code": None,
            "method": method.upper(),
            "url": url,
            "elapsed_time": round(elapsed_time, 3),
            "response_type": "error",
            "body": {
                "detail": "The API request timed out."
            },
            "headers": {},
        }

    except requests.exceptions.ConnectionError:
        elapsed_time = time.perf_counter() - start_time

        result = {
            "success": False,
            "status_code": None,
            "method": method.upper(),
            "url": url,
            "elapsed_time": round(elapsed_time, 3),
            "response_type": "error",
            "body": {
                "detail": (
                    "Could not connect to the API. "
                    "Check whether FastAPI is running."
                )
            },
            "headers": {},
        }

    except requests.exceptions.RequestException as exc:
        elapsed_time = time.perf_counter() - start_time

        result = {
            "success": False,
            "status_code": None,
            "method": method.upper(),
            "url": url,
            "elapsed_time": round(elapsed_time, 3),
            "response_type": "error",
            "body": {
                "detail": str(exc)
            },
            "headers": {},
        }

    # Store request history.
    st.session_state.request_history.insert(
        0,
        {
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            **result,
        },
    )

    st.session_state.request_history = (
        st.session_state.request_history[:50]
    )

    return result


# ============================================================
# API RESPONSE DISPLAY
# ============================================================

def render_api_result(
    result: dict,
    show_headers: bool = False,
):
    """Display the complete API response."""

    if not result:
        return

    status_code = result.get("status_code")

    st.markdown("#### API Response")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "HTTP Status",
            status_code if status_code is not None else "Error",
        )

    with col2:
        st.metric(
            "Response Time",
            f"{result.get('elapsed_time', 0)} sec",
        )

    with col3:
        st.metric(
            "Method",
            result.get("method", "N/A"),
        )

    st.caption(
        f"Request URL: {result.get('url', 'N/A')}"
    )

    if result.get("success"):
        st.success("Request completed successfully.")
    else:
        st.error("Request failed.")

    body = result.get("body")

    if isinstance(body, (dict, list)):
        st.json(body)
    else:
        st.text(body if body is not None else "")

    if show_headers:
        with st.expander("Response Headers"):
            st.json(result.get("headers", {}))


# ============================================================
# CITATION HELPERS
# ============================================================

def get_citation_value(
    citation: dict,
    metadata: dict,
    *field_names: str,
):
    """
    Return the first available value from the citation
    or its metadata.
    """

    for field in field_names:
        value = citation.get(field)

        if value is not None and value != "":
            return value

    for field in field_names:
        value = metadata.get(field)

        if value is not None and value != "":
            return value

    return None


def format_score(value):
    """Format a numeric retrieval score."""

    if value is None:
        return "Not provided"

    try:
        return f"{float(value):.4f}"

    except (TypeError, ValueError):
        return str(value)


# ============================================================
# CITATION PANEL
# ============================================================

def render_citation_panel(citations):
    """
    Display complete source citation information.
    """

    if not citations:
        st.info(
            "No source citations were returned by the API."
        )
        return

    if isinstance(citations, dict):
        citations = list(citations.values())

    if not isinstance(citations, list):
        st.warning(
            "The citation response has an unsupported format."
        )
        return

    st.markdown("### 📚 Sources & Citations")

    st.caption(
        f"{len(citations)} citation(s) returned."
    )

    for index, citation in enumerate(
        citations,
        start=1,
    ):

        if not isinstance(citation, dict):
            continue

        metadata = citation.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        citation_id = get_citation_value(
            citation,
            metadata,
            "citation_id",
            "id",
        ) or f"C{index}"

        document_name = get_citation_value(
            citation,
            metadata,
            "document_title",
            "filename",
            "file_name",
            "source_title",
        )

        source = get_citation_value(
            citation,
            metadata,
            "source",
        )

        source_path = get_citation_value(
            citation,
            metadata,
            "source_path",
            "file_path",
            "path",
        )

        file_type = get_citation_value(
            citation,
            metadata,
            "file_type",
            "extension",
        )

        if not document_name and source_path:
            document_name = str(source_path).replace(
                "\\",
                "/",
            ).split("/")[-1]

        if not document_name:
            document_name = source or "Unknown document"

        page_number = get_citation_value(
            citation,
            metadata,
            "page_number",
            "page",
        )

        section = get_citation_value(
            citation,
            metadata,
            "section",
            "heading",
        )

        document_id = get_citation_value(
            citation,
            metadata,
            "document_id",
        )

        chunk_id = get_citation_value(
            citation,
            metadata,
            "chunk_id",
        )

        chunk_index = get_citation_value(
            citation,
            metadata,
            "chunk_index",
        )

        rerank_score = get_citation_value(
            citation,
            metadata,
            "rerank_score",
        )

        vector_distance = get_citation_value(
            citation,
            metadata,
            "vector_distance",
        )

        snippet = get_citation_value(
            citation,
            metadata,
            "snippet",
            "quote",
            "content",
            "text",
        )

        start_offset = get_citation_value(
            citation,
            metadata,
            "start_offset",
        )

        end_offset = get_citation_value(
            citation,
            metadata,
            "end_offset",
        )

        with st.container(border=True):

            st.markdown(
                f"### [{citation_id}] {document_name}"
            )

            st.markdown("**Document Information**")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**File Type**")

                st.write(
                    str(file_type).upper()
                    if file_type
                    else "Not available"
                )

                st.markdown("**Page Number**")

                st.write(
                    page_number
                    if page_number is not None
                    else "Not available"
                )

                st.markdown("**Section**")

                st.write(
                    section or "Not available"
                )

            with col2:

                st.markdown("**Source**")

                st.write(
                    source or "Not available"
                )

                st.markdown("**Document ID**")

                st.write(
                    document_id or "Not available"
                )

                st.markdown("**Chunk Index**")

                st.write(
                    chunk_index
                    if chunk_index is not None
                    else "Not available"
                )

            if chunk_id is not None:
                st.markdown("**Chunk ID**")
                st.write(chunk_id)

            st.markdown("**Complete Source Path**")

            if source_path:
                st.code(
                    str(source_path),
                    language=None,
                )
            else:
                st.caption(
                    "Source path was not returned by the API."
                )

            st.divider()

            st.markdown("**Retrieval Scores**")

            score_col1, score_col2 = st.columns(2)

            with score_col1:
                st.metric(
                    "Reranking Score",
                    format_score(rerank_score),
                )

            with score_col2:
                st.metric(
                    "Vector Distance",
                    format_score(vector_distance),
                )

            st.divider()

            st.markdown("**Supporting Snippet**")

            if snippet:
                st.markdown(
                    f"> {snippet}"
                )
            else:
                st.caption(
                    "No supporting snippet was returned."
                )

            if (
                start_offset is not None
                or end_offset is not None
            ):

                st.caption(
                    f"Character offsets: "
                    f"{start_offset if start_offset is not None else 'N/A'}"
                    f" – "
                    f"{end_offset if end_offset is not None else 'N/A'}"
                )


# ============================================================
# GOOGLE SHEETS CHAT HISTORY INTEGRATION
# ============================================================

def save_chat_to_google_sheets(
    question: str,
    response_data: dict,
    timestamp: str,
):
    """
    Save one successful chat exchange to Google Sheets.

    The Google Sheets logger uses only the first citation
    in the existing citation panel.

    All citations remain unchanged in the application.
    """

    try:

        answer = response_data.get(
            "answer",
            "",
        )

        saved, message = append_chat_history(
            question=question,
            answer=answer,
            timestamp=timestamp,
            response_data=response_data,
        )

        if saved:
            st.success(
                "Chat history successfully saved to Google Sheets."
            )
        else:
            st.warning(
                message
            )

    except Exception as exc:

        # Google Sheets logging must never interrupt RAG chat.
        st.warning(
            f"Google Sheets logging could not be completed: {exc}"
        )


# ============================================================
# CHAT HISTORY PDF EXPORT
# ============================================================

def _pdf_text(value) -> str:
    """
    Prepare text for ReportLab Paragraph.

    ReportLab's built-in Helvetica font supports Western characters.
    Characters outside the Windows-1252 range are replaced safely.
    """
    if value is None:
        return ""

    text = str(value)
    text = text.encode("cp1252", errors="replace").decode("cp1252")
    return escape(text).replace("\r\n", "\n").replace("\n", "<br/>")


def generate_chat_history_pdf(messages: list) -> bytes:
    """
    Generate a PDF containing the conversation history and citations.

    The PDF is generated in memory; no temporary file is created.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import (
            getSampleStyleSheet,
            ParagraphStyle,
        )
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            HRFlowable,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PDF export requires ReportLab. Install it with: "
            "python -m pip install reportlab"
        ) from exc

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Deep Citation RAG - Chat History",
        author="Deep Citation RAG",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ChatPDFTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=24,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "ChatPDFSubtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#666666"),
        spaceAfter=16,
    )

    question_style = ParagraphStyle(
        "ChatPDFQuestion",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=5,
    )

    answer_style = ParagraphStyle(
        "ChatPDFAnswer",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        spaceAfter=8,
        wordWrap="CJK",
    )

    citation_heading_style = ParagraphStyle(
        "ChatPDFCitationHeading",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#285A84"),
        spaceBefore=6,
        spaceAfter=3,
    )

    citation_style = ParagraphStyle(
        "ChatPDFCitation",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        leftIndent=8,
        spaceAfter=6,
        wordWrap="CJK",
    )

    small_style = ParagraphStyle(
        "ChatPDFSmall",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#666666"),
        spaceAfter=5,
    )

    story = [
        Paragraph("Deep Citation RAG", title_style),
        Paragraph("Chat Conversation History", subtitle_style),
        Paragraph(
            f"<b>Exported:</b> {_pdf_text(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
            small_style,
        ),
        Paragraph(
            f"<b>Total exchanges:</b> {len(messages)}",
            small_style,
        ),
        Spacer(1, 5 * mm),
        HRFlowable(
            width="100%",
            thickness=0.8,
            color=colors.HexColor("#B7C9D6"),
        ),
        Spacer(1, 3 * mm),
    ]

    for index, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            continue

        question = message.get("question") or "Question not available"
        answer = message.get("answer") or "Answer not available"
        timestamp = message.get("timestamp") or "Timestamp not recorded"
        citations = message.get("citations") or []

        story.append(
            Paragraph(
                f"Question {index}: {_pdf_text(question)}",
                question_style,
            )
        )
        story.append(
            Paragraph(
                f"<b>Time:</b> {_pdf_text(timestamp)}",
                small_style,
            )
        )
        story.append(
            Paragraph("<b>Answer</b>", citation_heading_style)
        )
        story.append(
            Paragraph(_pdf_text(answer), answer_style)
        )

        if citations:
            story.append(
                Paragraph("Supporting Sources", citation_heading_style)
            )

            if isinstance(citations, dict):
                citations = list(citations.values())

            for citation_index, citation in enumerate(citations, start=1):
                if not isinstance(citation, dict):
                    continue

                metadata = citation.get("metadata") or {}
                if not isinstance(metadata, dict):
                    metadata = {}

                def citation_value(*keys):
                    for key in keys:
                        value = citation.get(key)
                        if value is not None and value != "":
                            return value
                    for key in keys:
                        value = metadata.get(key)
                        if value is not None and value != "":
                            return value
                    return None

                citation_id = citation_value("citation_id", "id") or str(citation_index)
                title = citation_value(
                    "document_title", "filename", "file_name", "source_title"
                )
                source = citation_value("source")
                source_path = citation_value("source_path", "file_path", "path")
                page = citation_value("page_number", "page")
                section = citation_value("section", "heading")
                file_type = citation_value("file_type", "extension")
                snippet = citation_value("snippet", "quote", "content", "text")
                start_offset = citation_value("start_offset")
                end_offset = citation_value("end_offset")

                if not title and source_path:
                    title = str(source_path).replace("\\", "/").split("/")[-1]
                if not title:
                    title = source or "Unknown document"

                citation_lines = [
                    f"<b>[{_pdf_text(citation_id)}] {_pdf_text(title)}</b>"
                ]

                if source:
                    citation_lines.append(
                        f"<b>Source:</b> {_pdf_text(source)}"
                    )
                if source_path:
                    citation_lines.append(
                        f"<b>Path:</b> {_pdf_text(source_path)}"
                    )
                if file_type:
                    citation_lines.append(
                        f"<b>File type:</b> {_pdf_text(file_type)}"
                    )
                if page is not None:
                    citation_lines.append(
                        f"<b>Page:</b> {_pdf_text(page)}"
                    )
                if section:
                    citation_lines.append(
                        f"<b>Section:</b> {_pdf_text(section)}"
                    )
                if start_offset is not None or end_offset is not None:
                    citation_lines.append(
                        f"<b>Character offsets:</b> "
                        f"{_pdf_text(start_offset if start_offset is not None else 'N/A')} - "
                        f"{_pdf_text(end_offset if end_offset is not None else 'N/A')}"
                    )
                if snippet:
                    citation_lines.append(
                        f"<b>Supporting quote:</b> {_pdf_text(snippet)}"
                    )

                story.append(
                    Paragraph("<br/>".join(citation_lines), citation_style)
                )
        else:
            story.append(
                Paragraph(
                    "No citation details were saved for this exchange.",
                    small_style,
                )
            )

        story.append(Spacer(1, 3 * mm))
        story.append(
            HRFlowable(
                width="100%",
                thickness=0.5,
                color=colors.HexColor("#D9E1E8"),
            )
        )

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(
            A4[0] - 18 * mm,
            10 * mm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    return buffer.getvalue()


# ============================================================
# CHAT FILTER BUILDER
# ============================================================

def build_chat_filters() -> Optional[dict]:

    st.markdown("#### 🔎 Search Filters")

    col1, col2 = st.columns(2)

    with col1:

        selected_file_type = st.selectbox(
            "File Type",
            options=[
                "All",
                "PDF",
                "HTML",
                "DOCX",
                "Markdown",
                "TXT",
            ],
            key="chat_file_type",
        )

        source = st.text_input(
            "Source",
            placeholder="Enter exact source filename or source value",
            key="chat_source",
        )

        page_number = st.number_input(
            "Page Number",
            min_value=0,
            value=0,
            step=1,
            help="Enter 0 to search all pages.",
            key="chat_page_number",
        )

    with col2:

        source_path = st.text_input(
            "Source Path",
            placeholder="Enter exact document source path",
            key="chat_source_path",
        )

        section = st.text_input(
            "Section",
            placeholder="Enter exact section name",
            key="chat_section",
        )

    filters = []

    if selected_file_type != "All":

        file_type_mapping = {
            "PDF": "pdf",
            "HTML": "html",
            "DOCX": "docx",
            "Markdown": "markdown",
            "TXT": "txt",
        }

        filters.append({
            "file_type": file_type_mapping[
                selected_file_type
            ]
        })

    if source.strip():
        filters.append({
            "source": source.strip()
        })

    if source_path.strip():
        filters.append({
            "source_path": source_path.strip()
        })

    if page_number > 0:
        filters.append({
            "page_number": int(page_number)
        })

    if section.strip():
        filters.append({
            "section": section.strip()
        })

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {
        "$and": filters
    }


# ============================================================
# CHAT PAGE
# ============================================================

def chat_page():

    st.header("💬 Chat with Your Documents")

    st.write(
        "Ask questions about your indexed documents. "
        "The system retrieves relevant chunks, reranks them, "
        "and generates an answer with source citations."
    )

    with st.expander(
        "Search Filters",
        expanded=True,
    ):

        active_filters = build_chat_filters()

        if active_filters:
            st.caption("Active metadata filters:")
            st.json(active_filters)

        else:
            st.caption(
                "No filters selected. Searching across all indexed documents."
            )

    col1, col2 = st.columns([3, 1])

    with col1:

        question = st.text_area(
            "Your Question",
            placeholder="Ask a question about your documents...",
            height=110,
            key="chat_question",
        )

    with col2:

        top_k = st.slider(
            "Number of Retrieved Chunks",
            min_value=1,
            max_value=12,
            value=4,
            key="chat_top_k",
        )

        st.write("")

        submit_question = st.button(
            "Submit Question",
            type="primary",
            use_container_width=True,
        )

    if submit_question:

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            request_body = {
                "question": question.strip(),
                "top_k": top_k,
                "filters": active_filters,
            }

            with st.spinner(
                "Retrieving documents and generating your answer..."
            ):

                result = api_request(
                    "POST",
                    "/api/v1/chat/answer",
                    json_body=request_body,
                    timeout=300,
                )

            st.session_state.last_response = result

            if result.get("success"):

                response_data = result.get("body") or {}

                chat_timestamp = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                # ------------------------------------------------
                # SAVE CHAT IN STREAMLIT SESSION HISTORY
                # ------------------------------------------------

                st.session_state.messages.append({
                    "question": question.strip(),
                    "answer": response_data.get(
                        "answer",
                        "No answer returned.",
                    ),
                    "timestamp": chat_timestamp,
                    "citations": (
                        response_data.get("citation_panel")
                        or response_data.get("citations")
                        or []
                    ),
                    "retrieval_count": response_data.get(
                        "retrieval_count"
                    ),
                    "comparison_score": response_data.get(
                        "comparison_score"
                    ),
                    "sub_queries": response_data.get(
                        "sub_queries",
                        [],
                    ),
                })

                # ------------------------------------------------
                # APPEND CHAT TO GOOGLE SHEETS
                # ------------------------------------------------

                save_chat_to_google_sheets(
                    question=question.strip(),
                    response_data=response_data,
                    timestamp=chat_timestamp,
                )

            else:

                st.error(
                    "The chat request failed."
                )

    result = st.session_state.last_response

    if result:

        if result.get("success"):

            response_data = result.get("body") or {}

            st.divider()

            st.subheader("Answer")

            answer = response_data.get(
                "answer",
                "No answer returned by the API.",
            )

            st.markdown(answer)

            # ------------------------------------------------
            # ANSWER COMPARISON SCORE
            # ------------------------------------------------

            comparison_score = response_data.get(
                "comparison_score"
            )

            if comparison_score is not None:

                st.metric(
                    "Answer / Source Comparison Score",
                    f"{comparison_score}/10",
                    help=(
                        "Evaluates the generated answer against "
                        "the original question and the highest-ranked "
                        "source passage."
                    ),
                )

            else:

                st.caption(
                    "Answer/source comparison score is unavailable "
                    "for this response."
                )

            with st.expander("Retrieval Information"):

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Retrieved Chunks",
                        response_data.get(
                            "retrieval_count",
                            "N/A",
                        ),
                    )

                with col2:
                    st.metric(
                        "Insufficient Evidence",
                        str(
                            response_data.get(
                                "insufficient_evidence",
                                "N/A",
                            )
                        ),
                    )

                sub_queries = response_data.get(
                    "sub_queries",
                    [],
                )

                if sub_queries:

                    st.markdown("**Decomposed Queries**")

                    for query_index, sub_query in enumerate(
                        sub_queries,
                        start=1,
                    ):
                        st.write(
                            f"{query_index}. {sub_query}"
                        )

            citations = (
                response_data.get("citation_panel")
                or response_data.get("citations")
                or []
            )

            render_citation_panel(citations)

            with st.expander(
                "View Complete API JSON Response"
            ):
                st.json(response_data)

        else:
            render_api_result(result)

    # --------------------------------------------------------
    # DOWNLOAD CHAT HISTORY AS PDF
    # --------------------------------------------------------

    if st.session_state.messages:
        st.divider()
        st.subheader("📄 Download Chat History")

        st.caption(
            f"{len(st.session_state.messages)} conversation "
            "exchange(s) are available for export."
        )

        try:
            pdf_data = generate_chat_history_pdf(
                st.session_state.messages
            )

            st.download_button(
                label="Download Chat History as PDF",
                data=pdf_data,
                file_name=(
                    "deep_citation_rag_chat_history_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                ),
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

        except RuntimeError as exc:
            st.warning(str(exc))


# ============================================================
# UPLOAD DOCUMENTS PAGE
# ============================================================

def upload_page():

    st.header("📤 Upload Documents")

    st.write(
        "Upload documents to process, chunk, embed, "
        "and store them in the ChromaDB vector database."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        help=(
            "Supported formats: PDF, HTML, DOCX, Markdown, TXT."
        ),
    )

    if uploaded_files:

        st.markdown("#### Selected Documents")

        for uploaded_file in uploaded_files:

            st.write(
                f"📄 {uploaded_file.name} "
                f"({uploaded_file.size:,} bytes)"
            )

        if st.button(
            "Upload Selected Documents",
            type="primary",
        ):

            upload_results = []

            progress = st.progress(0)

            for index, uploaded_file in enumerate(
                uploaded_files
            ):

                try:

                    file_payload = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                            or "application/octet-stream",
                        )
                    }

                    with st.spinner(
                        f"Uploading {uploaded_file.name}..."
                    ):

                        result = api_request(
                            "POST",
                            "/api/v1/documents/upload",
                            files=file_payload,
                            timeout=300,
                        )

                    upload_results.append({
                        "filename": uploaded_file.name,
                        "result": result,
                    })

                except Exception as exc:

                    upload_results.append({
                        "filename": uploaded_file.name,
                        "result": {
                            "success": False,
                            "body": {
                                "detail": str(exc)
                            },
                        },
                    })

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            st.markdown("### Upload Results")

            for item in upload_results:

                st.markdown(
                    f"**{item['filename']}**"
                )

                render_api_result(
                    item["result"]
                )

    st.divider()

    st.subheader("📁 Directory Ingestion")

    st.write(
        "If your API provides a directory-ingestion endpoint, "
        "you can call it from the API Explorer page."
    )


# ============================================================
# KNOWLEDGE BASE PAGE
# ============================================================

def knowledge_base_page():

    st.header("🗂️ Knowledge Base")

    st.write(
        "View statistics about the documents and chunks "
        "stored in your vector database."
    )

    if st.button(
        "Refresh Knowledge Base Statistics",
        type="primary",
    ):

        with st.spinner(
            "Loading document statistics..."
        ):

            result = api_request(
                "GET",
                "/api/v1/documents/stats",
            )

        st.session_state.document_stats = result

    result = st.session_state.document_stats

    if result:

        if result.get("success"):

            stats = result.get("body")

            st.subheader("Document Statistics")

            if isinstance(stats, dict):

                document_count = stats.get(
                    "total_files",
                    0,
                )

                chunk_count = stats.get(
                    "total_chunks",
                    0,
                )

                collection_name = (
                    stats.get("collection_name")
                    or stats.get("collection")
                    or "N/A"
                )

                documents_directory = stats.get(
                    "documents_directory",
                    "N/A",
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Documents",
                        document_count,
                    )

                with col2:
                    st.metric(
                        "Chunks",
                        chunk_count,
                    )

                with col3:
                    st.metric(
                        "Collection",
                        collection_name,
                    )

                st.caption(
                    f"Documents Directory: {documents_directory}"
                )

                with st.expander(
                    "Complete Knowledge Base Statistics",
                    expanded=False,
                ):
                    st.json(stats)

            else:
                st.warning(
                    "The statistics API returned an unexpected response format."
                )
                st.write(stats)

        else:

            st.error(
                "Could not retrieve knowledge base statistics."
            )

            st.write(
                "The API returned the following response:"
            )

            render_api_result(result)

            st.info(
                "The statistics endpoint may be returning "
                "an internal server error. The API Explorer "
                "can help inspect the complete error response."
            )

    else:

        st.info(
            "Click 'Refresh Knowledge Base Statistics' "
            "to load the latest statistics from the API."
        )


# ============================================================
# OPENAPI HELPERS
# ============================================================

def get_openapi_spec(api_root: str):

    try:

        response = requests.get(
            f"{normalize_base_url(api_root)}/openapi.json",
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as exc:

        st.error(
            f"Could not load OpenAPI specification: {exc}"
        )

        return None


def get_openapi_operations(spec: dict):

    operations = []

    paths = spec.get("paths", {})

    supported_methods = [
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "options",
        "head",
    ]

    for path, path_item in paths.items():

        for method in supported_methods:

            operation = path_item.get(method)

            if not operation:
                continue

            operations.append({
                "path": path,
                "method": method.upper(),
                "operation": operation,
                "path_parameters": path_item.get(
                    "parameters",
                    [],
                ) + operation.get("parameters", []),
            })

    return operations


def resolve_schema_reference(
    schema: dict,
    spec: dict,
) -> dict:

    reference = schema.get("$ref")

    if not reference:
        return schema

    reference_parts = reference.split("/")

    if len(reference_parts) >= 4:

        component_name = reference_parts[-1]

        return (
            spec.get("components", {})
            .get("schemas", {})
            .get(component_name, schema)
        )

    return schema


def get_schema_template(
    schema: dict,
    spec: dict,
):

    schema = resolve_schema_reference(
        schema,
        spec,
    )

    schema_type = schema.get("type")

    if "default" in schema:
        return schema["default"]

    if schema_type == "object":

        result = {}

        for name, property_schema in schema.get(
            "properties",
            {},
        ).items():

            result[name] = get_schema_template(
                property_schema,
                spec,
            )

        return result

    if schema_type == "array":
        return []

    if schema_type == "integer":
        return 0

    if schema_type == "number":
        return 0.0

    if schema_type == "boolean":
        return False

    if schema_type == "string":

        enum_values = schema.get("enum")

        if enum_values:
            return enum_values[0]

        return ""

    return None


def get_request_body_schema(
    operation: dict,
    spec: dict,
):

    request_body = operation.get("requestBody", {})

    request_body = resolve_schema_reference(
        request_body,
        spec,
    )

    content = request_body.get("content", {})

    for content_type in [
        "application/json",
        "multipart/form-data",
        "application/x-www-form-urlencoded",
    ]:

        if content_type in content:

            return (
                content_type,
                content[content_type].get(
                    "schema",
                    {},
                ),
            )

    if content:

        content_type = next(iter(content))

        return (
            content_type,
            content[content_type].get(
                "schema",
                {},
            ),
        )

    return None, {}


# ============================================================
# API EXPLORER
# ============================================================

def api_explorer_page():

    st.header("🧪 API Explorer")

    st.write(
        "Explore and execute the available FastAPI endpoints. "
        "The endpoint list is discovered from your backend's "
        "OpenAPI specification."
    )

    api_root = get_api_root(
        st.session_state.api_base_url
    )

    spec = get_openapi_spec(api_root)

    if not spec:
        return

    operations = get_openapi_operations(spec)

    if not operations:
        st.warning(
            "No API operations were found in the OpenAPI specification."
        )
        return

    st.caption(
        f"{len(operations)} API operation(s) discovered."
    )

    operation_labels = [
        f"{item['method']} {item['path']}"
        for item in operations
    ]

    selected_label = st.selectbox(
        "Select API Endpoint",
        operation_labels,
    )

    selected_index = operation_labels.index(
        selected_label
    )

    selected_operation = operations[selected_index]

    method = selected_operation["method"]
    path = selected_operation["path"]
    operation = selected_operation["operation"]

    st.markdown(
        f"**Description:** "
        f"{operation.get('summary') or operation.get('description') or 'No description available.'}"
    )

    path_parameters = [
        parameter
        for parameter in selected_operation[
            "path_parameters"
        ]
        if parameter.get("in") == "path"
    ]

    path_values = {}

    if path_parameters:

        st.subheader("Path Parameters")

        for parameter in path_parameters:

            name = parameter["name"]

            path_values[name] = st.text_input(
                name,
                key=f"api_path_{path}_{name}",
            )

    request_path = path

    for name, value in path_values.items():

        request_path = request_path.replace(
            f"{{{name}}}",
            str(value),
        )

    query_parameters = [
        parameter
        for parameter in selected_operation[
            "path_parameters"
        ]
        if parameter.get("in") == "query"
    ]

    query_values = {}

    if query_parameters:

        st.subheader("Query Parameters")

        for parameter in query_parameters:

            name = parameter["name"]

            parameter_schema = resolve_schema_reference(
                parameter.get("schema", {}),
                spec,
            )

            parameter_type = parameter_schema.get(
                "type",
                "string",
            )

            default_value = parameter_schema.get(
                "default",
                "",
            )

            required = parameter.get(
                "required",
                False,
            )

            if parameter_type == "boolean":

                query_values[name] = st.checkbox(
                    name,
                    value=bool(default_value),
                    key=f"api_query_{path}_{name}",
                )

            else:

                query_values[name] = st.text_input(
                    name,
                    value=str(default_value),
                    help=(
                        "Required"
                        if required
                        else "Optional"
                    ),
                    key=f"api_query_{path}_{name}",
                )

    content_type, body_schema = get_request_body_schema(
        operation,
        spec,
    )

    json_body = None
    form_data = None
    uploaded_api_file = None

    if content_type:

        st.subheader("Request Body")

        resolved_body_schema = resolve_schema_reference(
            body_schema,
            spec,
        )

        if content_type == "application/json":

            template = get_schema_template(
                resolved_body_schema,
                spec,
            )

            json_text = st.text_area(
                "JSON Request Body",
                value=json.dumps(
                    template,
                    indent=4,
                ),
                height=250,
                key=f"api_json_{path}_{method}",
            )

            try:
                json_body = json.loads(json_text)

            except json.JSONDecodeError as exc:

                st.error(
                    f"Invalid JSON: {exc}"
                )

        elif content_type in [
            "multipart/form-data",
            "application/x-www-form-urlencoded",
        ]:

            properties = resolved_body_schema.get(
                "properties",
                {},
            )

            required_fields = resolved_body_schema.get(
                "required",
                [],
            )

            form_data = {}

            for field_name, field_schema in properties.items():

                field_schema = resolve_schema_reference(
                    field_schema,
                    spec,
                )

                field_type = field_schema.get(
                    "type",
                    "string",
                )

                if (
                    field_schema.get("format") == "binary"
                    or field_name.lower() in [
                        "file",
                        "files",
                    ]
                ):

                    uploaded_api_file = st.file_uploader(
                        f"Upload {field_name}",
                        key=f"api_file_{path}_{field_name}",
                    )

                    continue

                if field_type == "boolean":

                    form_data[field_name] = st.checkbox(
                        field_name,
                        key=f"api_form_{path}_{field_name}",
                    )

                elif field_type in [
                    "integer",
                    "number",
                ]:

                    form_data[field_name] = st.text_input(
                        field_name,
                        key=f"api_form_{path}_{field_name}",
                    )

                elif field_type == "array":

                    form_data[field_name] = st.text_input(
                        f"{field_name} (comma-separated)",
                        key=f"api_form_{path}_{field_name}",
                    )

                else:

                    form_data[field_name] = st.text_input(
                        field_name,
                        key=f"api_form_{path}_{field_name}",
                    )

                if field_name in required_fields:
                    st.caption(
                        f"{field_name} is required."
                    )

        else:

            st.info(
                f"Request body content type: {content_type}. "
                "This content type is not supported by the "
                "generic request editor."
            )

    with st.expander("Custom Request Headers"):

        headers_text = st.text_area(
            "Headers (JSON)",
            value="{}",
            height=100,
            key=f"api_headers_{path}_{method}",
        )

    try:

        custom_headers = json.loads(
            headers_text or "{}"
        )

        if not isinstance(custom_headers, dict):
            custom_headers = {}

    except json.JSONDecodeError:

        st.error("Headers must be valid JSON.")
        custom_headers = {}

    if st.button(
        "Send API Request",
        type="primary",
    ):

        missing_path_parameters = [
            name
            for name, value in path_values.items()
            if not str(value).strip()
        ]

        if missing_path_parameters:

            st.error(
                "Please provide all required path parameters."
            )

        else:

            cleaned_params = {}

            for name, value in query_values.items():

                if value == "":
                    continue

                cleaned_params[name] = value

            request_files = None
            request_data = None

            if content_type == "multipart/form-data":

                request_files = {}

                if uploaded_api_file:

                    request_files["file"] = (
                        uploaded_api_file.name,
                        uploaded_api_file.getvalue(),
                        uploaded_api_file.type
                        or "application/octet-stream",
                    )

                request_data = {
                    key: value
                    for key, value in (form_data or {}).items()
                    if value != ""
                }

            elif content_type == "application/x-www-form-urlencoded":

                request_data = {
                    key: value
                    for key, value in (form_data or {}).items()
                    if value != ""
                }

            with st.spinner("Sending API request..."):

                result = api_request(
                    method,
                    request_path,
                    base_url=st.session_state.api_base_url,
                    params=cleaned_params or None,
                    json_body=(
                        json_body
                        if content_type == "application/json"
                        else None
                    ),
                    files=request_files,
                    data=request_data,
                    headers=custom_headers,
                    timeout=300,
                )

            st.session_state.api_response = result

    if st.session_state.api_response:

        render_api_result(
            st.session_state.api_response,
            show_headers=True,
        )


# ============================================================
# REQUEST HISTORY PAGE
# ============================================================

def request_history_page():

    st.header("📜 API Request History")

    history = st.session_state.request_history

    if not history:

        st.info(
            "No API requests have been made during this session."
        )
        return

    if st.button("Clear Request History"):

        st.session_state.request_history = []
        st.rerun()

    for index, item in enumerate(history):

        status = item.get("status_code")

        title = (
            f"{item.get('method')} "
            f"{item.get('url')} "
            f"| HTTP {status or 'Error'}"
        )

        with st.expander(title):

            st.caption(
                f"Timestamp: {item.get('timestamp')}"
            )

            st.caption(
                f"Response time: "
                f"{item.get('elapsed_time')} seconds"
            )

            body = item.get("body")

            if isinstance(body, (dict, list)):
                st.json(body)
            else:
                st.text(body)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("⚙️ Configuration")

    st.text_input(
        "FastAPI Base URL",
        value=st.session_state.api_base_url,
        key="api_base_url_input",
    )

    st.session_state.api_base_url = normalize_base_url(
        st.session_state.api_base_url_input
    )

    st.divider()

    st.subheader("API Connection")

    if st.button(
        "Check API Connection",
        use_container_width=True,
    ):

        api_root = get_api_root(
            st.session_state.api_base_url
        )

        health_result = api_request(
            "GET",
            "/health",
            base_url=api_root,
        )

        st.session_state.health_result = health_result

    health_result = st.session_state.get(
        "health_result"
    )

    if health_result:

        if health_result.get("success"):
            st.success("API is connected.")
        else:
            st.error("API connection failed.")

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Select Page",
        [
            "Chat",
            "Upload Documents",
            "Knowledge Base",
            "API Explorer",
            "Request History",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption(
        "Deep Citation RAG"
    )


# ============================================================
# PAGE ROUTING
# ============================================================

if selected_page == "Chat":

    chat_page()

elif selected_page == "Upload Documents":

    upload_page()

elif selected_page == "Knowledge Base":

    knowledge_base_page()

elif selected_page == "API Explorer":

    api_explorer_page()

elif selected_page == "Request History":

    request_history_page()
