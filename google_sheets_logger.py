
from typing import Any, Optional

import gspread
import streamlit as st
from google.oauth2.service_account import Credentials


HEADERS = [
    "Timestamp",
    "Query",
    "Answer",
    "Source",
    "Document Name",
    "Page Number",
    "Comparison Score (out of 10)",
    "Decomposed Queries",
]

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def _get_worksheet():
    """Connect to Google Sheets and return the configured worksheet."""

    sheet_id = st.secrets.get("GOOGLE_SHEET_ID")
    worksheet_name = st.secrets.get(
        "GOOGLE_WORKSHEET_NAME",
        "Chat History",
    )
    service_account_info = st.secrets.get("gcp_service_account")

    if not sheet_id or not service_account_info:
        raise ValueError(
            "Google Sheets is not configured. "
            "Check GOOGLE_SHEET_ID and gcp_service_account "
            "in Streamlit secrets."
        )

    credentials = Credentials.from_service_account_info(
        dict(service_account_info),
        scopes=SCOPES,
    )

    client = gspread.authorize(credentials)
    spreadsheet = client.open_by_key(sheet_id)

    try:
        worksheet = spreadsheet.worksheet(worksheet_name)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=worksheet_name,
            rows=1000,
            cols=len(HEADERS),
        )

    existing_values = worksheet.get_all_values()

    if not existing_values:
        worksheet.append_row(
            HEADERS,
            value_input_option="USER_ENTERED",
        )
    elif existing_values[0][:len(HEADERS)] != HEADERS:
        raise ValueError(
            "The first row of your Google Sheet does not match "
            "the expected column headers. Please check the sheet."
        )

    return worksheet


def _get_highest_ranked_source(
    citation_panel: list,
) -> dict[str, Any]:
    """
    Return the first citation-panel entry.

    The existing citation panel order is preserved.
    No citations are removed or rearranged.
    """

    if not citation_panel:
        return {}

    first_citation = citation_panel[0]

    if hasattr(first_citation, "model_dump"):
        return first_citation.model_dump()

    if isinstance(first_citation, dict):
        return first_citation

    return {}


def append_chat_history(
    question: str,
    answer: str,
    timestamp: str,
    response_data: dict[str, Any],
) -> tuple[bool, str]:
    """
    Append one successful chat exchange to Google Sheets.

    Only the first citation-panel entry is logged as the source.
    """

    try:
        citation_panel = (
            response_data.get("citation_panel")
            or response_data.get("citations")
            or []
        )

        highest_source = _get_highest_ranked_source(
            citation_panel
        )

        source = highest_source.get("source") or (
            highest_source.get("source_path") or ""
        )

        document_name = (
            highest_source.get("document_title")
            or ""
        )

        page_number = highest_source.get("page_number")
        snippet = highest_source.get("snippet") or ""

        comparison_score: Optional[int] = (
            response_data.get("comparison_score")
        )

        # Do not log a score when there is no source passage
        # against which the answer can be evaluated.
        if not snippet:
            comparison_score = None

        sub_queries = response_data.get("sub_queries") or []

        if isinstance(sub_queries, list):
            decomposed_queries = "\n".join(
                str(query) for query in sub_queries
            )
        else:
            decomposed_queries = str(sub_queries)

        row = [
            timestamp,
            question,
            answer,
            source,
            document_name,
            page_number if page_number is not None else "",
            (
                comparison_score
                if comparison_score is not None
                else ""
            ),
            decomposed_queries,
        ]

        worksheet = _get_worksheet()

        worksheet.append_row(
            row,
            value_input_option="USER_ENTERED",
        )

        return True, "Chat history successfully saved to Google Sheets."

    except Exception as exc:
        return False, f"Google Sheets logging failed: {exc}"
