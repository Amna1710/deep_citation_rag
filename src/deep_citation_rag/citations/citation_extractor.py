
import unicodedata

from langchain_core.documents import Document

from deep_citation_rag.citations.citation_models import CitationRecord


class CitationExtractor:
    """
    Extract exact supporting passages from retrieved documents.

    Matching tolerates common formatting differences while preserving
    the original source text and its character offsets.

    Important:
    - Does not accept paraphrased quotations.
    - Does not combine separate passages.
    - Returns the original source quotation.
    - Preserves character offsets in the original document chunk.
    """

    # --------------------------------------------------
    # CHARACTER NORMALIZATION
    # --------------------------------------------------

    @staticmethod
    def _normalize_character(character: str) -> str:
        """
        Normalize an individual character.

        Handles:
        - Unicode compatibility characters.
        - Curly quotation marks.
        - Different dash characters.
        - Non-breaking spaces.
        """

        character = unicodedata.normalize(
            "NFKC",
            character,
        )

        replacements = {
            "\u2018": "'",
            "\u2019": "'",
            "\u201a": "'",
            "\u201b": "'",

            "\u201c": '"',
            "\u201d": '"',
            "\u201e": '"',
            "\u201f": '"',

            "\u2010": "-",
            "\u2011": "-",
            "\u2012": "-",
            "\u2013": "-",
            "\u2014": "-",
            "\u2015": "-",
            "\u2212": "-",

            "\u00a0": " ",
            "\u2007": " ",
            "\u202f": " ",
        }

        return "".join(
            replacements.get(char, char)
            for char in character
        )

    # --------------------------------------------------
    # NORMALIZATION WITH POSITION MAPPING
    # --------------------------------------------------

    @staticmethod
    def _normalize_with_positions(
        text: str,
    ) -> tuple[str, list[int]]:
        """
        Normalize text while retaining original character positions.

        Every normalized character maps to its original character
        position.

        Multiple normalized characters produced from one original
        Unicode character share the same original position.

        Leading and trailing whitespace is removed together with
        its corresponding position entries.
        """

        normalized = []
        positions = []

        previous_was_space = False

        for index, original_character in enumerate(text):

            character = CitationExtractor._normalize_character(
                original_character
            )

            for normalized_character in character:

                if normalized_character.isspace():

                    if not previous_was_space:
                        normalized.append(" ")
                        positions.append(index)

                    previous_was_space = True

                else:
                    normalized.append(normalized_character)
                    positions.append(index)

                    previous_was_space = False

        # Remove leading and trailing normalized whitespace
        # while keeping the position mapping synchronized.
        start = 0
        end = len(normalized)

        while (
            start < end
            and normalized[start].isspace()
        ):
            start += 1

        while (
            end > start
            and normalized[end - 1].isspace()
        ):
            end -= 1

        normalized_text = "".join(
            normalized[start:end]
        )

        normalized_positions = positions[start:end]

        return normalized_text, normalized_positions

    # --------------------------------------------------
    # EXACT SNIPPET EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def extract_exact_snippet(
        document: Document,
        quote: str,
    ) -> dict:
        """
        Find a continuous supporting passage in the original source.

        Formatting differences are normalized for matching.

        The returned snippet always comes from the original document,
        not from the LLM-generated quotation.
        """

        if not quote or not quote.strip():
            raise ValueError(
                "Quote cannot be empty."
            )

        source_text = document.page_content

        if not source_text:
            raise ValueError(
                "The source document contains no text."
            )

        # Normalize original source while preserving positions.
        normalized_source, source_positions = (
            CitationExtractor._normalize_with_positions(
                source_text
            )
        )

        # Normalize the LLM-provided quotation.
        normalized_quote, _ = (
            CitationExtractor._normalize_with_positions(
                quote
            )
        )

        if not normalized_quote:
            raise ValueError(
                "Quote cannot be empty."
            )

        # Find the exact continuous normalized passage.
        position = normalized_source.find(
            normalized_quote
        )

        if position == -1:
            raise ValueError(
                "The supplied quote could not be matched "
                "against the retrieved document chunk."
            )

        # Convert normalized positions back to original positions.
        original_start = source_positions[position]

        last_position = (
            position + len(normalized_quote) - 1
        )

        original_end = (
            source_positions[last_position] + 1
        )

        # Extract the original source text.
        actual_quote = source_text[
            original_start:original_end
        ]

        # Calculate document-level character offsets.
        chunk_start = document.metadata.get(
            "start_offset"
        )

        if chunk_start is None or chunk_start < 0:

            start_offset = None
            end_offset = None

        else:

            start_offset = (
                chunk_start + original_start
            )

            end_offset = (
                chunk_start + original_end
            )

        return {
            "snippet": actual_quote,
            "chunk_start": original_start,
            "chunk_end": original_end,
            "start_offset": start_offset,
            "end_offset": end_offset,
        }

    # --------------------------------------------------
    # PRECISE CITATION CREATION
    # --------------------------------------------------

    @staticmethod
    def create_precise_citation(
        citation: CitationRecord,
        document: Document,
        quote: str,
    ) -> CitationRecord:
        """
        Create a citation containing verified original source text
        and precise character offsets.
        """

        extracted = CitationExtractor.extract_exact_snippet(
            document=document,
            quote=quote,
        )

        return citation.model_copy(
            update={
                "snippet": extracted["snippet"],
                "start_offset": extracted["start_offset"],
                "end_offset": extracted["end_offset"],
            }
        )
