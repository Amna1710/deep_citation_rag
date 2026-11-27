
import json
import re
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from deep_citation_rag.citations.citation_engine import DeepCitationEngine
from deep_citation_rag.citations.citation_extractor import CitationExtractor
from deep_citation_rag.generation.answer_models import (
    AnswerCitation,
    AnswerGenerationResult,
    GeneratedAnswer,
)
from deep_citation_rag.generation.model_factory import ModelFactory
from deep_citation_rag.generation.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)


class GroundedAnswerGenerator:
    """
    Generate answers grounded in retrieved documents.

    Responsibilities:
    - Generate answers using retrieved document context.
    - Parse structured JSON responses from the LLM.
    - Validate inline citation references.
    - Verify supporting quotes against original source documents.
    - Create precise citations with original source offsets.
    - Return a citation panel containing verified citations.
    """

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def __init__(
        self,
        model: Optional[BaseChatModel] = None,
        citation_engine: Optional[DeepCitationEngine] = None,
    ):
        self.model = model or ModelFactory.get_chat_model()
        self.citation_engine = citation_engine or DeepCitationEngine()

    # --------------------------------------------------
    # RESPONSE EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def _extract_response_text(response) -> str:
        """Normalize different LangChain model response formats."""

        content = (
            response.content
            if hasattr(response, "content")
            else response
        )

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)

                elif isinstance(item, dict) and item.get("text"):
                    text_parts.append(item["text"])

            return "\n".join(text_parts).strip()

        raise ValueError(
            "The language model returned an unsupported response format."
        )

    # --------------------------------------------------
    # JSON RESPONSE PARSING
    # --------------------------------------------------

    @staticmethod
    def _parse_json_response(response_text: str) -> GeneratedAnswer:
        """Parse and validate the JSON returned by the model."""

        cleaned = response_text.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned,
        )

        decoder = json.JSONDecoder()

        start = cleaned.find("{")

        if start == -1:
            raise ValueError(
                "The language model did not return a JSON object."
            )

        try:
            parsed_data, _ = decoder.raw_decode(
                cleaned[start:]
            )

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Could not parse the model's JSON response: {exc}"
            ) from exc

        return GeneratedAnswer.model_validate(parsed_data)

    # --------------------------------------------------
    # CITATION VALIDATION
    # --------------------------------------------------

    def _validate_citations(
        self,
        generated: GeneratedAnswer,
    ) -> list[AnswerCitation]:
        """
        Validate citation references and supporting quotations.

        Each citation must:
        1. Refer to a registered citation ID.
        2. Contain a non-empty supporting quote.
        3. Match a continuous passage in the original document.
        4. Have a corresponding inline reference in the answer.

        Duplicate citation IDs are deduplicated.
        """

        # ----------------------------------------------
        # INSUFFICIENT EVIDENCE
        # ----------------------------------------------

        if generated.insufficient_evidence:

            if generated.citations:
                raise ValueError(
                    "An insufficient-evidence response must not "
                    "contain citations."
                )

            if self.CITATION_PATTERN.search(generated.answer):
                raise ValueError(
                    "An insufficient-evidence response must not "
                    "contain inline citations."
                )

            return []

        # ----------------------------------------------
        # ANSWER VALIDATION
        # ----------------------------------------------

        if not generated.answer or not generated.answer.strip():
            raise ValueError(
                "The generated answer is empty."
            )

        inline_ids = set(
            self.CITATION_PATTERN.findall(generated.answer)
        )

        if not inline_ids:
            raise ValueError(
                "The generated answer contains no inline citations."
            )

        # ----------------------------------------------
        # VERIFY CITATION DETAILS
        # ----------------------------------------------

        unique_citations = {}

        for citation in generated.citations:

            citation_id = citation.citation_id

            # Check whether citation ID exists.
            source_record = self.citation_engine.get_citation(
                citation_id
            )

            if source_record is None:
                raise ValueError(
                    f"Unknown citation reference: [{citation_id}]"
                )

            # Check whether supporting quote is provided.
            if not citation.quote or not citation.quote.strip():
                raise ValueError(
                    f"Citation [{citation_id}] contains an empty quote."
                )

            # Check whether original document exists.
            source_document = self.citation_engine._documents.get(
                citation_id
            )

            if source_document is None:
                raise ValueError(
                    f"Original source document for citation "
                    f"[{citation_id}] was not found."
                )

            # Verify the quote against the original document.
            try:
                extracted = CitationExtractor.extract_exact_snippet(
                    document=source_document,
                    quote=citation.quote,
                )

            except ValueError as exc:
                raise ValueError(
                    f"Citation [{citation_id}] contains a quote "
                    f"that could not be matched to its source. "
                    f"Details: {exc}"
                ) from exc

            # ------------------------------------------
            # DEDUPLICATE CITATION REFERENCES
            # ------------------------------------------

            if citation_id not in unique_citations:

                unique_citations[citation_id] = (
                    citation,
                    len(extracted["snippet"]),
                )

                continue

            existing_length = unique_citations[citation_id][1]

            new_length = len(extracted["snippet"])

            # Keep the longest verified supporting quotation.
            if new_length > existing_length:

                unique_citations[citation_id] = (
                    citation,
                    new_length,
                )

        # ----------------------------------------------
        # MATCH INLINE IDS WITH CITATION DETAILS
        # ----------------------------------------------

        citation_ids = set(unique_citations.keys())

        if inline_ids != citation_ids:

            missing = inline_ids - citation_ids
            unused = citation_ids - inline_ids

            raise ValueError(
                "Citation references do not match the citation details. "
                f"Missing citation details: {sorted(missing)}. "
                f"Unused citation details: {sorted(unused)}."
            )

        # ----------------------------------------------
        # CREATE PRECISE CITATIONS THROUGH THE ENGINE
        # ----------------------------------------------

        validated_citations = []

        for citation_id, (citation, _) in unique_citations.items():

            try:
                precise_citation = (
                    self.citation_engine.create_precise_citation(
                        citation_id=citation_id,
                        quote=citation.quote,
                    )
                )

            except ValueError as exc:
                raise ValueError(
                    f"Could not create precise citation "
                    f"for [{citation_id}]: {exc}"
                ) from exc

            # Convert CitationRecord into AnswerCitation.
            validated_citations.append(
                AnswerCitation(
                    citation_id=precise_citation.citation_id,
                    quote=precise_citation.snippet,
                )
            )

        return validated_citations

    # --------------------------------------------------
    # ANSWER GENERATION
    # --------------------------------------------------

    def generate(
        self,
        question: str,
        documents: list,
    ) -> AnswerGenerationResult:
        """
        Generate a grounded answer with validated deep citations.
        """

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        # ----------------------------------------------
        # NO RETRIEVED DOCUMENTS
        # ----------------------------------------------

        if not documents:

            self.citation_engine.reset()

            return AnswerGenerationResult(
                answer=(
                    "The available documents do not contain enough "
                    "information to answer this question."
                ),
                insufficient_evidence=True,
                citations=[],
                citation_panel=[],
            )

        # ----------------------------------------------
        # PREPARE CITATION-AWARE CONTEXT
        # ----------------------------------------------

        context = self.citation_engine.prepare_sources(
            documents
        )

        # ----------------------------------------------
        # BUILD LLM PROMPT
        # ----------------------------------------------

        user_prompt = build_user_prompt(
            question=question,
            context=context,
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        # ----------------------------------------------
        # INVOKE LANGUAGE MODEL
        # ----------------------------------------------

        response = self.model.invoke(messages)

        response_text = self._extract_response_text(
            response
        )

        # ----------------------------------------------
        # PARSE GENERATED ANSWER
        # ----------------------------------------------

        generated = self._parse_json_response(
            response_text
        )

        # ----------------------------------------------
        # VALIDATE CITATIONS
        # ----------------------------------------------

        validated_citations = self._validate_citations(
            generated
        )

        # ----------------------------------------------
        # BUILD CITATION PANEL
        # ----------------------------------------------

        citation_panel = self.citation_engine.get_citation_panel()

        # ----------------------------------------------
        # RETURN FINAL RESULT
        # ----------------------------------------------

        return AnswerGenerationResult(
            answer=generated.answer,
            insufficient_evidence=generated.insufficient_evidence,
            citations=validated_citations,
            citation_panel=[
                citation.model_dump()
                for citation in citation_panel.citations
            ],
        )
