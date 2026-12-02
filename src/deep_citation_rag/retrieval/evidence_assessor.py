
import json
import re
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from deep_citation_rag.generation.model_factory import ModelFactory


class EvidenceAssessor:
    """
    Evaluates whether retrieved documents support each
    decomposed question.

    This component assesses evidence coverage only.
    It does not generate answers or citations.
    """

    VALID_STATUSES = {
        "supported",
        "partially_supported",
        "unsupported",
        "uncertain",
    }

    SYSTEM_PROMPT = """
You are an evidence assessment assistant for a
document-grounded Retrieval-Augmented Generation system.

Your task is to evaluate whether the supplied document
passages contain sufficient evidence for each sub-question.

Rules:

1. Assess every supplied sub-question independently.
2. Use only the supplied document passages.
3. Do not use outside knowledge.
4. Do not assume that missing information exists.
5. Mark supported only when the passages contain relevant
   evidence that adequately addresses the question.
6. Mark partially_supported when some relevant information
   exists but important details are missing.
7. Mark unsupported when the passages do not contain
   sufficient relevant evidence.
8. Mark uncertain when the available passages are ambiguous
   or cannot be assessed reliably.
9. Do not generate answers to the questions.
10. Do not invent supporting passages or document references.

Return valid JSON only in this structure:

{
    "assessments": [
        {
            "question": "Exact supplied sub-question",
            "status": "supported",
            "explanation": "Brief explanation based on the passages"
        }
    ]
}

Allowed status values:
- supported
- partially_supported
- unsupported
- uncertain
"""

    def __init__(
        self,
        model: Optional[BaseChatModel] = None,
        max_document_chars: int = 5000,
    ):
        if max_document_chars <= 0:
            raise ValueError(
                "max_document_chars must be greater than zero."
            )

        self.model = model or ModelFactory.get_chat_model()
        self.max_document_chars = max_document_chars

    @staticmethod
    def _extract_text(response: Any) -> str:

        content = (
            response.content
            if hasattr(response, "content")
            else response
        )

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):

            parts = []

            for item in content:

                if isinstance(item, str):
                    parts.append(item)

                elif isinstance(item, dict) and item.get("text"):
                    parts.append(item["text"])

            return "\n".join(parts).strip()

        raise ValueError(
            "Unsupported evidence assessment response."
        )

    @staticmethod
    def _parse_json(response_text: str) -> dict:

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

        start = cleaned.find("{")

        if start == -1:
            raise ValueError(
                "No JSON object found in assessment response."
            )

        parsed, _ = json.JSONDecoder().raw_decode(
            cleaned[start:]
        )

        if not isinstance(parsed, dict):
            raise ValueError(
                "Invalid evidence assessment response."
            )

        return parsed

    def _prepare_document_context(
        self,
        documents: list[Document],
    ) -> str:

        context_parts = []

        for index, document in enumerate(
            documents,
            start=1,
        ):

            metadata = document.metadata

            source = (
                metadata.get("document_name")
                or metadata.get("source_path")
                or metadata.get("source")
                or f"Document {index}"
            )

            content = document.page_content[
                :self.max_document_chars
            ]

            context_parts.append(
                f"""
DOCUMENT CHUNK {index}
Source: {source}

Passage:
{content}
"""
            )

        return "\n".join(context_parts)

    @staticmethod
    def _normalize(value: str) -> str:

        return re.sub(
            r"\s+",
            " ",
            value.strip(),
        ).casefold()

    @staticmethod
    def _fallback_assessments(
        questions: list[str],
        status: str,
        explanation: str,
    ) -> list[dict]:

        return [
            {
                "question": question,
                "status": status,
                "explanation": explanation,
            }
            for question in questions
        ]

    def assess(
        self,
        questions: list[str],
        documents: list[Document],
    ) -> list[dict]:
        """
        Assess the evidence available for every sub-question.

        If assessment fails, return uncertain rather than
        incorrectly claiming that evidence is absent.
        """

        valid_questions = [
            question.strip()
            for question in questions
            if isinstance(question, str)
            and question.strip()
        ]

        if not valid_questions:
            return []

        if not documents:

            return self._fallback_assessments(
                questions=valid_questions,
                status="unsupported",
                explanation=(
                    "No document passages were retrieved."
                ),
            )

        document_context = self._prepare_document_context(
            documents
        )

        question_list = "\n".join(
            f"{index}. {question}"
            for index, question in enumerate(
                valid_questions,
                start=1,
            )
        )

        messages = [
            SystemMessage(
                content=self.SYSTEM_PROMPT
            ),
            HumanMessage(
                content=f"""
Evaluate the following sub-questions using only
the supplied document passages.

SUB-QUESTIONS:

{question_list}

RETRIEVED DOCUMENT PASSAGES:

{document_context}

Return one assessment for every supplied sub-question.
"""
            ),
        ]

        try:

            response = self.model.invoke(messages)

            response_text = self._extract_text(
                response
            )

            parsed = self._parse_json(
                response_text
            )

            raw_assessments = parsed.get(
                "assessments"
            )

            if not isinstance(raw_assessments, list):
                raise ValueError(
                    "The response does not contain an assessments list."
                )

            expected_questions = {
                self._normalize(question): question
                for question in valid_questions
            }

            normalized_results = {}

            for item in raw_assessments:

                if not isinstance(item, dict):
                    continue

                question = item.get("question")
                status = item.get("status")
                explanation = item.get("explanation", "")

                if not isinstance(question, str):
                    continue

                normalized_question = self._normalize(
                    question
                )

                if normalized_question not in expected_questions:
                    continue

                if status not in self.VALID_STATUSES:
                    status = "uncertain"

                if not isinstance(explanation, str):
                    explanation = ""

                original_question = expected_questions[
                    normalized_question
                ]

                normalized_results[
                    normalized_question
                ] = {
                    "question": original_question,
                    "status": status,
                    "explanation": explanation.strip(),
                }

            results = []

            for question in valid_questions:

                key = self._normalize(question)

                assessment = normalized_results.get(key)

                if assessment is None:

                    assessment = {
                        "question": question,
                        "status": "uncertain",
                        "explanation": (
                            "The model did not return a "
                            "valid assessment for this question."
                        ),
                    }

                results.append(assessment)

            return results

        except Exception:

            return self._fallback_assessments(
                questions=valid_questions,
                status="uncertain",
                explanation=(
                    "Evidence assessment could not be "
                    "completed reliably."
                ),
            )

    @staticmethod
    def build_generation_guidance(
        assessments: list[dict],
    ) -> str:
        """
        Format evidence assessment results as instructions
        for the answer-generation model.
        """

        if not assessments:
            return (
                "No sub-question evidence assessment is available. "
                "Use only the retrieved source passages."
            )

        lines = []

        for item in assessments:

            question = item.get(
                "question",
                "",
            )

            status = item.get(
                "status",
                "uncertain",
            )

            explanation = item.get(
                "explanation",
                "",
            )

            lines.append(
                f"- Sub-question: {question}\n"
                f"  Evidence status: {status}\n"
                f"  Assessment: {explanation}"
            )

        return """
EVIDENCE COVERAGE ASSESSMENT

The following assessment describes the evidence coverage
of the retrieved document passages.

Use these assessments as guidance, but independently
ground every statement in the supplied source passages.

Requirements:
- Address each original sub-question.
- For unsupported parts, explicitly state that the
  retrieved documents do not provide sufficient information.
- For partially supported parts, explain what is supported
  and identify what information is missing.
- Do not invent missing details.
- Do not treat an assessment as a source citation.
- Use the existing citation mechanism for every factual claim.

""" + "\n".join(lines)
