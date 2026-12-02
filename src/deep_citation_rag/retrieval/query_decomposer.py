
import json
import re
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from deep_citation_rag.generation.model_factory import ModelFactory


class QueryDecomposer:
    """
    Decomposes complex user questions into focused retrieval queries.

    Uses the configured LLM provider:
    - Gemini
    - OpenAI
    - Ollama

    Falls back to the original question if decomposition fails.
    """

    MAX_SUB_QUERIES = 5

    SYSTEM_PROMPT = """
You are an expert search-query decomposition assistant.

Your task is to analyze a user's question and identify the
independent information requirements that must be retrieved
from a document collection.

Instructions:

1. Understand the complete original question.
2. Identify independent topics, requirements, or sub-questions.
3. Create focused and self-contained retrieval queries.
4. Preserve important names, terminology, conditions, and context.
5. Do not introduce information that is not present in the question.
6. Do not answer the question.
7. Do not create unnecessary or duplicate queries.
8. For a simple question, return only one query.
9. Return no more than five sub-questions.

Return valid JSON only, using this structure:

{
    "sub_questions": [
        "First focused retrieval question",
        "Second focused retrieval question"
    ]
}
"""

    def __init__(
        self,
        model: Optional[BaseChatModel] = None,
        max_sub_queries: int = MAX_SUB_QUERIES,
    ):
        if max_sub_queries <= 0:
            raise ValueError(
                "max_sub_queries must be greater than zero."
            )

        self.model = model or ModelFactory.get_chat_model()
        self.max_sub_queries = max_sub_queries

    @staticmethod
    def _extract_response_text(response) -> str:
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
            "Unsupported query decomposition response format."
        )

    @staticmethod
    def _parse_response(response_text: str) -> list[str]:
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
                "The model did not return a JSON object."
            )

        parsed, _ = json.JSONDecoder().raw_decode(
            cleaned[start:]
        )

        if not isinstance(parsed, dict):
            raise ValueError(
                "Invalid decomposition response."
            )

        questions = parsed.get("sub_questions")

        if not isinstance(questions, list):
            raise ValueError(
                "The response must contain a sub_questions list."
            )

        return questions

    @staticmethod
    def _normalize_question(question: str) -> str:
        return re.sub(
            r"\s+",
            " ",
            question.strip(),
        )

    def decompose(self, question: str) -> list[str]:
        """
        Return focused sub-questions.

        If the model fails, return the original question.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        original_question = self._normalize_question(question)

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Decompose the following user question "
                    "into focused retrieval questions.\n\n"
                    f"Original question:\n{original_question}"
                )
            ),
        ]

        try:
            response = self.model.invoke(messages)

            response_text = self._extract_response_text(
                response
            )

            generated_questions = self._parse_response(
                response_text
            )

            unique_questions = []
            seen = set()

            for item in generated_questions:

                if not isinstance(item, str):
                    continue

                normalized = self._normalize_question(item)

                if not normalized:
                    continue

                key = normalized.casefold()

                if key in seen:
                    continue

                seen.add(key)
                unique_questions.append(normalized)

                if len(unique_questions) >= self.max_sub_queries:
                    break

            if not unique_questions:
                return [original_question]

            return unique_questions

        except Exception:
            # Retrieval should continue even if decomposition fails.
            return [original_question]
