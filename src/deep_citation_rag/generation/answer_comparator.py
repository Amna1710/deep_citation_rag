
import json
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel


class AnswerSourceComparator:
    """
    Evaluates an answer against the original question
    and its highest-ranked supporting source.

    Returns a score from 0 to 10.
    """

    SYSTEM_PROMPT = """
You are an answer quality evaluator for a Retrieval-Augmented
Generation (RAG) system.

Evaluate the generated answer using ONLY the supplied information.

Consider these four criteria:

1. Question relevance:
   Does the answer directly address the user's question?

2. Source accuracy:
   Are the answer's claims consistent with the provided source?

3. Information coverage:
   Does the answer cover the important information needed
   to answer the question?

4. Unsupported claims:
   Does the answer introduce information that is not supported
   by the provided source?

Scoring guide:

0-2: Completely irrelevant or largely unsupported.
3-4: Poor answer with major inaccuracies or missing information.
5-6: Partially correct, but with notable omissions or weaknesses.
7-8: Good answer, mostly accurate and relevant.
9: Excellent answer with very strong source alignment.
10: Fully relevant, accurate, comprehensive, and source-supported.

Important:
- Evaluate the answer against BOTH the question and source.
- Do not reward an answer simply because it repeats the source.
- Do not penalize reasonable concise answers.
- Do not invent facts.
- Return one integer score from 0 to 10.
- Return JSON only, using this format:

{"score": 8}
"""

    def __init__(self, model: BaseChatModel):
        self.model = model

    @staticmethod
    def _extract_text(response: Any) -> str:

        content = getattr(response, "content", response)

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):

            parts = []

            for item in content:

                if isinstance(item, dict):
                    text = item.get("text", "")

                    if text:
                        parts.append(str(text))

                else:
                    text = getattr(item, "text", "")

                    if text:
                        parts.append(str(text))

            return "\n".join(parts).strip()

        return str(content).strip()

    @staticmethod
    def _parse_score(response_text: str) -> Optional[int]:
        """Extract and validate the comparison score."""

        if not response_text:
            return None

        cleaned = response_text.strip()

        # Handle optional Markdown JSON fences.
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

        try:
            result = json.loads(cleaned)

            score = result.get("score")

            if isinstance(score, bool):
                return None

            score = int(score)

            if 0 <= score <= 10:
                return score

        except (json.JSONDecodeError, TypeError, ValueError):
            pass

        # Fallback: accept a simple JSON-like score response.
        match = re.search(
            r'"score"\s*:\s*(10|[0-9])',
            cleaned,
        )

        if match:
            return int(match.group(1))

        return None

    def compare(
        self,
        question: str,
        answer: str,
        source: str,
    ) -> Optional[int]:
        """
        Compare the generated answer with the question
        and its highest-ranked source passage.
        """

        if not question or not answer or not source:
            return None

        user_prompt = f"""
ORIGINAL USER QUESTION:

{question}


GENERATED ANSWER:

{answer}


HIGHEST-RANKED SOURCE PASSAGE:

{source}


Evaluate the answer using the original question and source.

Return JSON only:

{{"score": 8}}
"""

        try:

            response = self.model.invoke(
                [
                    SystemMessage(
                        content=self.SYSTEM_PROMPT
                    ),
                    HumanMessage(
                        content=user_prompt
                    ),
                ]
            )

            response_text = self._extract_text(
                response
            )

            return self._parse_score(
                response_text
            )

        except Exception:
            # Comparison must never interrupt answer generation.
            return None
