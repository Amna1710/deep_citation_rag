
from pydantic import BaseModel, Field


class AnswerCitation(BaseModel):
    """A citation returned by the language model."""

    citation_id: str = Field(
        description="The source reference ID, without square brackets."
    )

    quote: str = Field(
        description="An exact, verbatim supporting quote from that source."
    )


class GeneratedAnswer(BaseModel):
    """Structured response returned by the language model."""

    answer: str = Field(
        description="The answer with inline citations such as [1] and [2]."
    )

    citations: list[AnswerCitation] = Field(
        default_factory=list,
        description="Sources and exact quotes supporting the answer."
    )

    insufficient_evidence: bool = Field(
        default=False,
        description=(
            "True when the retrieved documents do not contain enough evidence."
        )
    )


class AnswerGenerationResult(BaseModel):
    """Validated result returned by the answer generation service."""

    answer: str
    insufficient_evidence: bool = False
    citations: list[AnswerCitation] = Field(default_factory=list)
    citation_panel: list[dict] = Field(default_factory=list)
