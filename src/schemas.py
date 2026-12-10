from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Sentiment = Literal["positive", "negative", "neutral", "mixed"]


def _validate_non_empty_text(value: str) -> str:
    """Strip surrounding whitespace and reject empty strings."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must not be empty or whitespace-only.")
    return stripped


class EconomicIndicator(BaseModel):
    """Structured representation of an economic metric mentioned in an article."""

    name: str = Field(
        ...,
        description="Name of the economic indicator (e.g., 'CPI', 'Interest Rate', 'GDP').",
    )
    value: str = Field(
        ...,
        description="Reported value of the indicator as stated in the text (e.g., '3.2%', '5.25%').",
    )
    unit: str | None = Field(
        default=None,
        description="Unit of measurement if applicable (e.g., '%', 'USD billions', 'basis points').",
    )
    period: str | None = Field(
        default=None,
        description="Reference period for the indicator (e.g., 'May 2025', 'Q1 2025', 'YoY').",
    )

    @field_validator("name", "value")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class EconomicNewsExtraction(BaseModel):
    """Strict output contract for structured economic news extraction."""

    headline: str = Field(
        ...,
        description="Main headline or title of the economic news article.",
    )
    publication_date: str | None = Field(
        default=None,
        description="Publication date in ISO YYYY-MM-DD format, or null if absent in the source text.",
    )
    entities: list[str] = Field(
        default_factory=list,
        description="Key organizations, central banks, countries, companies, or people mentioned.",
    )
    indicators: list[EconomicIndicator] = Field(
        default_factory=list,
        description="Structured economic indicators and metrics reported in the article.",
    )
    sentiment: Sentiment = Field(
        ...,
        description="Overall economic sentiment conveyed by the article.",
    )
    summary: str = Field(
        ...,
        description="Concise factual summary grounded strictly in the source article.",
    )

    @field_validator("headline", "summary")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("publication_date")
    @classmethod
    def validate_publication_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if len(stripped) != 10:
            raise ValueError("publication_date must be in ISO YYYY-MM-DD format.")
        try:
            date.fromisoformat(stripped)
        except ValueError as exc:
            raise ValueError(
                "publication_date must be a valid calendar date in ISO YYYY-MM-DD format."
            ) from exc
        return stripped


class UsageMetrics(BaseModel):
    """Token consumption and estimated cost metrics for an LLM extraction call."""

    input_tokens: int = Field(
        default=0,
        ge=0,
        description="Number of input (prompt) tokens consumed.",
    )
    output_tokens: int = Field(
        default=0,
        ge=0,
        description="Number of output (completion) tokens generated.",
    )
    total_tokens: int = Field(
        default=0,
        ge=0,
        description="Total tokens consumed for the request.",
    )
    estimated_cost_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Estimated cost of the request in USD.",
    )


class ExtractionResult(BaseModel):
    """Combined record linking source metadata, extracted news, and usage metrics for JSONL output."""

    source_file: str = Field(
        ...,
        description="Filename or path of the source .txt economic news article.",
    )
    extraction: EconomicNewsExtraction = Field(
        ...,
        description="Validated structured economic news extraction.",
    )
    usage: UsageMetrics = Field(
        default_factory=UsageMetrics,
        description="Token usage and estimated cost metrics for this extraction.",
    )
    source_url: str | None = Field(
        default=None,
        description="Original article URL when ingested from an RSS feed, or null.",
    )
    is_partial: bool = Field(
        default=False,
        description="True when only a public RSS summary was available (e.g., paywalled article).",
    )

    @field_validator("source_file")
    @classmethod
    def validate_source_file(cls, value: str) -> str:
        return _validate_non_empty_text(value)
