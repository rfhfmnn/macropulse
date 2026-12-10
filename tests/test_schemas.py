import json

import pytest
from pydantic import ValidationError

from src.schemas import (
    EconomicIndicator,
    EconomicNewsExtraction,
    ExtractionResult,
    UsageMetrics,
)


def test_complete_valid_extraction_and_json_serialization() -> None:
    payload = {
        "headline": "  Central Bank Holds Rates Steady at 5.25%  ",
        "publication_date": "2025-05-14",
        "entities": ["Federal Reserve", "United States"],
        "indicators": [
            {
                "name": "Policy Interest Rate",
                "value": "5.25%",
                "unit": "%",
                "period": "May 2025",
            },
            {
                "name": "Core CPI",
                "value": "2.8%",
                "unit": "%",
                "period": "YoY",
            },
        ],
        "sentiment": "neutral",
        "summary": "  The central bank maintained its benchmark interest rate amid moderating inflation.  ",
    }

    extraction = EconomicNewsExtraction.model_validate(payload)

    assert extraction.headline == "Central Bank Holds Rates Steady at 5.25%"
    assert extraction.publication_date == "2025-05-14"
    assert extraction.entities == ["Federal Reserve", "United States"]
    assert len(extraction.indicators) == 2
    assert extraction.indicators[0].name == "Policy Interest Rate"
    assert extraction.sentiment == "neutral"
    assert (
        extraction.summary
        == "The central bank maintained its benchmark interest rate amid moderating inflation."
    )

    serialized = extraction.model_dump_json()
    parsed = json.loads(serialized)
    assert parsed["headline"] == extraction.headline
    assert parsed["sentiment"] == "neutral"
    assert len(parsed["indicators"]) == 2
    assert EconomicNewsExtraction.model_validate_json(serialized) == extraction


def test_minimal_valid_extraction_with_defaults() -> None:
    extraction = EconomicNewsExtraction(
        headline="Inflation Expectations Stabilize",
        publication_date=None,
        sentiment="positive",
        summary="Survey respondents reported steadier inflation expectations for the coming year.",
    )

    assert extraction.publication_date is None
    assert extraction.entities == []
    assert extraction.indicators == []
    assert extraction.sentiment == "positive"


@pytest.mark.parametrize("missing_field", ["headline", "sentiment", "summary"])
def test_missing_required_fields_raise_validation_error(missing_field: str) -> None:
    payload = {
        "headline": "GDP Expands in Q1",
        "sentiment": "positive",
        "summary": "Gross domestic product grew modestly in the first quarter.",
    }
    del payload[missing_field]

    with pytest.raises(ValidationError):
        EconomicNewsExtraction.model_validate(payload)


@pytest.mark.parametrize("bad_sentiment", ["bullish", "bearish", "POSITIVE", "", None])
def test_invalid_sentiment_raises_validation_error(bad_sentiment: object) -> None:
    with pytest.raises(ValidationError):
        EconomicNewsExtraction.model_validate(
            {
                "headline": "Markets React to Jobs Report",
                "sentiment": bad_sentiment,
                "summary": "Equities fluctuated following the monthly payroll release.",
            }
        )


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t  "])
@pytest.mark.parametrize("field_name", ["headline", "summary"])
def test_empty_or_whitespace_headline_or_summary_raises_validation_error(
    field_name: str, bad_text: str
) -> None:
    payload = {
        "headline": "Valid Headline",
        "sentiment": "mixed",
        "summary": "Valid summary text.",
    }
    payload[field_name] = bad_text

    with pytest.raises(ValidationError):
        EconomicNewsExtraction.model_validate(payload)


@pytest.mark.parametrize("bad_date", ["", "   ", "14-05-2025", "2025/05/14", "2025-13-01", "20250514"])
def test_invalid_publication_date_raises_validation_error(bad_date: str) -> None:
    with pytest.raises(ValidationError):
        EconomicNewsExtraction(
            headline="Trade Balance Narrows",
            publication_date=bad_date,
            sentiment="neutral",
            summary="The monthly trade deficit narrowed slightly.",
        )


def test_usage_metrics_defaults_and_valid_values() -> None:
    default_metrics = UsageMetrics()
    assert default_metrics.input_tokens == 0
    assert default_metrics.output_tokens == 0
    assert default_metrics.total_tokens == 0
    assert default_metrics.estimated_cost_usd == 0.0

    custom_metrics = UsageMetrics(
        input_tokens=450,
        output_tokens=120,
        total_tokens=570,
        estimated_cost_usd=0.00042,
    )
    assert custom_metrics.total_tokens == 570
    assert custom_metrics.estimated_cost_usd == pytest.approx(0.00042)


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("input_tokens", -1),
        ("output_tokens", -10),
        ("total_tokens", -5),
        ("estimated_cost_usd", -0.01),
    ],
)
def test_negative_usage_metrics_raise_validation_error(
    field_name: str, bad_value: int | float
) -> None:
    with pytest.raises(ValidationError):
        UsageMetrics.model_validate({field_name: bad_value})


def test_economic_indicator_validation() -> None:
    indicator = EconomicIndicator(name="  GDP Growth  ", value=" 2.1% ")
    assert indicator.name == "GDP Growth"
    assert indicator.value == "2.1%"
    assert indicator.unit is None
    assert indicator.period is None

    with pytest.raises(ValidationError):
        EconomicIndicator(name="   ", value="2.1%")

    with pytest.raises(ValidationError):
        EconomicIndicator(name="GDP", value="")


def test_extraction_result_combines_metadata_article_and_usage() -> None:
    extraction = EconomicNewsExtraction(
        headline="Inflation Cools to 2.9%",
        publication_date="2025-06-01",
        entities=["Bureau of Labor Statistics"],
        indicators=[EconomicIndicator(name="CPI", value="2.9%", unit="%", period="YoY")],
        sentiment="positive",
        summary="Consumer prices rose 2.9% year-over-year, easing from the prior month.",
    )
    usage = UsageMetrics(
        input_tokens=300,
        output_tokens=95,
        total_tokens=395,
        estimated_cost_usd=0.0003,
    )

    result = ExtractionResult(
        source_file="data/inflation_report.txt",
        extraction=extraction,
        usage=usage,
    )

    serialized = result.model_dump_json()
    parsed = json.loads(serialized)
    assert parsed["source_file"] == "data/inflation_report.txt"
    assert parsed["extraction"]["headline"] == "Inflation Cools to 2.9%"
    assert parsed["usage"]["total_tokens"] == 395
    assert ExtractionResult.model_validate_json(serialized) == result

    with pytest.raises(ValidationError):
        ExtractionResult(source_file="   ", extraction=extraction)


def test_economic_news_extraction_json_schema() -> None:
    schema = EconomicNewsExtraction.model_json_schema()

    assert isinstance(schema, dict)
    assert schema.get("type") == "object"
    properties = schema.get("properties", {})
    for expected_field in (
        "headline",
        "publication_date",
        "entities",
        "indicators",
        "sentiment",
        "summary",
    ):
        assert expected_field in properties
        assert "description" in properties[expected_field]
    assert set(schema.get("required", [])) >= {"headline", "sentiment", "summary"}


def test_extraction_result_source_url_and_is_partial_defaults_and_roundtrip() -> None:
    extraction = EconomicNewsExtraction(
        headline="Inflation in Córdoba rose 2.8%",
        publication_date="2026-12-10",
        entities=["INE"],
        indicators=[],
        sentiment="mixed",
        summary="CPI rose 2.8% in November.",
    )
    # Backward-compatible defaults when omitted
    legacy = ExtractionResult(source_file="01_cpi.txt", extraction=extraction)
    assert legacy.source_url is None
    assert legacy.is_partial is False

    # Legacy JSON without source_url / is_partial still validates cleanly
    legacy_json = (
        '{"source_file":"01_cpi.txt","extraction":'
        + extraction.model_dump_json()
        + ',"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"estimated_cost_usd":0.0}}'
    )
    parsed_legacy = ExtractionResult.model_validate_json(legacy_json)
    assert parsed_legacy.source_url is None
    assert parsed_legacy.is_partial is False

    # Populated source_url & is_partial serialize and deserialize cleanly
    ingested = ExtractionResult(
        source_file="2026-12-10_cpi.txt",
        extraction=extraction,
        source_url="https://lavoz.example.com/inflacion",
        is_partial=True,
    )
    restored = ExtractionResult.model_validate_json(ingested.model_dump_json())
    assert restored.source_url == "https://lavoz.example.com/inflacion"
    assert restored.is_partial is True
