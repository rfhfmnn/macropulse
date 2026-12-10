import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from dotenv import load_dotenv as real_load_dotenv
from google.genai import _interactions
from google.genai import errors as genai_errors
from pydantic import ValidationError

from src import extractor
from src.extractor import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MODEL,
    INPUT_COST_PER_1M_TOKENS,
    OUTPUT_COST_PER_1M_TOKENS,
    aggregate_usage_metrics,
    calculate_usage_metrics,
    create_client,
    extract_news,
    extract_news_with_usage,
    generate_text,
    get_default_model,
    is_retryable_error,
)
from src.prompts import SYSTEM_PROMPT, build_extraction_prompt
from src.schemas import EconomicIndicator, EconomicNewsExtraction, UsageMetrics


def test_default_model_is_gemini_3_8_flash() -> None:
    assert DEFAULT_MODEL == "gemini-3.8-flash"


def test_get_default_model_reads_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "  gemini-3.5-flash-lite  ")
    monkeypatch.setattr(extractor, "load_dotenv", MagicMock(return_value=False))

    assert get_default_model() == "gemini-3.5-flash-lite"


@pytest.mark.parametrize("bad_value", [None, "", "   "])
def test_get_default_model_falls_back_when_unset_or_blank(
    bad_value: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if bad_value is None:
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
    else:
        monkeypatch.setenv("GEMINI_MODEL", bad_value)
    monkeypatch.setattr(extractor, "load_dotenv", MagicMock(return_value=False))

    assert get_default_model() == DEFAULT_MODEL


def test_create_client_reads_api_key_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "  env-test-key  ")
    mock_load_dotenv = MagicMock(return_value=False)
    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)

    monkeypatch.setattr(extractor, "load_dotenv", mock_load_dotenv)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client()

    assert client is mock_client_instance
    mock_load_dotenv.assert_called_once_with()
    mock_client_cls.assert_called_once_with(api_key="env-test-key")


def test_create_client_loads_api_key_from_dotenv_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("GEMINI_API_KEY=dotenv-test-key\n", encoding="utf-8")

    # Ensure monkeypatch restores GEMINI_API_KEY state after load_dotenv mutates os.environ.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(
        extractor,
        "load_dotenv",
        lambda: real_load_dotenv(dotenv_path=dotenv_file),
    )

    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client()

    assert client is mock_client_instance
    mock_client_cls.assert_called_once_with(api_key="dotenv-test-key")


def test_create_client_uses_explicit_api_key_without_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mock_load_dotenv = MagicMock(return_value=False)
    mock_client_instance = MagicMock()
    mock_client_cls = MagicMock(return_value=mock_client_instance)

    monkeypatch.setattr(extractor, "load_dotenv", mock_load_dotenv)
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    client = create_client(api_key="  direct-test-key  ")

    assert client is mock_client_instance
    mock_load_dotenv.assert_not_called()
    mock_client_cls.assert_called_once_with(api_key="direct-test-key")


@pytest.mark.parametrize("bad_env_value", [None, "", " ", "   \t\n"])
def test_create_client_raises_value_error_when_env_key_missing_or_blank(
    bad_env_value: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if bad_env_value is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", bad_env_value)

    monkeypatch.setattr(extractor, "load_dotenv", MagicMock(return_value=False))
    mock_client_cls = MagicMock()
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_client()

    mock_client_cls.assert_not_called()


@pytest.mark.parametrize("bad_explicit_key", ["", " ", "\n\t  "])
def test_create_client_raises_value_error_when_explicit_key_is_blank(
    bad_explicit_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client_cls = MagicMock()
    monkeypatch.setattr(extractor.genai, "Client", mock_client_cls)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_client(api_key=bad_explicit_key)

    mock_client_cls.assert_not_called()


def test_generate_text_calls_interactions_create_with_default_model() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="Inflation eased to 2.9% in March."
    )

    result = generate_text("  Summarize the inflation report.  ", client=mock_client)

    assert result == "Inflation eased to 2.9% in March."
    mock_client.interactions.create.assert_called_once_with(
        model=DEFAULT_MODEL,
        input="Summarize the inflation report.",
    )


def test_generate_text_supports_custom_model_and_default_client_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="Rate held at 5.25%."
    )
    mock_create_client = MagicMock(return_value=mock_client)
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    result = generate_text("Check central bank decision.", model="gemini-4-argon")

    assert result == "Rate held at 5.25%."
    mock_create_client.assert_called_once_with()
    mock_client.interactions.create.assert_called_once_with(
        model="gemini-4-argon",
        input="Check central bank decision.",
    )


@pytest.mark.parametrize("empty_prompt", ["", " ", "   ", "\n\t  ", "\r\n\t "])
def test_generate_text_raises_value_error_on_empty_or_whitespace_prompt(
    empty_prompt: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    mock_create_client = MagicMock()
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        generate_text(empty_prompt, client=mock_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        generate_text(empty_prompt)

    mock_client.interactions.create.assert_not_called()
    mock_create_client.assert_not_called()


def test_generate_text_raises_value_error_when_output_text_is_none() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(output_text=None)

    with pytest.raises(ValueError, match="no text output"):
        generate_text("Hello Gemini", client=mock_client)


def test_extract_news_returns_validated_model_and_passes_expected_sdk_args() -> None:
    raw_article = (
        "COOKIE BANNER | SUBSCRIBE NOW\n"
        "Federal Reserve Holds Rates Steady at 5.25% in May 2025\n"
        "Published 2025-05-07. The Federal Reserve kept its benchmark interest rate at 5.25%."
    )
    payload = {
        "headline": "Federal Reserve Holds Rates Steady at 5.25% in May 2025",
        "publication_date": "2025-05-07",
        "entities": ["Federal Reserve"],
        "indicators": [
            {
                "name": "Interest Rate",
                "value": "5.25%",
                "unit": "%",
                "period": "May 2025",
            }
        ],
        "sentiment": "neutral",
        "summary": "The Federal Reserve kept its benchmark interest rate unchanged at 5.25%.",
    }
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(payload)
    )

    result = extract_news(raw_article, client=mock_client)

    assert isinstance(result, EconomicNewsExtraction)
    assert result == EconomicNewsExtraction(
        headline="Federal Reserve Holds Rates Steady at 5.25% in May 2025",
        publication_date="2025-05-07",
        entities=["Federal Reserve"],
        indicators=[
            EconomicIndicator(
                name="Interest Rate",
                value="5.25%",
                unit="%",
                period="May 2025",
            )
        ],
        sentiment="neutral",
        summary="The Federal Reserve kept its benchmark interest rate unchanged at 5.25%.",
    )
    mock_client.interactions.create.assert_called_once_with(
        model=DEFAULT_MODEL,
        input=build_extraction_prompt(raw_article),
        system_instruction=SYSTEM_PROMPT,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EconomicNewsExtraction.model_json_schema(),
        },
    )


def test_extract_news_supports_custom_model_and_default_client_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_article = "Inflation cooled to 2.8% year-over-year."
    payload = {
        "headline": "Inflation Cools to 2.8%",
        "publication_date": None,
        "entities": [],
        "indicators": [{"name": "Inflation", "value": "2.8%"}],
        "sentiment": "positive",
        "summary": "Annual inflation eased to 2.8%.",
    }
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(payload)
    )
    mock_create_client = MagicMock(return_value=mock_client)
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    result = extract_news(raw_article, model="gemini-4-argon")

    assert result.headline == "Inflation Cools to 2.8%"
    assert result.publication_date is None
    mock_create_client.assert_called_once_with()
    mock_client.interactions.create.assert_called_once_with(
        model="gemini-4-argon",
        input=build_extraction_prompt(raw_article),
        system_instruction=SYSTEM_PROMPT,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EconomicNewsExtraction.model_json_schema(),
        },
    )


@pytest.mark.parametrize("empty_raw_text", ["", " ", "   ", "\n\t  ", "\r\n\t "])
def test_extract_news_raises_value_error_on_empty_raw_text_without_calling_client(
    empty_raw_text: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = MagicMock()
    mock_create_client = MagicMock()
    monkeypatch.setattr(extractor, "create_client", mock_create_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        extract_news(empty_raw_text, client=mock_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        extract_news(empty_raw_text)

    mock_client.interactions.create.assert_not_called()
    mock_create_client.assert_not_called()


@pytest.mark.parametrize("bad_output_text", [None, "", " ", "   \n\t  "])
def test_extract_news_raises_value_error_when_output_text_is_none_or_blank(
    bad_output_text: str | None,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=bad_output_text
    )

    with pytest.raises(ValueError, match="empty or missing JSON output"):
        extract_news("Central bank released quarterly inflation report.", client=mock_client)


@pytest.mark.parametrize(
    "malformed_json",
    [
        "{not valid json",
        '{"headline": "Truncated"',
        "Here is your JSON: {}",
    ],
)
def test_extract_news_raises_validation_error_on_malformed_json(
    malformed_json: str,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=malformed_json
    )

    with pytest.raises(ValidationError):
        extract_news("GDP grew 1.4% in Q1.", client=mock_client)


@pytest.mark.parametrize(
    "invalid_payload",
    [
        # Missing required headline
        {
            "publication_date": "2025-05-07",
            "entities": ["ECB"],
            "indicators": [],
            "sentiment": "neutral",
            "summary": "ECB kept policy unchanged.",
        },
        # Invalid sentiment literal
        {
            "headline": "ECB Holds Rates",
            "publication_date": "2025-05-07",
            "entities": ["ECB"],
            "indicators": [],
            "sentiment": "bullish",
            "summary": "ECB kept policy unchanged.",
        },
        # Invalid publication_date format
        {
            "headline": "ECB Holds Rates",
            "publication_date": "07/05/2025",
            "entities": ["ECB"],
            "indicators": [],
            "sentiment": "neutral",
            "summary": "ECB kept policy unchanged.",
        },
        # Blank summary
        {
            "headline": "ECB Holds Rates",
            "publication_date": None,
            "entities": [],
            "indicators": [],
            "sentiment": "neutral",
            "summary": "   ",
        },
    ],
)
def test_extract_news_raises_validation_error_on_schema_violation(
    invalid_payload: dict,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(invalid_payload)
    )

    with pytest.raises(ValidationError):
        extract_news("ECB kept policy unchanged.", client=mock_client)


class _StatusCodeError(Exception):
    """Minimal exception carrying an HTTP status_code attribute for retry tests."""

    def __init__(self, status_code: int, message: str = "HTTP error") -> None:
        super().__init__(message)
        self.status_code = status_code


def _valid_extraction_payload() -> dict:
    return {
        "headline": "Central Bank Holds Policy Rate at 4.50%",
        "publication_date": "2025-06-01",
        "entities": ["Central Bank"],
        "indicators": [{"name": "Policy Rate", "value": "4.50%", "unit": "%"}],
        "sentiment": "neutral",
        "summary": "The central bank kept its benchmark policy rate unchanged at 4.50%.",
    }


@pytest.mark.parametrize(
    "exc",
    [
        genai_errors.ClientError(429, {"error": {"message": "Too Many Requests"}}),
        genai_errors.ServerError(500, {"error": {"message": "Internal Server Error"}}),
        genai_errors.ServerError(502, {"error": {"message": "Bad Gateway"}}),
        genai_errors.ServerError(503, {"error": {"message": "Service Unavailable"}}),
        genai_errors.ServerError(504, {"error": {"message": "Gateway Timeout"}}),
        _StatusCodeError(429, "Rate limit exceeded"),
        _StatusCodeError(503, "Temporarily unavailable"),
        TimeoutError("request timed out"),
        ConnectionError("connection dropped"),
        ConnectionResetError("peer reset connection"),
        _interactions.APIConnectionError(request=MagicMock()),
        _interactions.APITimeoutError(request=MagicMock()),
    ],
)
def test_is_retryable_error_returns_true_for_transient_errors(
    exc: BaseException,
) -> None:
    assert is_retryable_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        genai_errors.ClientError(400, {"error": {"message": "Bad Request"}}),
        genai_errors.ClientError(401, {"error": {"message": "Unauthorized"}}),
        genai_errors.ClientError(403, {"error": {"message": "Forbidden"}}),
        genai_errors.ClientError(404, {"error": {"message": "Not Found"}}),
        _StatusCodeError(400, "Bad Request"),
        _StatusCodeError(401, "Unauthorized"),
        _StatusCodeError(403, "Forbidden"),
        _StatusCodeError(404, "Not Found"),
        ValueError("invalid configuration"),
        RuntimeError("unexpected error"),
    ],
)
def test_is_retryable_error_returns_false_for_non_retryable_errors(
    exc: BaseException,
) -> None:
    assert is_retryable_error(exc) is False


def test_is_retryable_error_returns_false_for_validation_error() -> None:
    with pytest.raises(ValidationError) as exc_info:
        EconomicNewsExtraction.model_validate({})

    assert is_retryable_error(exc_info.value) is False


@pytest.mark.parametrize(
    "transient_exc",
    [
        genai_errors.ClientError(429, {"error": {"message": "Rate limit"}}),
        genai_errors.ServerError(503, {"error": {"message": "Unavailable"}}),
        TimeoutError("temporary timeout"),
    ],
)
def test_extract_news_retries_transient_error_and_succeeds(
    transient_exc: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sleep = MagicMock()
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", mock_sleep)

    payload = _valid_extraction_payload()
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        transient_exc,
        SimpleNamespace(output_text=json.dumps(payload)),
    ]

    result = extract_news("Central bank held rates at 4.50%.", client=mock_client)

    assert isinstance(result, EconomicNewsExtraction)
    assert result.headline == payload["headline"]
    assert mock_client.interactions.create.call_count == 2
    assert mock_sleep.call_count == 1


def test_extract_news_exhausts_retries_and_reraises_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sleep = MagicMock()
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", mock_sleep)

    rate_limit_error = genai_errors.ClientError(
        429, {"error": {"message": "Quota exceeded"}}
    )
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = rate_limit_error

    with pytest.raises(genai_errors.ClientError) as exc_info:
        extract_news("Central bank held rates at 4.50%.", client=mock_client)

    assert exc_info.value is rate_limit_error
    assert mock_client.interactions.create.call_count == DEFAULT_MAX_RETRIES
    assert mock_sleep.call_count == DEFAULT_MAX_RETRIES - 1


@pytest.mark.parametrize(
    "non_retryable_exc",
    [
        ValueError("bad input"),
        genai_errors.ClientError(400, {"error": {"message": "Bad Request"}}),
        genai_errors.ClientError(401, {"error": {"message": "Unauthorized"}}),
        genai_errors.ClientError(403, {"error": {"message": "Forbidden"}}),
    ],
)
def test_extract_news_does_not_retry_non_retryable_errors(
    non_retryable_exc: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sleep = MagicMock()
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", mock_sleep)

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = non_retryable_exc

    with pytest.raises(type(non_retryable_exc)) as exc_info:
        extract_news("Central bank held rates at 4.50%.", client=mock_client)

    assert exc_info.value is non_retryable_exc
    assert mock_client.interactions.create.call_count == 1
    mock_sleep.assert_not_called()


def test_extract_news_does_not_retry_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sleep = MagicMock()
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", mock_sleep)

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text='{"headline": "Missing required fields"}'
    )

    with pytest.raises(ValidationError):
        extract_news("Central bank held rates at 4.50%.", client=mock_client)

    assert mock_client.interactions.create.call_count == 1
    mock_sleep.assert_not_called()


def test_generate_text_retries_transient_error_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sleep = MagicMock()
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", mock_sleep)

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        genai_errors.ServerError(503, {"error": {"message": "Service Unavailable"}}),
        SimpleNamespace(output_text="Recovered response"),
    ]

    result = generate_text("Summarize GDP growth.", client=mock_client)

    assert result == "Recovered response"
    assert mock_client.interactions.create.call_count == 2
    assert mock_sleep.call_count == 1


def test_pricing_constants_are_positive_numbers() -> None:
    assert INPUT_COST_PER_1M_TOKENS > 0
    assert OUTPUT_COST_PER_1M_TOKENS > 0


def test_calculate_usage_metrics_from_interactions_usage_object() -> None:
    usage = SimpleNamespace(
        total_input_tokens=2_000,
        total_output_tokens=500,
        total_tokens=2_500,
    )

    metrics = calculate_usage_metrics(usage)

    expected_cost = (
        (2_000 / 1_000_000) * INPUT_COST_PER_1M_TOKENS
        + (500 / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    )
    assert metrics.input_tokens == 2_000
    assert metrics.output_tokens == 500
    assert metrics.total_tokens == 2_500
    assert metrics.estimated_cost_usd == pytest.approx(expected_cost)


def test_calculate_usage_metrics_supports_custom_pricing_and_fallback_attr_names() -> (
    None
):
    usage = SimpleNamespace(input_tokens=1_000_000, output_tokens=500_000)

    metrics = calculate_usage_metrics(
        usage,
        input_cost_per_1m_tokens=0.20,
        output_cost_per_1m_tokens=0.80,
    )

    assert metrics.input_tokens == 1_000_000
    assert metrics.output_tokens == 500_000
    assert metrics.total_tokens == 1_500_000
    assert metrics.estimated_cost_usd == pytest.approx(0.60)


def test_calculate_usage_metrics_computes_total_tokens_when_absent() -> None:
    usage = SimpleNamespace(
        total_input_tokens=1_200,
        total_output_tokens=300,
        total_tokens=None,
    )

    metrics = calculate_usage_metrics(usage)

    assert metrics.input_tokens == 1_200
    assert metrics.output_tokens == 300
    assert metrics.total_tokens == 1_500


@pytest.mark.parametrize(
    "usage_obj, expected_input, expected_output, expected_total",
    [
        (None, 0, 0, 0),
        (SimpleNamespace(), 0, 0, 0),
        (
            SimpleNamespace(
                total_input_tokens=None,
                total_output_tokens=None,
                total_tokens=None,
            ),
            0,
            0,
            0,
        ),
        (
            SimpleNamespace(total_input_tokens=400, total_output_tokens=None),
            400,
            0,
            400,
        ),
        (
            SimpleNamespace(total_input_tokens=None, total_output_tokens=150),
            0,
            150,
            150,
        ),
    ],
)
def test_calculate_usage_metrics_handles_missing_or_partial_metadata(
    usage_obj: object,
    expected_input: int,
    expected_output: int,
    expected_total: int,
) -> None:
    metrics = calculate_usage_metrics(usage_obj)

    expected_cost = (
        (expected_input / 1_000_000) * INPUT_COST_PER_1M_TOKENS
        + (expected_output / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    )
    assert metrics.input_tokens == expected_input
    assert metrics.output_tokens == expected_output
    assert metrics.total_tokens == expected_total
    assert metrics.estimated_cost_usd == pytest.approx(expected_cost)


def test_aggregate_usage_metrics_sums_multiple_records() -> None:
    metrics_list = [
        UsageMetrics(
            input_tokens=1_000,
            output_tokens=200,
            total_tokens=1_200,
            estimated_cost_usd=0.00027,
        ),
        UsageMetrics(
            input_tokens=2_500,
            output_tokens=500,
            total_tokens=3_000,
            estimated_cost_usd=0.000675,
        ),
    ]

    aggregated = aggregate_usage_metrics(metrics_list)

    assert aggregated.input_tokens == 3_500
    assert aggregated.output_tokens == 700
    assert aggregated.total_tokens == 4_200
    assert aggregated.estimated_cost_usd == pytest.approx(0.000945)


def test_aggregate_usage_metrics_returns_zeroed_metrics_for_empty_list() -> None:
    aggregated = aggregate_usage_metrics([])

    assert aggregated == UsageMetrics(
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        estimated_cost_usd=0.0,
    )


def test_extract_news_with_usage_returns_extraction_and_populated_metrics() -> None:
    payload = _valid_extraction_payload()
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(payload),
        usage=SimpleNamespace(
            total_input_tokens=1_500,
            total_output_tokens=400,
            total_tokens=1_900,
        ),
    )

    extraction, usage = extract_news_with_usage(
        "Central bank held policy rate at 4.50%.",
        client=mock_client,
    )

    expected_cost = (
        (1_500 / 1_000_000) * INPUT_COST_PER_1M_TOKENS
        + (400 / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    )
    assert isinstance(extraction, EconomicNewsExtraction)
    assert extraction.headline == payload["headline"]
    assert isinstance(usage, UsageMetrics)
    assert usage.input_tokens == 1_500
    assert usage.output_tokens == 400
    assert usage.total_tokens == 1_900
    assert usage.estimated_cost_usd == pytest.approx(expected_cost)


def test_extract_news_with_usage_falls_back_to_zero_when_usage_missing() -> None:
    payload = _valid_extraction_payload()
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=json.dumps(payload),
    )

    extraction, usage = extract_news_with_usage(
        "Central bank held policy rate at 4.50%.",
        client=mock_client,
    )

    assert extraction.headline == payload["headline"]
    assert usage == UsageMetrics()


def test_retry_logs_warning_before_sleep(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _StatusCodeError(503, "Service Unavailable"),
        SimpleNamespace(output_text="Recovered"),
    ]
    monkeypatch.setattr(extractor._create_interaction.retry, "sleep", lambda _: None)

    with caplog.at_level("WARNING", logger="src.extractor"):
        result = generate_text("Ping", client=mock_client)

    assert result == "Recovered"
    assert any("Retryable Gemini API error" in rec.message for rec in caplog.records)
