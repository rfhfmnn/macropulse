"""Gemini API client initialization, text generation, and structured extraction."""

import logging
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import _interactions
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.prompts import SYSTEM_PROMPT, build_extraction_prompt
from src.schemas import EconomicNewsExtraction, UsageMetrics

logger = logging.getLogger(__name__)

DEFAULT_MODEL: str = "gemini-3.8-flash"
API_KEY_ENV_VAR: str = "GEMINI_API_KEY"
MODEL_ENV_VAR: str = "GEMINI_MODEL"
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_RETRY_MIN_WAIT_SECONDS: float = 1.0
DEFAULT_RETRY_MAX_WAIT_SECONDS: float = 10.0

# Configurable reference pricing (USD per 1M tokens) for gemini-3.8-flash
# (standard Gemini Flash tier rates; override via helper arguments if needed).
INPUT_COST_PER_1M_TOKENS: float = 0.15
OUTPUT_COST_PER_1M_TOKENS: float = 0.60


def is_retryable_error(exc: BaseException) -> bool:
    """Return True only for transient network, rate-limit, or 5xx server errors.

    Retryable errors include:
    - Built-in ``TimeoutError`` and ``ConnectionError`` subclasses.
    - Transient Gemini SDK connection/timeout errors.
    - Errors carrying an HTTP status code (``status_code`` or ``code``) of
      429 (Too Many Requests) or any 5xx server error (500-599).

    Permanent client errors (such as HTTP 400/401/403/404), configuration
    errors (``ValueError``), and schema validation errors
    (``pydantic.ValidationError``) return ``False`` so they fail fast.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    if isinstance(
        exc,
        (_interactions.APIConnectionError, _interactions.APITimeoutError),
    ):
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "code", None)

    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code == 429 or 500 <= status_code < 600

    return False


def _log_retry(retry_state: RetryCallState) -> None:
    """Log retryable Gemini API failures before sleeping for backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    sleep_seconds = retry_state.next_action.sleep if retry_state.next_action else 0.0
    logger.warning(
        "Retryable Gemini API error (%s); retrying in %.1fs (attempt %d/%d)...",
        exc,
        sleep_seconds,
        retry_state.attempt_number,
        DEFAULT_MAX_RETRIES,
    )


@retry(
    retry=retry_if_exception(is_retryable_error),
    stop=stop_after_attempt(DEFAULT_MAX_RETRIES),
    wait=wait_exponential(
        multiplier=1,
        min=DEFAULT_RETRY_MIN_WAIT_SECONDS,
        max=DEFAULT_RETRY_MAX_WAIT_SECONDS,
    ),
    before_sleep=_log_retry,
    reraise=True,
)
def _create_interaction(client: genai.Client, **kwargs: Any) -> Any:
    """Call ``client.interactions.create`` with exponential backoff retries."""
    return client.interactions.create(**kwargs)


def get_default_model() -> str:
    """Return the Gemini model configured in ``GEMINI_MODEL`` or ``DEFAULT_MODEL``.

    Loads a local ``.env`` file (without overriding already-set environment
    variables). Falls back to ``DEFAULT_MODEL`` if ``GEMINI_MODEL`` is unset
    or blank.
    """
    load_dotenv()
    configured = os.getenv(MODEL_ENV_VAR, "").strip()
    return configured or DEFAULT_MODEL


def create_client(api_key: str | None = None) -> genai.Client:
    """Create and return an authenticated Gemini API client.

    When ``api_key`` is not provided explicitly, environment variables are
    loaded from a local ``.env`` file (without overriding already-set
    environment variables) and ``GEMINI_API_KEY`` is read from the environment.

    Args:
        api_key: Optional Gemini API key. If omitted, read from ``GEMINI_API_KEY``.

    Returns:
        An initialized ``genai.Client`` instance.

    Raises:
        ValueError: If the resolved API key is missing, empty, or whitespace-only.
    """
    if api_key is None:
        load_dotenv()
        resolved_key = os.getenv(API_KEY_ENV_VAR)
    else:
        resolved_key = api_key

    if not resolved_key or not resolved_key.strip():
        raise ValueError(
            f"Missing or empty {API_KEY_ENV_VAR}. Set {API_KEY_ENV_VAR} in your "
            "environment or .env file, or pass api_key explicitly."
        )

    return genai.Client(api_key=resolved_key.strip())


def generate_text(
    prompt: str,
    client: genai.Client | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send a plain-text prompt to Gemini and return the generated text.

    Args:
        prompt: Non-empty text prompt to send to the model.
        client: Optional pre-configured ``genai.Client``. If omitted, a client
            is created via ``create_client()``.
        model: Gemini model identifier to target. Defaults to ``DEFAULT_MODEL``.

    Returns:
        The text generated by the model (``interaction.output_text``).

    Raises:
        ValueError: If ``prompt`` is empty/whitespace-only or if the model
            response contains no text output.
    """
    stripped_prompt = prompt.strip()
    if not stripped_prompt:
        raise ValueError("prompt must not be empty or whitespace-only.")

    active_client = client if client is not None else create_client()
    interaction = _create_interaction(
        active_client,
        model=model,
        input=stripped_prompt,
    )

    if interaction.output_text is None:
        raise ValueError("Gemini API interaction returned no text output.")

    return interaction.output_text


def _read_non_negative_int(obj: Any, *attr_names: str) -> int | None:
    """Read the first non-negative integer attribute found on ``obj``."""
    for name in attr_names:
        value = getattr(obj, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def calculate_usage_metrics(
    usage: Any,
    input_cost_per_1m_tokens: float = INPUT_COST_PER_1M_TOKENS,
    output_cost_per_1m_tokens: float = OUTPUT_COST_PER_1M_TOKENS,
) -> UsageMetrics:
    """Convert a Gemini interaction ``usage`` object into ``UsageMetrics``.

    Reads ``total_input_tokens``, ``total_output_tokens``, and ``total_tokens``
    (matching ``google.genai.interactions.Usage``), with fallbacks to
    ``input_tokens`` and ``output_tokens``. Missing or ``None`` metadata safely
    defaults to ``0`` counts and ``0.0`` USD cost. When ``total_tokens`` is
    absent, it is computed as ``input_tokens + output_tokens``.
    """
    if usage is None:
        return UsageMetrics()

    input_tokens = _read_non_negative_int(usage, "total_input_tokens", "input_tokens")
    output_tokens = _read_non_negative_int(
        usage, "total_output_tokens", "output_tokens"
    )
    total_tokens = _read_non_negative_int(usage, "total_tokens")

    resolved_input = input_tokens if input_tokens is not None else 0
    resolved_output = output_tokens if output_tokens is not None else 0
    resolved_total = (
        total_tokens if total_tokens is not None else resolved_input + resolved_output
    )

    estimated_cost_usd = (
        (resolved_input / 1_000_000) * input_cost_per_1m_tokens
        + (resolved_output / 1_000_000) * output_cost_per_1m_tokens
    )

    return UsageMetrics(
        input_tokens=resolved_input,
        output_tokens=resolved_output,
        total_tokens=resolved_total,
        estimated_cost_usd=estimated_cost_usd,
    )


def aggregate_usage_metrics(metrics_list: list[UsageMetrics]) -> UsageMetrics:
    """Sum token counts and estimated USD cost across multiple ``UsageMetrics``."""
    if not metrics_list:
        return UsageMetrics()

    return UsageMetrics(
        input_tokens=sum(metric.input_tokens for metric in metrics_list),
        output_tokens=sum(metric.output_tokens for metric in metrics_list),
        total_tokens=sum(metric.total_tokens for metric in metrics_list),
        estimated_cost_usd=sum(metric.estimated_cost_usd for metric in metrics_list),
    )


def extract_news_with_usage(
    raw_text: str,
    client: genai.Client | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[EconomicNewsExtraction, UsageMetrics]:
    """Extract a validated economic news record and its token/cost usage metrics.

    Args:
        raw_text: Raw plain-text content of an economic news article.
        client: Optional pre-configured ``genai.Client``. If omitted, a client
            is created via ``create_client()``.
        model: Gemini model identifier to target. Defaults to ``DEFAULT_MODEL``.

    Returns:
        A tuple ``(extraction, usage_metrics)`` with the validated
        ``EconomicNewsExtraction`` and populated ``UsageMetrics``.

    Raises:
        ValueError: If ``raw_text`` is empty/whitespace-only or if the model
            returns ``None`` or blank text output.
        pydantic.ValidationError: If the returned JSON is malformed or violates
            the ``EconomicNewsExtraction`` schema.
    """
    prompt = build_extraction_prompt(raw_text)
    active_client = client if client is not None else create_client()

    interaction = _create_interaction(
        active_client,
        model=model,
        input=prompt,
        system_instruction=SYSTEM_PROMPT,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": EconomicNewsExtraction.model_json_schema(),
        },
    )

    output_text = interaction.output_text
    if output_text is None or not output_text.strip():
        raise ValueError("Gemini API interaction returned empty or missing JSON output.")

    extraction = EconomicNewsExtraction.model_validate_json(output_text)
    usage_metrics = calculate_usage_metrics(getattr(interaction, "usage", None))
    return extraction, usage_metrics


def extract_news(
    raw_text: str,
    client: genai.Client | None = None,
    model: str = DEFAULT_MODEL,
) -> EconomicNewsExtraction:
    """Extract a strictly validated economic news record from raw article text.

    Args:
        raw_text: Raw plain-text content of an economic news article.
        client: Optional pre-configured ``genai.Client``. If omitted, a client
            is created via ``create_client()``.
        model: Gemini model identifier to target. Defaults to ``DEFAULT_MODEL``.

    Returns:
        A validated ``EconomicNewsExtraction`` instance parsed from the model's
        structured JSON response.

    Raises:
        ValueError: If ``raw_text`` is empty/whitespace-only or if the model
            returns ``None`` or blank text output.
        pydantic.ValidationError: If the returned JSON is malformed or violates
            the ``EconomicNewsExtraction`` schema.
    """
    extraction, _ = extract_news_with_usage(raw_text, client=client, model=model)
    return extraction
