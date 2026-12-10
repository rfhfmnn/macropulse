"""Multi-turn conversation history and sliding-window context manager over extracted news."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from google import genai
from pydantic import ValidationError

from src.extractor import (
    DEFAULT_MODEL,
    _create_interaction,
    aggregate_usage_metrics,
    calculate_usage_metrics,
    create_client,
)
from src.schemas import ExtractionResult, UsageMetrics

DEFAULT_MAX_CONTEXT_TOKENS: int = 8_000
_CHARS_PER_TOKEN_ESTIMATE: int = 4


@dataclass(frozen=True)
class ConversationTurn:
    """Single completed user/assistant exchange stored in conversation history."""

    user_message: str
    assistant_message: str


@dataclass(frozen=True)
class ChatTurnResult:
    """Response and observability metrics returned after a single chat turn."""

    user_message: str
    assistant_message: str
    usage: UsageMetrics
    active_turns: int
    trimmed_this_turn: int
    total_trimmed_turns: int
    estimated_context_tokens: int
    session_usage: UsageMetrics


def estimate_tokens(text: str) -> int:
    """Estimate token count for ``text`` using a deterministic character heuristic.

    Returns ``0`` for empty or whitespace-only strings and at least ``1`` for
    any non-empty text (approximately 1 token per 4 characters).
    """
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / _CHARS_PER_TOKEN_ESTIMATE))


def load_extraction_results(jsonl_path: Path) -> list[ExtractionResult]:
    """Load and validate ``ExtractionResult`` records from a UTF-8 JSONL file.

    Blank or whitespace-only lines are ignored.

    Raises:
        FileNotFoundError: If ``jsonl_path`` does not exist or is not a file.
        ValueError: If any non-empty line is malformed JSON or violates the
            ``ExtractionResult`` schema (including the 1-based line number).
    """
    if not jsonl_path.exists() or not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL file does not exist: {jsonl_path}")

    records: list[ExtractionResult] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(ExtractionResult.model_validate_json(stripped))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid ExtractionResult record on line {line_number} of "
                    f"{jsonl_path}: {exc}"
                ) from exc

    return records


def build_chat_system_instruction(records: list[ExtractionResult]) -> str:
    """Build a grounded system prompt embedding extracted economic news records."""
    sections: list[str] = [
        "You are an economic news research assistant.",
        (
            "Answer the user's questions strictly using the extracted economic news "
            "records provided below. Never invent figures, dates, entities, or facts "
            "that are not present in these records."
        ),
        (
            "If the requested information is missing from the provided records, state "
            "clearly that it is not available in the loaded articles."
        ),
        "Keep answers concise, factual, and cite the relevant source_file when helpful.",
        "",
        "=== Extracted Economic News Records ===",
    ]

    if not records:
        sections.append("(No economic news records loaded.)")
    else:
        for index, record in enumerate(records, start=1):
            ext = record.extraction
            pub_date = ext.publication_date if ext.publication_date is not None else "unknown"
            entities = ", ".join(ext.entities) if ext.entities else "none"

            if ext.indicators:
                indicator_parts = []
                for ind in ext.indicators:
                    details = [ind.value]
                    if ind.unit:
                        details.append(f"unit={ind.unit}")
                    if ind.period:
                        details.append(f"period={ind.period}")
                    indicator_parts.append(f"{ind.name}: {' | '.join(details)}")
                indicators_text = "; ".join(indicator_parts)
            else:
                indicators_text = "none"

            sections.extend(
                [
                    f"[{index}] source_file: {record.source_file}",
                    f"    headline: {ext.headline}",
                    f"    publication_date: {pub_date}",
                    f"    sentiment: {ext.sentiment}",
                    f"    entities: {entities}",
                    f"    indicators: {indicators_text}",
                    f"    summary: {ext.summary}",
                ]
            )

    return "\n".join(sections)


def _turn_tokens(turn: ConversationTurn) -> int:
    """Return estimated tokens consumed by a single stored conversation turn."""
    return estimate_tokens(turn.user_message) + estimate_tokens(turn.assistant_message)


def _build_interaction_steps(
    history: list[ConversationTurn],
    new_user_message: str,
) -> list[dict[str, Any]]:
    """Build Gemini Interactions API steps for active history plus the new message."""
    steps: list[dict[str, Any]] = []
    for turn in history:
        steps.append(
            {
                "type": "user_input",
                "content": [{"type": "text", "text": turn.user_message}],
            }
        )
        steps.append(
            {
                "type": "model_output",
                "content": [{"type": "text", "text": turn.assistant_message}],
            }
        )

    steps.append(
        {
            "type": "user_input",
            "content": [{"type": "text", "text": new_user_message}],
        }
    )
    return steps


class ChatSession:
    """Stateful multi-turn chat session with sliding-window context trimming."""

    def __init__(
        self,
        records: list[ExtractionResult],
        *,
        client: genai.Client | None = None,
        model: str = DEFAULT_MODEL,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be a positive integer.")

        self.records: list[ExtractionResult] = list(records)
        self._client: genai.Client | None = client
        self.model: str = model
        self.max_context_tokens: int = max_context_tokens
        self.system_instruction: str = build_chat_system_instruction(self.records)
        self._base_tokens: int = estimate_tokens(self.system_instruction)
        self._history: list[ConversationTurn] = []
        self._total_trimmed_turns: int = 0
        self._usage_records: list[UsageMetrics] = []

    @property
    def history(self) -> tuple[ConversationTurn, ...]:
        """Return an immutable snapshot of the active conversation turns."""
        return tuple(self._history)

    @property
    def total_trimmed_turns(self) -> int:
        """Return total number of oldest turns trimmed since init or last reset."""
        return self._total_trimmed_turns

    @property
    def total_turns_completed(self) -> int:
        """Return total number of successful turns completed in this session."""
        return len(self._usage_records)

    @property
    def session_usage(self) -> UsageMetrics:
        """Return cumulative token usage and estimated USD cost across the session."""
        return aggregate_usage_metrics(self._usage_records)

    def reset(self) -> None:
        """Clear active conversation history and trimmed-turn counter.

        Loaded news records and cumulative ``session_usage`` are preserved.
        """
        self._history.clear()
        self._total_trimmed_turns = 0

    def _trim_history_for_message(self, new_user_message: str) -> tuple[int, int]:
        """Trim oldest turns until estimated context fits ``max_context_tokens``.

        Always preserves the base system instruction and ``new_user_message``.

        Returns:
            A tuple ``(trimmed_count, estimated_context_tokens)``.
        """
        new_msg_tokens = estimate_tokens(new_user_message)
        history_tokens = sum(_turn_tokens(turn) for turn in self._history)
        trimmed = 0

        while (
            self._history
            and (self._base_tokens + history_tokens + new_msg_tokens)
            > self.max_context_tokens
        ):
            dropped = self._history.pop(0)
            history_tokens -= _turn_tokens(dropped)
            trimmed += 1

        self._total_trimmed_turns += trimmed
        estimated_total = self._base_tokens + history_tokens + new_msg_tokens
        return trimmed, estimated_total

    def send_message(self, user_message: str) -> ChatTurnResult:
        """Send a user message with managed conversation history to Gemini.

        Raises:
            ValueError: If ``user_message`` is empty/whitespace-only or if the
                model returns ``None`` or blank text output.
        """
        stripped_message = user_message.strip()
        if not stripped_message:
            raise ValueError("user_message must not be empty or whitespace-only.")

        trimmed_this_turn, estimated_context_tokens = self._trim_history_for_message(
            stripped_message
        )
        steps = _build_interaction_steps(self._history, stripped_message)

        if self._client is None:
            self._client = create_client()

        interaction = _create_interaction(
            self._client,
            model=self.model,
            system_instruction=self.system_instruction,
            input=steps,
        )

        output_text = interaction.output_text
        if output_text is None or not output_text.strip():
            raise ValueError("Gemini API interaction returned empty or missing text output.")

        reply = output_text.strip()
        usage = calculate_usage_metrics(getattr(interaction, "usage", None))
        self._history.append(
            ConversationTurn(user_message=stripped_message, assistant_message=reply)
        )
        self._usage_records.append(usage)

        return ChatTurnResult(
            user_message=stripped_message,
            assistant_message=reply,
            usage=usage,
            active_turns=len(self._history),
            trimmed_this_turn=trimmed_this_turn,
            total_trimmed_turns=self._total_trimmed_turns,
            estimated_context_tokens=estimated_context_tokens,
            session_usage=self.session_usage,
        )
