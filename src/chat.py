"""Multi-turn conversation history, sliding-window context manager, and interactive CLI."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
import logging
import math
from pathlib import Path
import sys
from typing import Any

from google import genai
from pydantic import ValidationError

from src.extractor import (
    DEFAULT_MODEL,
    _create_interaction,
    aggregate_usage_metrics,
    calculate_usage_metrics,
    create_client,
    get_default_model,
)
from src.schemas import ExtractionResult, UsageMetrics

DEFAULT_INPUT_FILE: Path = Path("output/resultados.jsonl")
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
        (
            "Keep answers concise, factual, cite the relevant source_file, and include "
            "the article's source_url whenever available (especially when an article is "
            "marked as summary_only / partial so the user can open the original link)."
        ),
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

            record_lines = [
                f"[{index}] source_file: {record.source_file}",
            ]
            if record.source_url:
                record_lines.append(f"    source_url: {record.source_url}")
            if record.is_partial:
                record_lines.append("    access: summary_only (partial)")
            record_lines.extend(
                [
                    f"    headline: {ext.headline}",
                    f"    publication_date: {pub_date}",
                    f"    sentiment: {ext.sentiment}",
                    f"    entities: {entities}",
                    f"    indicators: {indicators_text}",
                    f"    summary: {ext.summary}",
                ]
            )
            sections.extend(record_lines)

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


def format_turn_stats(result: ChatTurnResult) -> str:
    """Format concise per-turn token, context window, and cost metrics."""
    trim_note = (
        f" | trimmed: +{result.trimmed_this_turn} (total {result.total_trimmed_turns})"
        if result.trimmed_this_turn > 0 or result.total_trimmed_turns > 0
        else ""
    )
    return (
        f"[tokens: in={result.usage.input_tokens}, out={result.usage.output_tokens}, "
        f"total={result.usage.total_tokens} | "
        f"history: {result.active_turns} turns{trim_note} | "
        f"turn cost: ${result.usage.estimated_cost_usd:.6f} | "
        f"session cost: ${result.session_usage.estimated_cost_usd:.6f} USD]"
    )


def format_history(session: ChatSession) -> str:
    """Format currently retained conversation turns and trimmed-turn statistics."""
    if not session.history:
        return (
            "Conversation history is empty "
            f"(trimmed turns: {session.total_trimmed_turns})."
        )

    lines = [
        f"=== Active Conversation History ({len(session.history)} turns, "
        f"trimmed: {session.total_trimmed_turns}) ==="
    ]
    for index, turn in enumerate(session.history, start=1):
        lines.append(f"[{index}] You: {turn.user_message}")
        lines.append(f"    Assistant: {turn.assistant_message}")
    return "\n".join(lines)


def format_session_summary(session: ChatSession) -> str:
    """Format a concise end-of-session token and cost summary."""
    usage = session.session_usage
    return "\n".join(
        [
            "=== MacroPulse Chat Summary ===",
            f"Turns completed : {session.total_turns_completed}",
            f"Active turns    : {len(session.history)}",
            f"Trimmed turns   : {session.total_trimmed_turns}",
            f"Input tokens    : {usage.input_tokens}",
            f"Output tokens   : {usage.output_tokens}",
            f"Total tokens    : {usage.total_tokens}",
            f"Estimated cost  : ${usage.estimated_cost_usd:.6f} USD",
        ]
    )


def run_chat_loop(
    session: ChatSession,
    *,
    input_fn: Callable[[str], str] = input,
) -> None:
    """Run an interactive multi-turn terminal chat loop over ``session``."""
    print(
        f"MacroPulse Chat loaded {len(session.records)} article(s) "
        f"[model={session.model}, max_context_tokens={session.max_context_tokens}].",
        flush=True,
    )
    print("Commands: /history, /reset, /exit (or Ctrl+C / EOF to quit).", flush=True)

    while True:
        try:
            raw_input = input_fn("\nYou> ")
        except (EOFError, KeyboardInterrupt):
            print("", flush=True)
            break

        message = raw_input.strip()
        if not message:
            continue

        command = message.lower()
        if command in ("/exit", "/quit"):
            break
        if command == "/history":
            print(format_history(session), flush=True)
            continue
        if command == "/reset":
            session.reset()
            print("Conversation history cleared.", flush=True)
            continue

        try:
            result = session.send_message(message)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            continue

        print(f"\nAssistant> {result.assistant_message}", flush=True)
        print(format_turn_stats(result), flush=True)

    print(format_session_summary(session), flush=True)


def resolve_default_input_file(
    run_date: date | None = None,
    *,
    output_root: Path = Path("output"),
) -> Path:
    """Resolve the default JSONL file: today's daily file, latest daily file, or legacy path."""
    target_date = (run_date if run_date is not None else datetime.now().date()).isoformat()
    daily_candidate = output_root / target_date / "resultados.jsonl"
    if daily_candidate.exists():
        return daily_candidate

    if output_root.exists() and output_root.is_dir():
        dated_candidates = sorted(
            (
                entry / "resultados.jsonl"
                for entry in output_root.iterdir()
                if entry.is_dir() and (entry / "resultados.jsonl").is_file()
            ),
            key=lambda path: path.parent.name,
            reverse=True,
        )
        if dated_candidates:
            return dated_candidates[0]

    return output_root / "resultados.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the interactive MacroPulse chat entrypoint."""
    parser = argparse.ArgumentParser(
        prog="macropulse-chat",
        description="Interactive multi-turn Q&A CLI over extracted economic news JSONL.",
    )
    parser.add_argument(
        "-i",
        "--input-file",
        type=Path,
        default=None,
        help=(
            "Path to extracted JSONL file "
            "(default: today's or latest output/YYYY-MM-DD/resultados.jsonl)."
        ),
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target ISO date YYYY-MM-DD to load output/YYYY-MM-DD/resultados.jsonl.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help=(
            "Gemini model identifier "
            f"(default: GEMINI_MODEL env var or {DEFAULT_MODEL})."
        ),
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        help=(
            "Maximum estimated context tokens before trimming oldest turns "
            f"(default: {DEFAULT_MAX_CONTEXT_TOKENS})."
        ),
    )
    return parser.parse_args(argv)


def _configure_logging() -> None:
    """Configure stderr logging so retry and HTTP status messages are visible."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger("src.extractor").setLevel(logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.INFO)


def main(
    argv: list[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    client: genai.Client | None = None,
) -> int:
    """Run the interactive MacroPulse chat CLI and return a process exit code."""
    _configure_logging()
    args = parse_args(argv)

    if args.max_context_tokens <= 0:
        print(
            "Error: --max-context-tokens must be a positive integer.",
            file=sys.stderr,
        )
        return 1

    if args.input_file is not None:
        resolved_input_file = args.input_file
    elif args.date is not None:
        try:
            parsed_date = date.fromisoformat(args.date.strip())
        except ValueError as exc:
            print(f"Error: Invalid --date value: {exc}", file=sys.stderr)
            return 1
        resolved_input_file = Path("output") / parsed_date.isoformat() / "resultados.jsonl"
    else:
        resolved_input_file = resolve_default_input_file()

    try:
        records = load_extraction_results(resolved_input_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not records:
        print(
            f"Error: No extracted news records found in {resolved_input_file}.",
            file=sys.stderr,
        )
        return 1

    resolved_model = args.model if args.model is not None else get_default_model()
    active_client = client if client is not None else create_client()
    session = ChatSession(
        records,
        client=active_client,
        model=resolved_model,
        max_context_tokens=args.max_context_tokens,
    )
    run_chat_loop(session, input_fn=input_fn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
