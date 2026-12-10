"""Offline unit tests for multi-turn conversation history and context management."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import chat as chat_module
from src.chat import (
    DEFAULT_INPUT_FILE,
    DEFAULT_MAX_CONTEXT_TOKENS,
    ChatSession,
    ChatTurnResult,
    ConversationTurn,
    build_chat_system_instruction,
    estimate_tokens,
    load_extraction_results,
    main,
    parse_args,
    resolve_default_input_file,
)
from src.extractor import DEFAULT_MODEL, INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS
from src.schemas import (
    EconomicIndicator,
    EconomicNewsExtraction,
    ExtractionResult,
    UsageMetrics,
)


def _sample_record(
    source_file: str = "01_inflation.txt",
    headline: str = "Inflation Rose to 3.4%",
    publication_date: str | None = "2026-05-14",
    entities: list[str] | None = None,
    indicators: list[EconomicIndicator] | None = None,
    sentiment: str = "mixed",
    summary: str = "Headline CPI rose 3.4% YoY in April.",
) -> ExtractionResult:
    return ExtractionResult(
        source_file=source_file,
        extraction=EconomicNewsExtraction(
            headline=headline,
            publication_date=publication_date,
            entities=entities if entities is not None else ["Central Bank", "INE"],
            indicators=(
                indicators
                if indicators is not None
                else [
                    EconomicIndicator(
                        name="CPI",
                        value="3.4%",
                        unit="%",
                        period="April 2026",
                    )
                ]
            ),
            sentiment=sentiment,  # type: ignore[arg-type]
            summary=summary,
        ),
        usage=UsageMetrics(
            input_tokens=500,
            output_tokens=150,
            total_tokens=650,
            estimated_cost_usd=0.000165,
        ),
    )


def _mock_interaction(
    text: str | None,
    input_tokens: int = 200,
    output_tokens: int = 50,
) -> SimpleNamespace:
    return SimpleNamespace(
        output_text=text,
        usage=SimpleNamespace(
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


# ---------------------------------------------------------------------------
# load_extraction_results
# ---------------------------------------------------------------------------


def test_load_extraction_results_reads_valid_jsonl_and_skips_blank_lines(
    tmp_path: Path,
) -> None:
    r1 = _sample_record("01_cpi.txt", "CPI Rose 3.4%")
    r2 = _sample_record("02_gdp.txt", "GDP Grew 2.1%", publication_date=None, indicators=[])
    jsonl_path = tmp_path / "resultados.jsonl"
    jsonl_path.write_text(
        f"\n{r1.model_dump_json()}\n   \n{r2.model_dump_json()}\n",
        encoding="utf-8",
    )

    loaded = load_extraction_results(jsonl_path)

    assert len(loaded) == 2
    assert loaded[0].source_file == "01_cpi.txt"
    assert loaded[1].source_file == "02_gdp.txt"
    assert loaded[1].extraction.publication_date is None


def test_load_extraction_results_raises_file_not_found_for_missing_path(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError, match="missing.jsonl"):
        load_extraction_results(missing)


def test_load_extraction_results_raises_value_error_with_line_number_on_bad_json(
    tmp_path: Path,
) -> None:
    r1 = _sample_record()
    jsonl_path = tmp_path / "bad.jsonl"
    jsonl_path.write_text(
        f"{r1.model_dump_json()}\n{{not valid json\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        load_extraction_results(jsonl_path)


def test_load_extraction_results_raises_value_error_with_line_number_on_schema_error(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "schema_error.jsonl"
    jsonl_path.write_text('{"source_file": "01.txt"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_extraction_results(jsonl_path)


# ---------------------------------------------------------------------------
# build_chat_system_instruction & estimate_tokens
# ---------------------------------------------------------------------------


def test_build_chat_system_instruction_includes_record_fields() -> None:
    record = _sample_record(
        source_file="01_inflation_report.txt",
        headline="Inflation Rebounds to 3.4%",
        publication_date="2026-05-14",
        entities=["INE", "ECB"],
        sentiment="mixed",
        summary="Food and services drove CPI higher.",
    )

    prompt = build_chat_system_instruction([record])

    assert "01_inflation_report.txt" in prompt
    assert "Inflation Rebounds to 3.4%" in prompt
    assert "2026-05-14" in prompt
    assert "INE, ECB" in prompt
    assert "CPI: 3.4% | unit=% | period=April 2026" in prompt
    assert "mixed" in prompt
    assert "Food and services drove CPI higher." in prompt
    assert "not available" in prompt.lower() or "missing" in prompt.lower()


def test_build_chat_system_instruction_includes_source_url_and_partial_status() -> None:
    record = _sample_record(source_file="2026-12-10_inflacion.txt").model_copy(
        update={
            "source_url": "https://lavoz.example.com/inflacion",
            "is_partial": True,
        }
    )

    prompt = build_chat_system_instruction([record])

    assert "source_url: https://lavoz.example.com/inflacion" in prompt
    assert "access: summary_only (partial)" in prompt


@pytest.mark.parametrize("blank", ["", " ", "\n\t  "])
def test_estimate_tokens_returns_zero_for_empty_or_whitespace(blank: str) -> None:
    assert estimate_tokens(blank) == 0


def test_estimate_tokens_returns_positive_int_and_scales_with_length() -> None:
    short_count = estimate_tokens("Hi")
    long_count = estimate_tokens("Inflation rose 3.4% in April 2026 according to INE.")

    assert short_count >= 1
    assert long_count > short_count


# ---------------------------------------------------------------------------
# ChatSession: multi-turn history, sliding window, retries, usage, reset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_budget", [0, -1, -500])
def test_chat_session_rejects_non_positive_max_context_tokens(bad_budget: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        ChatSession([_sample_record()], max_context_tokens=bad_budget)


@pytest.mark.parametrize("blank_msg", ["", "   ", "\n\t"])
def test_chat_session_rejects_blank_user_message(blank_msg: str) -> None:
    mock_client = MagicMock()
    session = ChatSession([_sample_record()], client=mock_client)

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        session.send_message(blank_msg)

    mock_client.interactions.create.assert_not_called()
    assert session.history == ()


def test_chat_session_sends_multi_turn_steps_and_tracks_usage() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _mock_interaction("CPI rose to 3.4%.", input_tokens=300, output_tokens=20),
        _mock_interaction("The Central Bank and INE were mentioned.", input_tokens=380, output_tokens=30),
    ]
    session = ChatSession(
        [_sample_record()],
        client=mock_client,
        model="gemini-3.5-flash-lite",
        max_context_tokens=4_000,
    )

    turn1 = session.send_message("What happened to inflation?")
    turn2 = session.send_message("Which entities were mentioned?")

    assert isinstance(turn1, ChatTurnResult)
    assert turn1.assistant_message == "CPI rose to 3.4%."
    assert turn1.active_turns == 1
    assert turn1.trimmed_this_turn == 0
    assert turn2.assistant_message == "The Central Bank and INE were mentioned."
    assert turn2.active_turns == 2
    assert turn2.trimmed_this_turn == 0

    # Verify second API call included Turn 1 history + Turn 2 user input as steps.
    second_call_kwargs = mock_client.interactions.create.call_args_list[1].kwargs
    assert second_call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert second_call_kwargs["system_instruction"] == session.system_instruction
    assert second_call_kwargs["input"] == [
        {
            "type": "user_input",
            "content": [{"type": "text", "text": "What happened to inflation?"}],
        },
        {
            "type": "model_output",
            "content": [{"type": "text", "text": "CPI rose to 3.4%."}],
        },
        {
            "type": "user_input",
            "content": [{"type": "text", "text": "Which entities were mentioned?"}],
        },
    ]

    # Verify cumulative usage and USD cost.
    expected_cost = (
        (680 / 1_000_000) * INPUT_COST_PER_1M_TOKENS
        + (50 / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    )
    assert session.total_turns_completed == 2
    assert session.session_usage.input_tokens == 680
    assert session.session_usage.output_tokens == 50
    assert session.session_usage.total_tokens == 730
    assert session.session_usage.estimated_cost_usd == pytest.approx(expected_cost)
    assert turn2.session_usage == session.session_usage


def test_chat_session_trims_oldest_turns_when_context_budget_exceeded() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _mock_interaction("Answer one " + ("x" * 120)),
        _mock_interaction("Answer two " + ("y" * 120)),
        _mock_interaction("Answer three"),
    ]
    records = [_sample_record()]
    base_tokens = estimate_tokens(build_chat_system_instruction(records))
    # Budget allows base prompt + ~1 turn, so by turn 3 the oldest turn must be trimmed.
    tight_budget = base_tokens + 65

    session = ChatSession(
        records,
        client=mock_client,
        max_context_tokens=tight_budget,
    )

    session.send_message("First question " + ("a" * 80))
    res2 = session.send_message("Second question " + ("b" * 80))
    res3 = session.send_message("Third question")

    assert res2.trimmed_this_turn >= 1 or res3.trimmed_this_turn >= 1
    assert session.total_trimmed_turns >= 1
    # The oldest turn ("First question...") should have been dropped.
    retained_questions = [t.user_message for t in session.history]
    assert not any(q.startswith("First question") for q in retained_questions)
    assert retained_questions[-1] == "Third question"


def test_chat_session_still_sends_current_message_when_base_exceeds_budget() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = _mock_interaction("Still answered.")

    # Even with an unrealistically tiny budget (1 token), base + current message are still sent.
    session = ChatSession([_sample_record()], client=mock_client, max_context_tokens=1)
    result = session.send_message("Hello?")

    assert result.assistant_message == "Still answered."
    assert result.trimmed_this_turn == 0
    sent_steps = mock_client.interactions.create.call_args.kwargs["input"]
    assert sent_steps == [
        {"type": "user_input", "content": [{"type": "text", "text": "Hello?"}]}
    ]


@pytest.mark.parametrize("bad_output", [None, "", "   \n\t "])
def test_chat_session_raises_on_blank_output_without_corrupting_history(
    bad_output: str | None,
) -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = _mock_interaction(bad_output)
    session = ChatSession([_sample_record()], client=mock_client)

    with pytest.raises(ValueError, match="empty or missing text output"):
        session.send_message("What is CPI?")

    assert session.history == ()
    assert session.total_turns_completed == 0


def test_chat_session_uses_retry_wrapper_on_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Transient503(Exception):
        status_code = 503

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _Transient503("Service Unavailable"),
        _mock_interaction("Recovered answer"),
    ]
    monkeypatch.setattr(
        chat_module._create_interaction.retry,
        "sleep",
        lambda _: None,
    )

    session = ChatSession([_sample_record()], client=mock_client)
    result = session.send_message("Retry test")

    assert result.assistant_message == "Recovered answer"
    assert mock_client.interactions.create.call_count == 2


def test_chat_session_reset_clears_history_and_trimmed_count_but_keeps_session_usage() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _mock_interaction("A1", input_tokens=100, output_tokens=20),
        _mock_interaction("A2", input_tokens=150, output_tokens=30),
    ]
    session = ChatSession([_sample_record()], client=mock_client, max_context_tokens=1)

    session.send_message("Q1")
    session.send_message("Q2")
    assert session.total_trimmed_turns == 1
    assert session.session_usage.total_tokens == 300

    session.reset()

    assert session.history == ()
    assert session.total_trimmed_turns == 0
    assert len(session.records) == 1
    assert session.session_usage.total_tokens == 300
    assert isinstance(ConversationTurn("a", "b"), ConversationTurn)
    assert session.model == DEFAULT_MODEL


# ---------------------------------------------------------------------------
# CLI: parse_args, error validation, interactive loop, slash commands
# ---------------------------------------------------------------------------


def test_parse_args_defaults_and_overrides(tmp_path: Path) -> None:
    defaults = parse_args([])
    assert defaults.input_file is None
    assert defaults.date is None
    assert defaults.model is None
    assert defaults.max_context_tokens == DEFAULT_MAX_CONTEXT_TOKENS

    # resolve_default_input_file prefers latest dated output folder when present.
    old_day = tmp_path / "2026-12-09"
    new_day = tmp_path / "2026-12-10"
    old_day.mkdir()
    new_day.mkdir()
    (old_day / "resultados.jsonl").write_text("", encoding="utf-8")
    (new_day / "resultados.jsonl").write_text("", encoding="utf-8")
    assert resolve_default_input_file(output_root=tmp_path) == new_day / "resultados.jsonl"
    assert DEFAULT_INPUT_FILE == Path("output/resultados.jsonl")

    custom = parse_args(
        [
            "-i",
            "custom/news.jsonl",
            "-m",
            "gemini-3.5-flash-lite",
            "--max-context-tokens",
            "2048",
        ]
    )
    assert custom.input_file == Path("custom/news.jsonl")
    assert custom.model == "gemini-3.5-flash-lite"
    assert custom.max_context_tokens == 2048


def test_python_m_src_chat_help_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "src.chat", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--input-file" in completed.stdout
    assert "--model" in completed.stdout
    assert "--max-context-tokens" in completed.stdout


def test_main_fails_on_missing_jsonl_without_creating_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "nope.jsonl"
    mock_create_client = MagicMock()
    monkeypatch.setattr(chat_module, "create_client", mock_create_client)

    code = main(["--input-file", str(missing)])

    assert code != 0
    mock_create_client.assert_not_called()
    assert "does not exist" in capsys.readouterr().err


def test_main_fails_on_empty_jsonl_without_creating_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    mock_create_client = MagicMock()
    monkeypatch.setattr(chat_module, "create_client", mock_create_client)

    code = main(["--input-file", str(empty_file)])

    assert code != 0
    mock_create_client.assert_not_called()
    assert "No extracted news records found" in capsys.readouterr().err


def test_main_fails_on_invalid_jsonl_without_creating_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{broken json\n", encoding="utf-8")
    mock_create_client = MagicMock()
    monkeypatch.setattr(chat_module, "create_client", mock_create_client)

    code = main(["--input-file", str(bad_file)])

    assert code != 0
    mock_create_client.assert_not_called()
    assert "line 1" in capsys.readouterr().err


@pytest.mark.parametrize("bad_tokens", ["0", "-10"])
def test_main_fails_on_non_positive_max_context_tokens(
    bad_tokens: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jsonl_path = tmp_path / "resultados.jsonl"
    jsonl_path.write_text(_sample_record().model_dump_json() + "\n", encoding="utf-8")
    mock_create_client = MagicMock()
    monkeypatch.setattr(chat_module, "create_client", mock_create_client)

    code = main(
        ["--input-file", str(jsonl_path), "--max-context-tokens", bad_tokens]
    )

    assert code != 0
    mock_create_client.assert_not_called()
    assert "--max-context-tokens" in capsys.readouterr().err


def test_main_interactive_loop_handles_turns_slash_commands_and_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jsonl_path = tmp_path / "resultados.jsonl"
    jsonl_path.write_text(_sample_record().model_dump_json() + "\n", encoding="utf-8")

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        _mock_interaction("CPI rose to 3.4%.", input_tokens=250, output_tokens=30),
        _mock_interaction("Fresh turn after reset.", input_tokens=200, output_tokens=25),
    ]
    monkeypatch.setattr(chat_module, "get_default_model", lambda: "gemini-3.5-flash-lite")

    scripted_inputs = iter(
        [
            "   ",  # blank input should be ignored
            "/history",  # empty history
            "What happened to CPI?",
            "/history",  # 1 active turn
            "/reset",  # clears history
            "/history",  # empty again
            "Tell me again briefly.",
            "/exit",
        ]
    )

    code = main(
        ["--input-file", str(jsonl_path)],
        input_fn=lambda _prompt: next(scripted_inputs),
        client=mock_client,
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Conversation history is empty" in out
    assert "Assistant> CPI rose to 3.4%." in out
    assert "in=250, out=30, total=280" in out
    assert "Active Conversation History (1 turns" in out
    assert "Conversation history cleared." in out
    assert "Assistant> Fresh turn after reset." in out
    assert "=== MacroPulse Chat Summary ===" in out
    assert "Turns completed : 2" in out
    assert "Total tokens    : 505" in out
    assert mock_client.interactions.create.call_count == 2


def test_main_interactive_loop_handles_eof_and_per_turn_api_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jsonl_path = tmp_path / "resultados.jsonl"
    jsonl_path.write_text(_sample_record().model_dump_json() + "\n", encoding="utf-8")

    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = [
        RuntimeError("Simulated fatal error"),
        _mock_interaction("Second turn succeeded.", input_tokens=180, output_tokens=20),
    ]
    monkeypatch.setattr(chat_module, "get_default_model", lambda: "gemini-3.5-flash-lite")

    inputs = ["Trigger failure", "Follow up after error"]
    input_iter = iter(inputs)

    def scripted_input(_prompt: str) -> str:
        try:
            return next(input_iter)
        except StopIteration as exc:
            raise EOFError from exc

    code = main(
        ["--input-file", str(jsonl_path)],
        input_fn=scripted_input,
        client=mock_client,
    )

    assert code == 0
    captured = capsys.readouterr()
    assert "Simulated fatal error" in captured.err
    assert "Assistant> Second turn succeeded." in captured.out
    assert "Turns completed : 1" in captured.out

