"""Offline unit tests for the daily pipeline, executive digest, and Telegram delivery."""

from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from src import daily as daily_module
from src.daily import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    format_daily_digest,
    generate_executive_synthesis,
    main,
    parse_args,
    send_telegram_message,
    split_telegram_message,
)
from src.ingest import IngestSummary
from src.schemas import (
    EconomicIndicator,
    EconomicNewsExtraction,
    ExtractionResult,
    UsageMetrics,
)


def _sample_record(
    source_file: str = "2026-12-10_inflacion.txt",
    headline: str = "La inflación en Córdoba bajó al 2,8%",
    source_url: str | None = "https://lavoz.example.com/inflacion",
    is_partial: bool = False,
) -> ExtractionResult:
    return ExtractionResult(
        source_file=source_file,
        extraction=EconomicNewsExtraction(
            headline=headline,
            publication_date="2026-12-10",
            entities=["INDEC", "BCRA"],
            indicators=[
                EconomicIndicator(name="IPC", value="2,8%", unit="%", period="noviembre")
            ],
            sentiment="mixed",
            summary="El índice de precios mostró una leve desaceleración mensual.",
        ),
        usage=UsageMetrics(input_tokens=300, output_tokens=100, total_tokens=400),
        source_url=source_url,
        is_partial=is_partial,
    )


# ---------------------------------------------------------------------------
# generate_executive_synthesis & format_daily_digest
# ---------------------------------------------------------------------------


def test_generate_executive_synthesis_returns_fallback_on_empty_records() -> None:
    mock_client = MagicMock()
    text = generate_executive_synthesis([], client=mock_client)

    assert "No se encontraron noticias" in text
    mock_client.interactions.create.assert_not_called()


def test_generate_executive_synthesis_calls_gemini_and_returns_text() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="  Síntesis: inflación en baja en Argentina y Córdoba.  "
    )

    result = generate_executive_synthesis(
        [_sample_record()],
        client=mock_client,
        model="gemini-3.5-flash-lite",
    )

    assert result == "Síntesis: inflación en baja en Argentina y Córdoba."
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert "La inflación en Córdoba bajó al 2,8%" in call_kwargs["system_instruction"]


def test_format_daily_digest_includes_synthesis_summaries_links_and_partial_tag() -> None:
    rec_full = _sample_record(is_partial=False)
    rec_partial = _sample_record(
        source_file="2026-12-10_recaudacion.txt",
        headline="Recaudación provincial cayó en noviembre",
        source_url="https://paywall.example.com/recaudacion",
        is_partial=True,
    )

    digest = format_daily_digest(
        [rec_full, rec_partial],
        "Panorama estable con desaceleración inflacionaria.",
        run_date=date(2026, 12, 10),
    )

    assert "2026-12-10" in digest
    assert "Noticias analizadas: 2" in digest
    assert "## Síntesis del día" in digest
    assert "Panorama estable con desaceleración inflacionaria." in digest
    assert "## Resumen por noticia" in digest
    assert "https://lavoz.example.com/inflacion" in digest
    assert "[SOLO RESUMEN / PAYWALL]" in digest
    assert "https://paywall.example.com/recaudacion" in digest
    assert "IPC: 2,8% (noviembre)" in digest


# ---------------------------------------------------------------------------
# split_telegram_message & send_telegram_message
# ---------------------------------------------------------------------------


def test_split_telegram_message_keeps_short_and_splits_long_cleanly() -> None:
    assert split_telegram_message("   ") == []
    assert split_telegram_message("Hola Telegram") == ["Hola Telegram"]

    long_text = "\n\n".join(f"Párrafo {i}: " + ("a" * 300) for i in range(25))
    assert len(long_text) > TELEGRAM_MAX_MESSAGE_LENGTH

    chunks = split_telegram_message(long_text, max_length=1000)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
    assert "Párrafo 0:" in chunks[0]
    assert "Párrafo 24:" in chunks[-1]


def test_send_telegram_message_posts_chunks_and_reads_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-bot-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456789")
    monkeypatch.setattr(daily_module, "load_dotenv", MagicMock(return_value=False))

    ok_resp = MagicMock()
    ok_resp.raise_for_status.return_value = None
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = ok_resp

    long_msg = ("Línea de resumen económico.\n" * 250).strip()
    sent_count = send_telegram_message(long_msg, client=mock_http)

    assert sent_count >= 2
    assert mock_http.post.call_count == sent_count
    first_call = mock_http.post.call_args_list[0]
    assert first_call.args[0] == "https://api.telegram.org/bottest-bot-token/sendMessage"
    assert first_call.kwargs["json"]["chat_id"] == "123456789"
    assert len(first_call.kwargs["json"]["text"]) <= TELEGRAM_MAX_MESSAGE_LENGTH


def test_send_telegram_message_raises_when_credentials_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(daily_module, "load_dotenv", MagicMock(return_value=False))

    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        send_telegram_message("Hello")


def test_send_telegram_message_propagates_http_errors() -> None:
    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "HTTP 401",
        request=httpx.Request("POST", "https://api.telegram.org"),
        response=httpx.Response(401),
    )
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = bad_resp

    with pytest.raises(httpx.HTTPStatusError):
        send_telegram_message(
            "Hello",
            bot_token="bad-token",
            chat_id="123",
            client=mock_http,
        )


# ---------------------------------------------------------------------------
# CLI: parse_args, --help, end-to-end main()
# ---------------------------------------------------------------------------


def test_parse_args_and_help_command() -> None:
    args = parse_args(
        ["--date", "2026-12-10", "--max-articles", "8", "--hours", "12", "--no-telegram"]
    )
    assert args.date == "2026-12-10"
    assert args.max_articles == 8
    assert args.hours == 12
    assert args.no_telegram is True
    assert args.skip_ingest is False

    completed = subprocess.run(
        [sys.executable, "-m", "src.daily", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--date" in completed.stdout
    assert "--no-telegram" in completed.stdout
    assert "--skip-ingest" in completed.stdout


def test_main_orchestrates_ingest_extract_digest_and_telegram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = tmp_path / "data"
    output_root = tmp_path / "output"
    target_date = "2026-12-10"

    def fake_run_ingest(output_dir: Path, **_kwargs: object) -> IngestSummary:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "2026-12-10_ipc.txt").write_text(
            "Source: La Voz\nDate: 2026-12-10\nURL: https://lavoz.example.com/ipc\n"
            "Access: full\n---\nLa inflación en Córdoba bajó al 2,8%.",
            encoding="utf-8",
        )
        return IngestSummary(1, 1, 1, 1, 1, 1, 0, 1, 0)

    extraction_payload = json.dumps(
        {
            "headline": "La inflación en Córdoba bajó al 2,8%",
            "publication_date": "2026-12-10",
            "entities": ["INE"],
            "indicators": [{"name": "IPC", "value": "2,8%", "unit": "%", "period": "nov"}],
            "sentiment": "mixed",
            "summary": "El IPC de Córdoba desaceleró al 2,8%.",
        }
    )
    mock_gemini = MagicMock()
    mock_gemini.interactions.create.side_effect = [
        SimpleNamespace(
            output_text=extraction_payload,
            usage=SimpleNamespace(total_input_tokens=200, total_output_tokens=80, total_tokens=280),
        ),
        SimpleNamespace(
            output_text="Síntesis ejecutiva: baja de inflación en Córdoba y Argentina.",
            usage=SimpleNamespace(total_input_tokens=150, total_output_tokens=50, total_tokens=200),
        ),
    ]

    ok_tg = MagicMock()
    ok_tg.raise_for_status.return_value = None
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = ok_tg

    monkeypatch.setattr(daily_module, "run_ingest", fake_run_ingest)
    monkeypatch.setattr(daily_module, "get_default_model", lambda: "gemini-3.5-flash-lite")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token-123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    monkeypatch.setattr(daily_module, "load_dotenv", MagicMock(return_value=False))

    code = main(
        ["--date", target_date],
        gemini_client=mock_gemini,
        http_client=mock_http,
        data_root=data_root,
        output_root=output_root,
    )

    assert code == 0
    digest_path = output_root / target_date / "resumen.md"
    assert digest_path.exists()
    digest_content = digest_path.read_text(encoding="utf-8")
    assert "Síntesis ejecutiva: baja de inflación en Córdoba y Argentina." in digest_content
    assert "https://lavoz.example.com/ipc" in digest_content
    assert mock_http.post.call_count == 1
    assert "Telegram digest sent" in capsys.readouterr().out


def test_main_succeeds_and_warns_when_telegram_unconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = tmp_path / "data"
    output_root = tmp_path / "output"
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(daily_module, "load_dotenv", MagicMock(return_value=False))
    monkeypatch.setattr(daily_module, "get_default_model", lambda: "gemini-3.5-flash-lite")

    code = main(
        ["--date", "2026-12-10", "--skip-ingest"],
        gemini_client=MagicMock(),
        data_root=data_root,
        output_root=output_root,
    )

    assert code == 0
    assert (output_root / "2026-12-10" / "resumen.md").exists()
    assert "Skipping Telegram delivery" in capsys.readouterr().err
