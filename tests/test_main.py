from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from src import main as main_module
from src.main import (
    BatchSummary,
    discover_txt_files,
    get_daily_paths,
    main,
    parse_article_metadata,
    process_directory,
)
from src.schemas import (
    EconomicIndicator,
    EconomicNewsExtraction,
    ExtractionResult,
    UsageMetrics,
)


def _sample_extraction(headline: str) -> EconomicNewsExtraction:
    return EconomicNewsExtraction(
        headline=headline,
        publication_date="2025-05-14",
        entities=["Federal Reserve"],
        indicators=[
            EconomicIndicator(
                name="CPI",
                value="2.9%",
                unit="%",
                period="April 2025",
            )
        ],
        sentiment="neutral",
        summary=f"Summary for {headline}.",
    )


def test_discover_txt_files_returns_sorted_txt_files_only(tmp_path: Path) -> None:
    (tmp_path / "02_second.txt").write_text("second", encoding="utf-8")
    (tmp_path / "01_first.txt").write_text("first", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme", encoding="utf-8")
    (tmp_path / "subdir.txt").mkdir()

    discovered = discover_txt_files(tmp_path)

    assert [path.name for path in discovered] == ["01_first.txt", "02_second.txt"]


def test_process_directory_writes_valid_jsonl_and_ignores_non_txt(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "02_rate.txt").write_text("Rate held at 5.25%.", encoding="utf-8")
    (input_dir / "01_cpi.txt").write_text("CPI rose 2.9% in April.", encoding="utf-8")
    (input_dir / ".gitkeep").write_text("", encoding="utf-8")
    (input_dir / "README.md").write_text("Ignore me", encoding="utf-8")

    output_file = tmp_path / "nested_output" / "resultados.jsonl"

    def fake_extractor(raw_text: str) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        if "CPI" in raw_text:
            return (
                _sample_extraction("CPI Rose 2.9%"),
                UsageMetrics(
                    input_tokens=100,
                    output_tokens=40,
                    total_tokens=140,
                    estimated_cost_usd=0.000039,
                ),
            )
        return (
            _sample_extraction("Rate Held at 5.25%"),
            UsageMetrics(
                input_tokens=200,
                output_tokens=60,
                total_tokens=260,
                estimated_cost_usd=0.000066,
            ),
        )

    summary = process_directory(
        input_dir=input_dir,
        output_file=output_file,
        extractor_fn=fake_extractor,
    )

    assert isinstance(summary, BatchSummary)
    assert summary.discovered == 2
    assert summary.succeeded == 2
    assert summary.failed == 0
    assert summary.usage.input_tokens == 300
    assert summary.usage.output_tokens == 100
    assert summary.usage.total_tokens == 400
    assert summary.usage.estimated_cost_usd == pytest.approx(0.000105)

    assert output_file.exists()
    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    records = [ExtractionResult.model_validate_json(line) for line in lines]
    assert [record.source_file for record in records] == ["01_cpi.txt", "02_rate.txt"]
    assert records[0].extraction.headline == "CPI Rose 2.9%"
    assert records[1].extraction.headline == "Rate Held at 5.25%"

    # Verify each line is also raw valid JSON with expected top-level keys.
    parsed_first = json.loads(lines[0])
    assert set(parsed_first.keys()) == {
        "source_file",
        "extraction",
        "usage",
        "source_url",
        "is_partial",
    }


def test_process_directory_isolates_per_file_errors_and_continues_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "01_valid.txt").write_text("Valid inflation report.", encoding="utf-8")
    (input_dir / "02_extractor_boom.txt").write_text(
        "Trigger extractor error.", encoding="utf-8"
    )
    (input_dir / "03_empty.txt").write_text("   \n\t ", encoding="utf-8")
    (input_dir / "04_bad_encoding.txt").write_bytes(b"\xff\xfe\xfa\xfb")
    (input_dir / "05_valid_after.txt").write_text(
        "GDP expanded 1.8% in Q1.", encoding="utf-8"
    )

    output_file = tmp_path / "output" / "resultados.jsonl"

    def fake_extractor(raw_text: str) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        if "Trigger extractor error" in raw_text:
            raise RuntimeError("Simulated API failure")
        return (
            _sample_extraction(f"Headline: {raw_text[:12]}"),
            UsageMetrics(
                input_tokens=150,
                output_tokens=50,
                total_tokens=200,
                estimated_cost_usd=0.0000525,
            ),
        )

    summary = process_directory(
        input_dir=input_dir,
        output_file=output_file,
        extractor_fn=fake_extractor,
    )

    assert summary.discovered == 5
    assert summary.succeeded == 2
    assert summary.failed == 3
    assert summary.usage.input_tokens == 300
    assert summary.usage.output_tokens == 100
    assert summary.usage.total_tokens == 400
    assert summary.usage.estimated_cost_usd == pytest.approx(0.000105)

    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [ExtractionResult.model_validate_json(line) for line in lines]
    assert [record.source_file for record in records] == [
        "01_valid.txt",
        "05_valid_after.txt",
    ]

    stderr = capsys.readouterr().err
    assert "02_extractor_boom.txt" in stderr
    assert "03_empty.txt" in stderr
    assert "04_bad_encoding.txt" in stderr


def test_main_exits_cleanly_on_empty_input_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()
    (empty_dir / ".gitkeep").write_text("", encoding="utf-8")
    output_file = tmp_path / "output" / "resultados.jsonl"

    mock_create_client = MagicMock()
    monkeypatch.setattr(main_module, "create_client", mock_create_client)

    exit_code = main(
        ["--input-dir", str(empty_dir), "--output-file", str(output_file)]
    )

    assert exit_code == 0
    mock_create_client.assert_not_called()
    captured = capsys.readouterr()
    assert "No .txt files found" in captured.out
    assert "Files discovered : 0" in captured.out


def test_main_fails_with_clear_error_on_missing_input_directory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_dir = tmp_path / "does_not_exist"
    output_file = tmp_path / "output" / "resultados.jsonl"

    exit_code = main(
        ["--input-dir", str(missing_dir), "--output-file", str(output_file)]
    )

    assert exit_code != 0
    captured = capsys.readouterr()
    assert "does not exist" in captured.err
    assert str(missing_dir) in captured.err


def test_main_prints_summary_with_counts_tokens_and_usd_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "01_ok.txt").write_text("Inflation eased to 2.7%.", encoding="utf-8")
    (input_dir / "02_fail.txt").write_text("Boom", encoding="utf-8")
    output_file = tmp_path / "output" / "resultados.jsonl"

    mock_client = MagicMock()
    monkeypatch.setattr(main_module, "create_client", MagicMock(return_value=mock_client))

    def fake_extract_news_with_usage(
        raw_text: str,
        client: object = None,
        model: str = "",
    ) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        if raw_text == "Boom":
            raise ValueError("Malformed article")
        return (
            _sample_extraction("Inflation Eased to 2.7%"),
            UsageMetrics(
                input_tokens=1_000,
                output_tokens=250,
                total_tokens=1_250,
                estimated_cost_usd=0.0003,
            ),
        )

    monkeypatch.setattr(
        main_module, "extract_news_with_usage", fake_extract_news_with_usage
    )

    exit_code = main(
        ["--input-dir", str(input_dir), "--output-file", str(output_file)]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Files discovered : 2" in captured.out
    assert "Succeeded        : 1" in captured.out
    assert "Failed           : 1" in captured.out
    assert "Input tokens     : 1000" in captured.out
    assert "Output tokens    : 250" in captured.out
    assert "Total tokens     : 1250" in captured.out
    assert "$0.000300 USD" in captured.out
    assert "02_fail.txt" in captured.err


def test_python_m_src_main_help_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "src.main", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--input-dir" in completed.stdout
    assert "--output-file" in completed.stdout


def test_main_uses_gemini_model_from_env_and_allows_cli_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "01_ok.txt").write_text("Inflation eased to 2.7%.", encoding="utf-8")
    output_file = tmp_path / "output" / "resultados.jsonl"

    seen_models: list[str] = []

    def fake_extract(
        raw_text: str,
        client: object = None,
        model: str = "",
    ) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        seen_models.append(model)
        return _sample_extraction("Inflation"), UsageMetrics()

    monkeypatch.setattr(main_module, "create_client", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(main_module, "extract_news_with_usage", fake_extract)
    monkeypatch.setattr(main_module, "get_default_model", lambda: "gemini-3.5-flash-lite")

    assert main(["--input-dir", str(input_dir), "--output-file", str(output_file)]) == 0
    assert main(
        [
            "--input-dir",
            str(input_dir),
            "--output-file",
            str(output_file),
            "--model",
            "gemini-3.8-flash",
        ]
    ) == 0

    assert seen_models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_process_directory_prints_live_progress_per_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "01_a.txt").write_text("CPI rose 3.1%.", encoding="utf-8")
    (input_dir / "02_b.txt").write_text("GDP grew 2.0%.", encoding="utf-8")
    output_file = tmp_path / "output" / "resultados.jsonl"

    def fake_extractor(raw_text: str) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        return _sample_extraction("Headline"), UsageMetrics(total_tokens=123)

    process_directory(
        input_dir=input_dir,
        output_file=output_file,
        extractor_fn=fake_extractor,
        model="gemini-3.5-flash-lite",
    )

    out = capsys.readouterr().out
    assert "[1/2] Processing 01_a.txt (gemini-3.5-flash-lite)..." in out
    assert "[1/2] Done 01_a.txt in " in out
    assert "(123 tokens)" in out
    assert "[2/2] Processing 02_b.txt (gemini-3.5-flash-lite)..." in out
    assert "[2/2] Done 02_b.txt in " in out


def test_parse_article_metadata_extracts_url_and_partial_flag() -> None:
    ingested_partial = (
        "Source: La Voz\n"
        "Date: 2026-12-10\n"
        "URL: https://lavoz.example.com/economia/nota\n"
        "Access: summary_only\n"
        "---\n"
        "Titular de prueba\n\nResumen público."
    )
    ingested_full = (
        "Source: Cadena 3\n"
        "URL: https://cadena3.example.com/economia/nota\n"
        "Access: full\n"
        "---\n"
        "Cuerpo completo."
    )
    plain_fixture = "Headline: CPI rose 3.2%\nBody text without header."

    assert parse_article_metadata(ingested_partial) == (
        "https://lavoz.example.com/economia/nota",
        True,
    )
    assert parse_article_metadata(ingested_full) == (
        "https://cadena3.example.com/economia/nota",
        False,
    )
    assert parse_article_metadata(plain_fixture) == (None, False)


def test_process_directory_propagates_source_url_and_is_partial_to_jsonl(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "01_ingested.txt").write_text(
        "Source: La Voz\nURL: https://lavoz.example.com/nota\nAccess: summary_only\n---\nCPI rose 2.8%.",
        encoding="utf-8",
    )
    (input_dir / "02_plain.txt").write_text("GDP grew 2.1%.", encoding="utf-8")
    output_file = tmp_path / "output" / "resultados.jsonl"

    def fake_extractor(_raw_text: str) -> tuple[EconomicNewsExtraction, UsageMetrics]:
        return _sample_extraction("Headline"), UsageMetrics(total_tokens=100)

    process_directory(
        input_dir=input_dir,
        output_file=output_file,
        extractor_fn=fake_extractor,
    )

    records = [
        ExtractionResult.model_validate_json(line)
        for line in output_file.read_text(encoding="utf-8").splitlines()
    ]
    assert records[0].source_url == "https://lavoz.example.com/nota"
    assert records[0].is_partial is True
    assert records[1].source_url is None
    assert records[1].is_partial is False


def test_get_daily_paths_partitions_data_and_output_by_iso_date() -> None:
    in_dir, out_file = get_daily_paths(date(2026, 12, 10))
    assert in_dir == Path("data/2026-12-10")
    assert out_file == Path("output/2026-12-10/resultados.jsonl")
