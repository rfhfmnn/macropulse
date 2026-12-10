"""CLI entrypoint for batch economic news extraction into JSONL."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
import logging
from pathlib import Path
import sys
import time

from google import genai

from src.extractor import (
    DEFAULT_MODEL,
    aggregate_usage_metrics,
    create_client,
    extract_news_with_usage,
    get_default_model,
)
from src.schemas import EconomicNewsExtraction, ExtractionResult, UsageMetrics

DEFAULT_INPUT_DIR: Path = Path("data")
DEFAULT_OUTPUT_FILE: Path = Path("output/resultados.jsonl")

ExtractorFn = Callable[[str], tuple[EconomicNewsExtraction, UsageMetrics]]


@dataclass(frozen=True)
class BatchSummary:
    """Aggregated counts and usage metrics for a batch CLI run."""

    discovered: int
    succeeded: int
    failed: int
    usage: UsageMetrics


def discover_txt_files(input_dir: Path) -> list[Path]:
    """Return all ``.txt`` files in ``input_dir`` in deterministic sorted order."""
    return sorted(
        (
            entry
            for entry in input_dir.iterdir()
            if entry.is_file() and entry.suffix == ".txt"
        ),
        key=lambda path: path.name,
    )


def parse_article_metadata(raw_text: str) -> tuple[str | None, bool]:
    """Extract optional ``(source_url, is_partial)`` from an ingested ``.txt`` header.

    Ingested files produced by ``src.ingest`` begin with ``Key: Value`` header
    lines terminated by a ``---`` separator line. Plain ``.txt`` files without
    that header block safely return ``(None, False)``.
    """
    lines = raw_text.splitlines()
    separator_index: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == "---":
            separator_index = idx
            break

    if separator_index is None or separator_index == 0:
        return None, False

    source_url: str | None = None
    is_partial: bool = False

    for header_line in lines[:separator_index]:
        if ":" not in header_line:
            continue
        key, value = header_line.split(":", 1)
        norm_key = key.strip().lower()
        norm_val = value.strip()
        if norm_key == "url" and norm_val:
            source_url = norm_val
        elif norm_key == "access" and norm_val.lower() == "summary_only":
            is_partial = True

    return source_url, is_partial


def process_directory(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    *,
    extractor_fn: ExtractorFn | None = None,
    client: genai.Client | None = None,
    model: str = DEFAULT_MODEL,
) -> BatchSummary:
    """Batch-process ``.txt`` files from ``input_dir`` and write JSONL output.

    Each successfully extracted article is serialized as one UTF-8 JSON line
    matching ``ExtractionResult`` in ``output_file``. Per-file read or
    extraction errors are reported to stderr without halting the batch.

    Raises:
        FileNotFoundError: If ``input_dir`` does not exist or is not a directory.
    """
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    txt_files = discover_txt_files(input_dir)
    if not txt_files:
        return BatchSummary(
            discovered=0,
            succeeded=0,
            failed=0,
            usage=UsageMetrics(),
        )

    if extractor_fn is not None:
        active_extractor = extractor_fn
    else:
        active_client = client if client is not None else create_client()

        def active_extractor(raw_text: str) -> tuple[EconomicNewsExtraction, UsageMetrics]:
            return extract_news_with_usage(
                raw_text,
                client=active_client,
                model=model,
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_files = len(txt_files)
    succeeded = 0
    failed = 0
    usage_records: list[UsageMetrics] = []

    with output_file.open("w", encoding="utf-8") as handle:
        for index, file_path in enumerate(txt_files, start=1):
            print(
                f"[{index}/{total_files}] Processing {file_path.name} ({model})...",
                flush=True,
            )
            start_time = time.perf_counter()
            try:
                raw_text = file_path.read_text(encoding="utf-8")
                if not raw_text.strip():
                    raise ValueError("File is empty or contains only whitespace.")

                source_url, is_partial = parse_article_metadata(raw_text)
                extraction, usage = active_extractor(raw_text)
                record = ExtractionResult(
                    source_file=file_path.name,
                    extraction=extraction,
                    usage=usage,
                    source_url=source_url,
                    is_partial=is_partial,
                )
                handle.write(record.model_dump_json() + "\n")
                handle.flush()
                usage_records.append(usage)
                succeeded += 1
                elapsed = time.perf_counter() - start_time
                print(
                    f"[{index}/{total_files}] Done {file_path.name} in {elapsed:.2f}s "
                    f"({usage.total_tokens} tokens)",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                elapsed = time.perf_counter() - start_time
                print(
                    f"[{index}/{total_files}] Error processing {file_path.name} "
                    f"(after {elapsed:.2f}s): {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    return BatchSummary(
        discovered=len(txt_files),
        succeeded=succeeded,
        failed=failed,
        usage=aggregate_usage_metrics(usage_records),
    )


def format_summary(summary: BatchSummary) -> str:
    """Format a concise human-readable batch execution summary."""
    return "\n".join(
        [
            "=== MacroPulse Extraction Summary ===",
            f"Files discovered : {summary.discovered}",
            f"Succeeded        : {summary.succeeded}",
            f"Failed           : {summary.failed}",
            f"Input tokens     : {summary.usage.input_tokens}",
            f"Output tokens    : {summary.usage.output_tokens}",
            f"Total tokens     : {summary.usage.total_tokens}",
            f"Estimated cost   : ${summary.usage.estimated_cost_usd:.6f} USD",
        ]
    )


def get_daily_paths(
    run_date: date | None = None,
    *,
    data_root: Path = DEFAULT_INPUT_DIR,
    output_root: Path = Path("output"),
) -> tuple[Path, Path]:
    """Return ``(data/YYYY-MM-DD, output/YYYY-MM-DD/resultados.jsonl)``."""
    target_date = (run_date if run_date is not None else datetime.now().date()).isoformat()
    return data_root / target_date, output_root / target_date / "resultados.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for input directory, output JSONL path, date, and model."""
    parser = argparse.ArgumentParser(
        prog="macropulse",
        description="Extract structured economic news records from .txt files into JSONL.",
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing input .txt files "
            f"(default: {DEFAULT_INPUT_DIR}/YYYY-MM-DD)."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=Path,
        default=None,
        help="Path to output JSONL file (default: output/YYYY-MM-DD/resultados.jsonl).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target ISO date YYYY-MM-DD for daily input/output paths (default: today).",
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


def main(argv: list[str] | None = None) -> int:
    """Run the MacroPulse batch extraction CLI and return a process exit code."""
    _configure_logging()
    args = parse_args(argv)

    try:
        run_date = date.fromisoformat(args.date.strip()) if args.date is not None else None
    except ValueError as exc:
        print(f"Error: Invalid --date value: {exc}", file=sys.stderr)
        return 1

    daily_input_dir, daily_output_file = get_daily_paths(run_date=run_date)
    resolved_input_dir = args.input_dir if args.input_dir is not None else daily_input_dir
    resolved_output_file = (
        args.output_file if args.output_file is not None else daily_output_file
    )
    resolved_model = args.model if args.model is not None else get_default_model()

    try:
        summary = process_directory(
            input_dir=resolved_input_dir,
            output_file=resolved_output_file,
            model=resolved_model,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if summary.discovered == 0:
        print(f"No .txt files found in {resolved_input_dir}.")

    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
