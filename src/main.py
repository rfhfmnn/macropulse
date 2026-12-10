"""CLI entrypoint for batch economic news extraction into JSONL."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import sys

from google import genai

from src.extractor import (
    DEFAULT_MODEL,
    aggregate_usage_metrics,
    create_client,
    extract_news_with_usage,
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

    succeeded = 0
    failed = 0
    usage_records: list[UsageMetrics] = []

    with output_file.open("w", encoding="utf-8") as handle:
        for file_path in txt_files:
            try:
                raw_text = file_path.read_text(encoding="utf-8")
                if not raw_text.strip():
                    raise ValueError("File is empty or contains only whitespace.")

                extraction, usage = active_extractor(raw_text)
                record = ExtractionResult(
                    source_file=file_path.name,
                    extraction=extraction,
                    usage=usage,
                )
                handle.write(record.model_dump_json() + "\n")
                usage_records.append(usage)
                succeeded += 1
            except Exception as exc:
                failed += 1
                print(
                    f"Error processing {file_path.name}: {exc}",
                    file=sys.stderr,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for input directory, output JSONL path, and model."""
    parser = argparse.ArgumentParser(
        prog="macropulse",
        description="Extract structured economic news records from .txt files into JSONL.",
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing input .txt files (default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Path to output JSONL file (default: {DEFAULT_OUTPUT_FILE}).",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model identifier (default: {DEFAULT_MODEL}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the MacroPulse batch extraction CLI and return a process exit code."""
    args = parse_args(argv)

    try:
        summary = process_directory(
            input_dir=args.input_dir,
            output_file=args.output_file,
            model=args.model,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if summary.discovered == 0:
        print(f"No .txt files found in {args.input_dir}.")

    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
