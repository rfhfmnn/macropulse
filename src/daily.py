"""Daily macroeconomic news pipeline: ingest, extract, executive digest, and Telegram delivery."""

import argparse
from datetime import date, datetime
import logging
import os
from pathlib import Path
import re
import sys

from dotenv import load_dotenv
from fpdf import FPDF
from google import genai
import httpx

from src.chat import build_chat_system_instruction, load_extraction_results
from src.extractor import (
    DEFAULT_MODEL,
    _create_interaction,
    create_client,
    get_default_model,
)
from src.ingest import (
    DEFAULT_INGEST_HOURS,
    DEFAULT_MAX_ARTICLES,
    format_ingest_summary,
    run_ingest,
)
from src.main import format_summary, get_daily_paths, process_directory
from src.schemas import ExtractionResult

TELEGRAM_BOT_TOKEN_ENV_VAR: str = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID_ENV_VAR: str = "TELEGRAM_CHAT_ID"
TELEGRAM_MAX_MESSAGE_LENGTH: int = 4096
DEFAULT_TELEGRAM_TIMEOUT_SECONDS: float = 15.0
DEFAULT_TELEGRAM_UPLOAD_TIMEOUT_SECONDS: float = 30.0

_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
_MD_BULLET_RE = re.compile(r"^(\s*)\*\s+")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)")
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_PDF_CHAR_REPLACEMENTS: dict[str, str] = {
    "\u2014": "-",  # em dash
    "\u2013": "-",  # en dash
    "\u2018": "'",  # left single quote
    "\u2019": "'",  # right single quote
    "\u201c": '"',  # left double quote
    "\u201d": '"',  # right double quote
    "\u2022": "-",  # bullet
    "\u2026": "...",  # ellipsis
    "\u00a0": " ",  # non-breaking space
}

SYNTHESIS_PROMPT: str = (
    "Generá una síntesis macroeconómica breve y ejecutiva en español basada "
    "estrictamente en las noticias cargadas. Organizala en:\n"
    "1. Panorama general del día (2-3 oraciones).\n"
    "2. Claves de Argentina (viñetas cortas con datos concretos si los hay).\n"
    "3. Claves de Córdoba (viñetas cortas con datos concretos si los hay; si no hay "
    "noticias específicas de Córdoba hoy, indicalo brevemente).\n"
    "No inventes cifras ni hechos fuera de los registros provistos."
)


def generate_executive_synthesis(
    records: list[ExtractionResult],
    *,
    client: genai.Client | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate a concise Spanish macroeconomic synthesis across today's records."""
    if not records:
        return "No se encontraron noticias macroeconómicas relevantes para sintetizar hoy."

    active_client = client if client is not None else create_client()
    system_instruction = build_chat_system_instruction(records)
    interaction = _create_interaction(
        active_client,
        model=model,
        system_instruction=system_instruction,
        input=SYNTHESIS_PROMPT,
    )

    output_text = interaction.output_text
    if output_text is None or not output_text.strip():
        raise ValueError("Gemini API interaction returned empty synthesis output.")

    return output_text.strip()


def format_daily_digest(
    records: list[ExtractionResult],
    synthesis: str,
    *,
    run_date: date,
) -> str:
    """Format a Markdown daily briefing with overall synthesis and per-article summaries."""
    lines: list[str] = [
        f"# MacroPulse — Resumen Económico Diario ({run_date.isoformat()})",
        f"Noticias analizadas: {len(records)}",
        "",
        "## Síntesis del día",
        synthesis.strip(),
        "",
        "## Resumen por noticia",
    ]

    if not records:
        lines.append("_No se procesaron noticias para esta fecha._")
        return "\n".join(lines) + "\n"

    for index, record in enumerate(records, start=1):
        ext = record.extraction
        pub_date = ext.publication_date or "sin fecha"
        partial_tag = " [SOLO RESUMEN / PAYWALL]" if record.is_partial else ""
        lines.append(f"### {index}. {ext.headline}{partial_tag}")
        lines.append(f"- Fecha: {pub_date} | Sentimiento: {ext.sentiment}")
        lines.append(f"- Resumen: {ext.summary}")

        if ext.indicators:
            indicator_strs = [
                f"{ind.name}: {ind.value}"
                + (f" ({ind.period})" if ind.period else "")
                for ind in ext.indicators[:4]
            ]
            lines.append(f"- Indicadores: {'; '.join(indicator_strs)}")

        if record.source_url:
            lines.append(f"- Link: {record.source_url}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_telegram_synthesis(
    synthesis: str,
    *,
    run_date: date,
    article_count: int,
) -> str:
    """Format a concise, link-free plain-text executive synthesis message for Telegram."""
    # Replace markdown links [label](url) with just label, remove bare URLs, and strip raw markdown syntax.
    no_md_links = _MARKDOWN_LINK_RE.sub(r"\1", synthesis)
    cleaned_lines: list[str] = []
    for line in no_md_links.strip().splitlines():
        line = _URL_RE.sub("", line)
        line = _MD_HEADING_RE.sub(r"\1", line)
        line = _MD_BULLET_RE.sub(r"\1- ", line)
        line = _MD_BOLD_RE.sub(r"\1", line)
        line = _MD_ITALIC_RE.sub(r"\1", line)
        cleaned_lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())

    cleaned_synthesis = "\n".join(cleaned_lines).strip()
    return (
        f"MacroPulse — Síntesis Económica ({run_date.isoformat()})\n"
        f"Noticias analizadas: {article_count}\n\n"
        f"{cleaned_synthesis}\n\n"
        "Detalle completo con links en el PDF adjunto."
    )


def _pdf_safe_text(text: str) -> str:
    """Normalize text to Latin-1 for standard PDF fonts while preserving Spanish accents."""
    normalized = text
    for src_char, replacement in _PDF_CHAR_REPLACEMENTS.items():
        normalized = normalized.replace(src_char, replacement)
    return normalized.encode("latin-1", errors="ignore").decode("latin-1")


def _markdown_to_fpdf(text: str) -> str:
    """Convert standard Markdown bold/italic/bullets/headings to fpdf2 markdown syntax.

    ``fpdf2`` renders ``**bold**`` as bold and ``__italic__`` as italic when
    ``markdown=True`` is enabled on ``multi_cell``.
    """
    safe = _pdf_safe_text(text)
    converted_lines: list[str] = []
    for line in safe.splitlines():
        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            converted_lines.append(f"**{heading_match.group(1)}**")
            continue
        line = _MD_BULLET_RE.sub(r"\1- ", line)
        line = _MD_ITALIC_RE.sub(r"__\1__", line)
        converted_lines.append(line)
    return "\n".join(converted_lines)


def generate_daily_pdf(
    records: list[ExtractionResult],
    synthesis: str,
    *,
    run_date: date,
    output_path: Path,
) -> Path:
    """Render the daily macroeconomic briefing and per-article summaries to a PDF file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _write_block(height: float, text: str, *, markdown: bool = False) -> None:
        pdf.set_x(pdf.l_margin)
        rendered = _markdown_to_fpdf(text) if markdown else _pdf_safe_text(text)
        pdf.multi_cell(
            pdf.epw,
            height,
            rendered,
            markdown=markdown,
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Header
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.set_text_color(20, 40, 80)
    _write_block(8, f"MacroPulse - Resumen Económico Diario ({run_date.isoformat()})")
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(90, 90, 90)
    _write_block(6, f"Argentina y Córdoba | Noticias analizadas: {len(records)}")
    pdf.ln(4)

    # Executive synthesis (rendered with real bold/italic Markdown formatting)
    pdf.set_font("Helvetica", style="B", size=13)
    pdf.set_text_color(20, 40, 80)
    _write_block(7, "Síntesis del día")
    pdf.ln(1)
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(30, 30, 30)
    _write_block(5.5, synthesis.strip(), markdown=True)
    pdf.ln(5)

    # Per-article summaries
    pdf.set_font("Helvetica", style="B", size=13)
    pdf.set_text_color(20, 40, 80)
    _write_block(7, "Resumen por noticia")
    pdf.ln(2)

    if not records:
        pdf.set_font("Helvetica", style="I", size=10)
        pdf.set_text_color(90, 90, 90)
        _write_block(5.5, "No se procesaron noticias para esta fecha.")
    else:
        for index, record in enumerate(records, start=1):
            ext = record.extraction
            pub_date = ext.publication_date or "sin fecha"
            partial_tag = " [SOLO RESUMEN / PAYWALL]" if record.is_partial else ""

            pdf.set_font("Helvetica", style="B", size=11)
            pdf.set_text_color(15, 15, 15)
            _write_block(6, f"{index}. {ext.headline}{partial_tag}")

            pdf.set_font("Helvetica", style="I", size=9)
            pdf.set_text_color(95, 95, 95)
            _write_block(5, f"Fecha: {pub_date} | Sentimiento: {ext.sentiment}")

            pdf.set_font("Helvetica", size=10)
            pdf.set_text_color(30, 30, 30)
            _write_block(5.5, ext.summary, markdown=True)

            if ext.indicators:
                indicator_strs = [
                    f"{ind.name}: {ind.value}"
                    + (f" ({ind.period})" if ind.period else "")
                    for ind in ext.indicators[:4]
                ]
                pdf.set_font("Helvetica", size=9)
                pdf.set_text_color(55, 55, 55)
                _write_block(5, f"Indicadores: {'; '.join(indicator_strs)}")

            if record.source_url:
                pdf.set_x(pdf.l_margin)
                pdf.set_font("Helvetica", style="U", size=9)
                pdf.set_text_color(20, 90, 180)
                pdf.write(5.5, _pdf_safe_text("Abrir noticia original"), link=record.source_url)
                pdf.ln(6)

            pdf.ln(3)

    pdf.output(str(output_path))
    return output_path


def split_telegram_message(
    text: str,
    *,
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Split ``text`` into chunks of at most ``max_length`` characters."""
    if max_length <= 0:
        raise ValueError("max_length must be a positive integer.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_length:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned

    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = window.rfind("\n\n")
        if split_at <= 0:
            split_at = window.rfind("\n")
        if split_at <= 0:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = max_length

        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


def _resolve_telegram_credentials(
    bot_token: str | None = None,
    chat_id: str | None = None,
) -> tuple[str, str]:
    """Resolve Telegram bot token and chat ID from explicit args or environment."""
    if bot_token is None or chat_id is None:
        load_dotenv()

    resolved_token = (
        bot_token if bot_token is not None else os.getenv(TELEGRAM_BOT_TOKEN_ENV_VAR, "")
    ).strip()
    resolved_chat_id = (
        chat_id if chat_id is not None else os.getenv(TELEGRAM_CHAT_ID_ENV_VAR, "")
    ).strip()

    if not resolved_token or not resolved_chat_id:
        raise ValueError(
            f"Missing {TELEGRAM_BOT_TOKEN_ENV_VAR} or {TELEGRAM_CHAT_ID_ENV_VAR}."
        )
    return resolved_token, resolved_chat_id


def send_telegram_message(
    text: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TELEGRAM_TIMEOUT_SECONDS,
) -> int:
    """Send ``text`` to Telegram, splitting automatically at 4096-character chunks."""
    resolved_token, resolved_chat_id = _resolve_telegram_credentials(
        bot_token=bot_token,
        chat_id=chat_id,
    )
    chunks = split_telegram_message(text, max_length=TELEGRAM_MAX_MESSAGE_LENGTH)
    if not chunks:
        return 0

    endpoint = f"https://api.telegram.org/bot{resolved_token}/sendMessage"
    owns_client = client is None
    active_client = client if client is not None else httpx.Client(timeout=timeout)

    try:
        for chunk in chunks:
            response = active_client.post(
                endpoint,
                json={
                    "chat_id": resolved_chat_id,
                    "text": chunk,
                    "disable_web_page_preview": True,
                },
                timeout=timeout,
            )
            response.raise_for_status()
    finally:
        if owns_client:
            active_client.close()

    return len(chunks)


def send_telegram_document(
    file_path: Path,
    *,
    caption: str = "",
    bot_token: str | None = None,
    chat_id: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TELEGRAM_UPLOAD_TIMEOUT_SECONDS,
) -> None:
    """Upload a PDF document to Telegram via the ``sendDocument`` API."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Telegram document does not exist: {file_path}")

    resolved_token, resolved_chat_id = _resolve_telegram_credentials(
        bot_token=bot_token,
        chat_id=chat_id,
    )
    endpoint = f"https://api.telegram.org/bot{resolved_token}/sendDocument"
    owns_client = client is None
    active_client = client if client is not None else httpx.Client(timeout=timeout)

    try:
        payload_bytes = file_path.read_bytes()
        form_data: dict[str, str] = {"chat_id": resolved_chat_id}
        if caption.strip():
            form_data["caption"] = caption.strip()[:1024]

        response = active_client.post(
            endpoint,
            data=form_data,
            files={"document": (file_path.name, payload_bytes, "application/pdf")},
            timeout=timeout,
        )
        response.raise_for_status()
    finally:
        if owns_client:
            active_client.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the daily automated MacroPulse pipeline."""
    parser = argparse.ArgumentParser(
        prog="macropulse-daily",
        description=(
            "Run daily Argentina & Córdoba macro news ingestion, Gemini extraction, "
            "executive digest generation, and optional Telegram delivery."
        ),
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target ISO date YYYY-MM-DD (default: today).",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=DEFAULT_MAX_ARTICLES,
        help=f"Maximum deduplicated articles to ingest (default: {DEFAULT_MAX_ARTICLES}).",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=DEFAULT_INGEST_HOURS,
        help=f"Lookback window in hours for RSS ingestion (default: {DEFAULT_INGEST_HOURS}).",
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
        "--no-telegram",
        action="store_true",
        default=False,
        help="Skip sending the daily digest to Telegram.",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        default=False,
        help="Skip RSS ingestion and use already-downloaded data/YYYY-MM-DD/*.txt files.",
    )
    return parser.parse_args(argv)


def _configure_logging() -> None:
    """Configure stderr logging for daily pipeline observability."""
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
    gemini_client: genai.Client | None = None,
    http_client: httpx.Client | None = None,
    data_root: Path = Path("data"),
    output_root: Path = Path("output"),
) -> int:
    """Execute the daily MacroPulse pipeline end-to-end and return an exit code."""
    _configure_logging()
    args = parse_args(argv)

    if args.max_articles <= 0:
        print("Error: --max-articles must be a positive integer.", file=sys.stderr)
        return 1
    if args.hours <= 0:
        print("Error: --hours must be a positive integer.", file=sys.stderr)
        return 1

    try:
        run_date = (
            date.fromisoformat(args.date.strip())
            if args.date is not None
            else datetime.now().date()
        )
    except ValueError as exc:
        print(f"Error: Invalid --date value: {exc}", file=sys.stderr)
        return 1

    daily_input_dir, daily_output_file = get_daily_paths(
        run_date=run_date,
        data_root=data_root,
        output_root=output_root,
    )
    digest_file = daily_output_file.parent / "resumen.md"
    resolved_model = args.model if args.model is not None else get_default_model()

    # Step 1: Ingest daily Argentina & Córdoba macro news
    if not args.skip_ingest:
        ingest_summary = run_ingest(
            output_dir=daily_input_dir,
            hours=args.hours,
            max_articles=args.max_articles,
            client=http_client,
        )
        print(format_ingest_summary(ingest_summary), flush=True)

    # Step 2: Structured extraction with Gemini
    records: list[ExtractionResult] = []
    if daily_input_dir.exists() and daily_input_dir.is_dir():
        batch_summary = process_directory(
            input_dir=daily_input_dir,
            output_file=daily_output_file,
            client=gemini_client,
            model=resolved_model,
        )
        print(format_summary(batch_summary), flush=True)
        if daily_output_file.exists():
            records = load_extraction_results(daily_output_file)
    else:
        print(
            f"Warning: Input directory {daily_input_dir} does not exist; skipping extraction.",
            file=sys.stderr,
            flush=True,
        )

    # Step 3: Generate executive synthesis and save output/YYYY-MM-DD/resumen.md + PDF
    synthesis = generate_executive_synthesis(
        records,
        client=gemini_client,
        model=resolved_model,
    )
    digest_text = format_daily_digest(records, synthesis, run_date=run_date)
    digest_file.parent.mkdir(parents=True, exist_ok=True)
    digest_file.write_text(digest_text, encoding="utf-8")
    print(f"Daily digest saved to {digest_file}", flush=True)

    pdf_file = daily_output_file.parent / f"MacroPulse_{run_date.isoformat()}.pdf"
    generate_daily_pdf(records, synthesis, run_date=run_date, output_path=pdf_file)
    print(f"Daily PDF saved to {pdf_file}", flush=True)

    # Step 4: Deliver hybrid synthesis (link-free text) + PDF attachment via Telegram
    if not args.no_telegram:
        telegram_synthesis = format_telegram_synthesis(
            synthesis,
            run_date=run_date,
            article_count=len(records),
        )
        pdf_caption = (
            f"MacroPulse — Reporte PDF ({run_date.isoformat()}) | "
            f"{len(records)} noticia(s)"
        )
        try:
            chunks_sent = send_telegram_message(telegram_synthesis, client=http_client)
            send_telegram_document(pdf_file, caption=pdf_caption, client=http_client)
            print(
                f"Telegram hybrid digest sent ({chunks_sent} text message(s) + PDF).",
                flush=True,
            )
        except ValueError as exc:
            print(
                f"Warning: Skipping Telegram delivery ({exc}). Digest saved locally.",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            print(f"Error sending Telegram digest: {exc}", file=sys.stderr, flush=True)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
