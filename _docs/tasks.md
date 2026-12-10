# Project Backlog

## 1. Initialize the project with a passing test
Goal: Set up an empty Python project using `uv` with a minimal passing `pytest` test.
Description: Initialize a Python 3.11+ project with `uv`, creating `pyproject.toml`, `.gitignore`, `.env.example`, and empty `src/`, `tests/`, `data/`, and `output/` directories. Add `pytest` as a development dependency and create a minimal smoke test in `tests/` that verifies the test suite runs and passes. This gives any contributor a clean, repeatable local setup before writing application code.

## 2. Add sample economic news fixtures
Goal: Create realistic, messy `.txt` economic news files in `data/` for local development and testing.
Description: Add 3 to 5 plain-text `.txt` files inside `data/` containing realistic copy-pasted web news snippets with noise such as navigation menus, ads, timestamps, and article bodies. Cover distinct scenarios like an inflation report, a central bank rate decision, and a noisy or incomplete snippet to exercise edge cases. Keep the files self-contained so developers can test extraction behavior without scraping live websites.

## 3. Define Pydantic output and metrics schemas
Goal: Define strict Pydantic v2 models for extracted news records and usage metrics in `src/schemas.py`.
Description: Add `pydantic` to the project and create `src/schemas.py` with a structured output model for an economic news article (such as headline, publication date, entities, key economic indicators, sentiment, and summary) along with a metrics model for token counts and estimated cost. Write unit tests in `tests/test_schemas.py` confirming that valid payloads parse cleanly and that missing or invalid fields raise validation errors.

## 4. Create the system prompt and extraction prompt builder
Goal: Write the system prompt and raw-text prompt formatter for economic news extraction in `src/prompts.py`.
Description: Create `src/prompts.py` with a system prompt instructing the model to ignore web boilerplate, extract only facts grounded in the source text, and handle missing values safely. Implement a small helper function that formats raw `.txt` article content into the prompt input sent to the model. Add unit tests in `tests/test_prompts.py` verifying prompt formatting and behavior on empty or whitespace-only inputs.

## 5. Make a first Gemini API call with environment configuration
Goal: Connect to the Gemini API using `google-genai` and `python-dotenv` with a minimal working call in `src/extractor.py`.
Description: Add `google-genai` and `python-dotenv`, load `GEMINI_API_KEY` from `.env`, and implement client initialization plus a basic text request function in `src/extractor.py` using `gemini-3.8-flash` (the current replacement for the deprecated `gemini-2.5-flash` noted in the spec). Add unit tests with a mocked client to verify environment variable loading and clear error handling when the API key is missing.

## 6. Implement structured JSON extraction with Gemini
Goal: Enforce schema-validated JSON output from Gemini in `src/extractor.py`.
Description: Update `src/extractor.py` to combine the system prompt from `src/prompts.py` with the Pydantic output schema from `src/schemas.py` so the Gemini API returns JSON strictly matching the contract. Parse and validate the response into the Pydantic model before returning it. Add unit tests with mocked API responses covering both valid structured outputs and error handling when a response fails validation.

## 7. Add retry logic and rate-limit handling
Goal: Protect Gemini API calls against transient failures and rate limits using `tenacity`.
Description: Add `tenacity` and wrap the Gemini request in `src/extractor.py` with exponential backoff retries for transient errors and rate-limit responses (such as HTTP 429 or temporary server errors), while allowing non-retryable errors to fail immediately. Write unit tests in `tests/test_extractor.py` simulating transient failures followed by a successful call, as well as exhaustion of the maximum retry limit.

## 8. Track token usage and estimate execution cost
Goal: Record input/output token usage from each Gemini response and calculate estimated execution cost.
Description: Extend `src/extractor.py` to extract token usage metadata from each Gemini response, populate the metrics model from `src/schemas.py`, and compute estimated USD cost using configurable token pricing for `gemini-3.8-flash`. Add unit tests checking single-call and aggregated token/cost calculations, including safe fallback behavior when usage metadata is missing.

## 9. Build the CLI orchestrator and JSONL output pipeline
Goal: Implement `src/main.py` to batch-process `.txt` files from `data/`, write `output/resultados.jsonl`, and print a metrics summary.
Description: Build `src/main.py` to read all `.txt` files in `data/`, invoke the extractor for each file, and write each validated result as one JSON line in `output/resultados.jsonl` while catching per-file errors so one failure does not halt the batch. Print a concise summary report showing processed files, failures, total tokens, and estimated cost. Add integration tests using temporary directories and a mocked extractor to verify JSONL formatting and error isolation.

## 10. Add conversation history and context window manager
Goal: Implement multi-turn conversation history and sliding-window context management over extracted news records in `src/chat.py`.
Description: Create `src/chat.py` with helpers to load validated `ExtractionResult` records from a JSONL file, build a grounded chat system prompt, maintain multi-turn `user_input` / `model_output` conversation history, estimate token usage, and trim the oldest conversation turns when approaching a configurable `max_context_tokens` budget while preserving the base news context and latest user message. Reuse Gemini client initialization, retry handling, and token/cost tracking from `src/extractor.py`, and add offline unit tests in `tests/test_chat.py`.

## 11. Build interactive chat CLI over extracted news
Goal: Add an interactive CLI entrypoint (`uv run python -m src.chat`) for multi-turn Q&A over `output/resultados.jsonl`.
Description: Extend `src/chat.py` with argument parsing (`--input-file`, `--model`, `--max-context-tokens`), an interactive prompt loop that displays per-turn token usage, active/trimmed turn counts, and cumulative session cost, plus built-in `/history`, `/reset`, and `/exit` commands. Handle missing or empty JSONL files and per-turn API errors gracefully without crashing the session, and add offline CLI unit tests in `tests/test_chat.py`.

## 12. Configure RSS news sources and daily feed parser
Goal: Implement RSS feed discovery and parsing for daily Córdoba economic news in `src/ingest.py`.
Description: Add `feedparser` (and `httpx` if needed) to the project and create `src/ingest.py` with configurable RSS sources (defaulting to Google News RSS for Córdoba economic news plus optional local feeds). Parse feed entries into a Pydantic `NewsItem` model (title, source, published timestamp, RSS summary, and URL) and filter entries to a configurable recent time window (defaulting to the last 24 hours). Add offline unit tests in `tests/test_ingest.py` using sample RSS XML fixtures.

## 13. Deduplicate articles and detect similar news stories
Goal: Remove duplicate URLs and cluster similar headlines in `src/ingest.py` so only the most relevant distinct daily stories are kept.
Description: Extend `src/ingest.py` to normalize URLs (stripping tracking query parameters such as `utm_*`) and remove exact URL duplicates. Implement lightweight headline similarity detection (using normalized token overlap or `difflib`) to group near-duplicate coverage of the same economic event, keeping one representative item while preserving related alternative links. Add offline unit tests in `tests/test_ingest.py` covering exact duplicates, similar headlines, and unrelated stories.

## 14. Fetch full article text respectfully and handle partial or paywalled content
Goal: Download public article bodies with polite scraping rules and graceful fallback for paywalled or restricted pages in `src/ingest.py`.
Description: Add `trafilatura` to extract clean article text from downloaded HTML while respecting `robots.txt`, sending a clear `User-Agent`, applying a short polite delay between requests (1–2 seconds), and enforcing a configurable daily cap (`--max-articles`, default 10). When a site returns HTTP 401/403 or yields overly short text (indicating a paywall or restricted article), fall back cleanly to the public RSS summary while preserving the original `source_url` and marking the article as partial (`summary_only`). Add offline unit tests in `tests/test_ingest.py` with mocked HTTP responses.

## 15. Write ingested `.txt` files and build the ingestion CLI
Goal: Save ingested daily articles into `data/` as `.txt` files with structured headers and expose a CLI entrypoint (`uv run python -m src.ingest`).
Description: Extend `src/ingest.py` to write each ingested article to `data/YYYY-MM-DD_<slug>.txt` with a structured metadata header (`Source`, `Date`, `URL`, `Access: full | summary_only`, and optional related links) followed by the article text, skipping articles already saved to avoid duplicates. Add CLI flags (`--output-dir`, `--max-articles`, `--hours`, `--query`) and print a concise summary of discovered, deduplicated, full-text, and summary-only articles. Add offline CLI unit tests in `tests/test_ingest.py`.

## 16. Propagate source URL and access status to JSONL output and chat
Goal: Carry `source_url` and partial-content status from ingested `.txt` headers into `output/resultados.jsonl` and `src/chat.py` responses.
Description: Extend `ExtractionResult` in `src/schemas.py` with optional `source_url: str | None = None` and `is_partial: bool = False` fields while keeping backward compatibility with plain `.txt` files that have no header. Update `src/main.py` to parse optional metadata headers when reading `.txt` files, and update `src/chat.py` to include `source_url` (and partial-access status) in the chat system context so the assistant can surface direct links for the user to open. Add unit tests in `tests/test_schemas.py`, `tests/test_main.py`, and `tests/test_chat.py`.

## 17. Automate daily morning pipeline with executive digest, Telegram delivery, and GitHub Actions
Goal: Provide a single daily runner (`uv run python -m src.daily`) that runs ingestion, structured extraction, generates a daily Markdown digest (per-article summary + overall executive synthesis via Gemini), delivers it to Telegram, and runs automatically every morning via GitHub Actions.
Description: Create `src/daily.py` to orchestrate `src.ingest` -> `src.main` for the target date (`data/YYYY-MM-DD/` -> `output/YYYY-MM-DD/resultados.jsonl`), generate `output/YYYY-MM-DD/resumen.md` with a concise per-article summary (including direct links and partial-access flags) plus a Gemini-generated overall macroeconomic synthesis covering Argentina and Córdoba, and send the digest to Telegram using `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` from `.env` (splitting messages cleanly at Telegram's 4096-character limit and allowing `--no-telegram` or graceful skip when unconfigured). Add `.github/workflows/daily-digest.yml` configured with a morning cron schedule and manual `workflow_dispatch` trigger, update `.env.example`, and add offline unit tests in `tests/test_daily.py`.

## 18. Focus RSS ingestion on Argentina and Córdoba macroeconomic news and filter single-company stories
Goal: Update `src/ingest.py` to fetch macroeconomic news for both Argentina and Córdoba while filtering out narrow single-company or promotional stories.
Description: Extend `src/ingest.py` to default to dual macroeconomic Google News RSS queries (covering Argentina macroeconomics and Córdoba macroeconomics) and add a deterministic macroeconomic relevance filter that prioritizes macro indicators and policy topics (inflation/IPC, FX/dollar, BCRA/rates, GDP/activity, employment/wages, fiscal/tax collection, trade, energy/agro macro) while rejecting isolated single-company news (such as anniversaries, product launches, or brand promotions). Add offline unit tests in `tests/test_ingest.py` covering dual-query defaults and macro vs. single-company filtering.

## 19. Generate daily PDF briefing and send hybrid synthesis + PDF via Telegram
Goal: Generate a clean daily PDF report (`output/YYYY-MM-DD/MacroPulse_YYYY-MM-DD.pdf`) and update Telegram delivery in `src/daily.py` to send a link-free executive synthesis message followed by the attached PDF document.
Description: Add `fpdf2` via `uv add` and extend `src/daily.py` to render `MacroPulse_YYYY-MM-DD.pdf` containing the overall macroeconomic synthesis and per-article summaries with clickable source links (handling Spanish accents and non-Latin-1 punctuation safely). Add `format_telegram_synthesis` (stripping any URLs so the text message contains only the clean daily synthesis) and `send_telegram_document` (using Telegram's `sendDocument` API), update `src/daily.py`'s `main()` to deliver both, and add offline unit tests in `tests/test_daily.py`.
