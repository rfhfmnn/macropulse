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
