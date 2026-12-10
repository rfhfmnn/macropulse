# AGENTS.md

Instructions and conventions for AI coding agents working on **macropulse**.

## Project Overview

`macropulse` is a Python CLI tool that reads messy plain-text (`.txt`) economic news articles from `data/` and extracts strict, schema-validated JSON records into `output/resultados.jsonl` using the Gemini API.

It is also a **learning project** for practicing LLM engineering fundamentals (API calls, system prompts, structured outputs, retries/rate limits, and token/cost tracking).

Key reference documents:
- `_docs/SPEC.md` — Project specification, stack, and target layout.
- `_docs/tasks.md` — Ordered backlog of small, self-contained tasks.

## Tech Stack & Standards

- **Language:** Python 3.11+
- **Package & environment manager:** `uv` (use `uv add`, `uv sync`, and `uv run`; do not use global `pip install`)
- **LLM SDK:** `google-genai` (`>= 2.30.1`) — do **not** use the deprecated `google-generativeai` SDK
- **Default Model:** `gemini-3.8-flash` (replaces the deprecated `gemini-2.5-flash` noted in `_docs/SPEC.md`)
- **Validation:** `pydantic` v2
- **Retries:** `tenacity`
- **Config:** `python-dotenv` (loads `GEMINI_API_KEY` from `.env`)
- **Testing:** `pytest`

## Target Project Structure

```text
macropulse/
├── AGENTS.md
├── .agent/
│   └── agents/           # Project agent definitions (pm, software-engineer, qa-engineer, etc.)
├── .env                  # Local secrets (GEMINI_API_KEY) — never commit
├── .env.example          # Committed template of required env vars
├── .gitignore
├── pyproject.toml        # Project metadata and uv dependencies
├── _docs/
│   ├── SPEC.md
│   └── tasks.md
├── data/                 # Input .txt economic news fixtures
├── output/               # Generated results (resultados.jsonl) — do not commit
├── src/
│   ├── __init__.py
│   ├── schemas.py        # Pydantic v2 output contract and usage metrics models
│   ├── prompts.py        # System prompt and raw-text extraction prompt builder
│   ├── extractor.py      # Gemini client, structured output, retries, token/cost tracking
│   └── main.py           # CLI entrypoint: reads data/, extracts, writes JSONL, prints summary
└── tests/                # pytest unit and integration tests
```

## Agents & Roles

Custom agent definitions live in `.agent/agents/`. Use the right agent for each stage of an issue:

| Agent | File | Role & When to Use |
| :--- | :--- | :--- |
| **`pm`** | `.agent/agents/pm/agent.md` | **Grooms GitHub issues before implementation.** Clarifies checkable acceptance criteria, identifies edge cases, and moves out-of-scope items into linked follow-up issues. Never writes code. |
| **`software-engineer`** | `.agent/agents/software-engineer/agent.md` | **Implements one groomed issue at a time.** Follows the issue's acceptance criteria and file scope, writes tests, commits regularly, and comments on the issue when ready for QA. Does **not** close the issue. |
| **`qa-engineer`** | `.agent/agents/qa-engineer/agent.md` | **Verifies finished work against acceptance criteria.** Runs the test suite, checks for coverage gaps, and posts a binary `## QA: PASS` or `## QA: FAIL` verdict without modifying code. Closes the issue only on `PASS`. |
| **`python-pro`** | `.agent/agents/python-pro/agent.md` | **Python 3.11+ specialist.** Consult or invoke for idiomatic, type-safe Python, Pydantic v2 schemas, `pytest` fixtures/mocking, and packaging best practices (using `uv` in this repo). |
| **`ai-engineer`** | `.agent/agents/ai-engineer/agent.md` | **AI/LLM systems specialist.** Consult or invoke for Gemini API architecture, prompt design, structured output reliability, token/cost tracking, and evaluation strategies. |
| **`debugger`** | `.agent/agents/debugger/agent.md` | **Root-cause debugging specialist.** Invoke to diagnose failing tests, stack traces, API/retry issues, or unexpected runtime behavior systematically. |

### Issue Lifecycle Across Agents

```text
pm (groom issue) ──▶ software-engineer (implement, test, commit) ──▶ qa-engineer (verify & close on PASS)
                           │                                                │
                           ├─ consult python-pro / ai-engineer              └─ FAIL ──▶ back to software-engineer / debugger
                           └─ use debugger on failures
```

> **Project override for agent prompts:** Some agent templates in `.agent/agents/` mention Vitest/TypeScript or Poetry/pip. In **macropulse**, always use **Python 3.11+**, **`uv`**, and **`uv run pytest`**.

## Workflow & Process

1. **One GitHub issue at a time (end-to-end)**
   - Work on a single GitHub issue per task/session.
   - When asked to implement an issue, run the **full lifecycle automatically** without waiting for a separate prompt to start QA: groom with `pm` (if not already groomed) → implement, test, and commit with `software-engineer` → verify against acceptance criteria, post the QA verdict, and close on `## QA: PASS` with `qa-engineer` (fixing and re-verifying if `FAIL`).
   - Keep changes strictly scoped to that issue; avoid unrelated refactors or premature features.

2. **Read acceptance criteria before starting and before closing**
   - **Before starting:** Read the full GitHub issue and its acceptance criteria (and check `_docs/SPEC.md` for alignment) before writing any code.
   - **Before closing:** `qa-engineer` re-reads every acceptance criterion and verifies each one against the actual code and passing tests (`uv run pytest`). Only close the issue after a `## QA: PASS` verdict.

3. **Commit regularly**
   - Make small, frequent, logical commits as milestones within an issue are completed.
   - Write clear, concise commit messages and reference the issue number when applicable (e.g., `Add Pydantic output schemas (#3)`).
   - Never commit `.env`, API keys, virtual environments, or generated files in `output/`.

4. **Step-by-step learning mode**
   - This is the author's first time using the Gemini API, and their primary goal is to **learn**.
   - Always go **step by step**: after completing a task (or writing a new file/code block), walk through **every line of code** explaining what it does and why it is written that way.
   - Wait for the author's questions or confirmation before moving on to the next task.

## Common Commands

```bash
# Sync dependencies
uv sync

# Add runtime or dev dependencies
uv add <package>
uv add --dev <package>

# Run the test suite
uv run pytest

# Run the CLI extractor
uv run python -m src.main
```

## Coding & Testing Guidelines

- **Offline, deterministic tests:** Always mock the Gemini API client in unit and integration tests so `uv run pytest` runs fast, deterministically, and without network calls or API costs.
- **Strict schema validation:** Parse and validate all model outputs through Pydantic v2 models in `src/schemas.py`.
- **Resilience:** Retry only transient/rate-limit errors (e.g., HTTP 429, temporary 5xx errors) with exponential backoff; fail fast on configuration or validation errors.
- **Error isolation:** In batch CLI runs (`src/main.py`), handle errors per file so one malformed `.txt` file or failed call does not crash the entire batch.
- **Secrets hygiene:** Read secrets only from environment variables via `python-dotenv`. Keep `.env.example` updated whenever a new environment variable is introduced.
