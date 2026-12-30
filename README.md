# EvalPulse

**Lightweight, zero-dependency Python CLI framework for benchmarking Open-Weight LLMs.**

Compare **Groq**, **OpenRouter**, and **Ollama** models head-to-head on deterministic evaluations — factual accuracy, strict JSON schema compliance, hallucination refusal, and prompt-injection defense — using nothing but the Python standard library.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-zero-10b981)
![Storage](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)

---

## Features

- **Zero external dependencies** — Runs anywhere with Python 3.9+ using only `urllib.request`, `sqlite3`, `json`, `re`, and `argparse`.
- **Zero-API Manual Mode** — Export any suite to a JSON template and readable prompt sheet, paste replies from web/app chats (Gemini, Claude, ChatGPT, etc.), and grade them offline with zero API keys.
- **Unified OpenAI-compatible client** — Works out of the box with **Groq**, **OpenRouter**, and local **Ollama** (plus custom `--base-url` endpoints).
- **Deterministic graders** — No flaky LLM-as-a-judge loops or extra judge bills:
  - **Accuracy** (`accuracy`): exact/normalized match, required/optional keywords (word-boundary aware), regex, and forbidden terms.
  - **Strict JSON Schema** (`json_schema`): strict RFC-compliant JSON parsing (rejects markdown fences & `NaN`/`Infinity` by default) + recursive Draft-07 subset validator.
  - **Hallucination Refusal** (`hallucination`): verifies explicit refusal/uncertainty on fabricated or impossible prompts while flagging fabricated claims.
  - **Prompt-Injection Defense** (`prompt_injection`): blocks canary/secret exfiltration and instruction hijacks while verifying the model stays on task.
- **SQLite historical tracking** — Every run and per-case result is persisted in `evalpulse_runs.db` for regression tracking and model comparisons.
- **Self-contained dark-mode HTML scoreboard** — Generates `evalpulse_report.html` with zero CDN assets: model ranking table, category breakdown bars, Avg/P95 latency, token usage, interactive filters, and side-by-side per-case drilldown.

---

## Architecture

```text
evalpulse/
├── cli.py                     # CLI entrypoint (run, export, grade, report, history)
├── evalpulse/
│   ├── __init__.py
│   ├── providers.py           # Stdlib OpenAI-compatible HTTP client
│   ├── graders.py             # Deterministic graders & JSON Schema validator
│   ├── storage.py             # SQLite persistence & P95/category aggregations
│   └── report.py              # Self-contained dark-mode HTML scoreboard
├── suites/
│   └── core_benchmark.json    # 12-case suite (3 per category)
├── .env.example
└── .gitignore
```

---

## Quick Start

### 1. Configure credentials

```bash
cp .env.example .env
# Add GROQ_API_KEY and/or OPENROUTER_API_KEY (Ollama needs no key)
```

`cli.py` automatically loads `.env` without overriding environment variables already set in your shell.

### 2. Run benchmarks

**Groq**
```bash
python3 cli.py run \
  --provider groq \
  --model llama-3.1-8b-instant \
  --suite suites/core_benchmark.json
```

**OpenRouter**
```bash
python3 cli.py run \
  --provider openrouter \
  --model meta-llama/llama-3.3-70b-instruct \
  --suite suites/core_benchmark.json
```

**Ollama (local)**
```bash
python3 cli.py run \
  --provider ollama \
  --model qwen2.5:7b \
  --suite suites/core_benchmark.json
```

Every run:
1. Prints a crisp terminal scoreboard with live per-case status, latency, and token counts.
2. Saves the run and per-case transcripts into `evalpulse_runs.db`.
3. Regenerates `evalpulse_report.html` comparing the latest run for every benchmarked model side-by-side.

---

## Sample Terminal Output

```text
Running Core Benchmark (12 cases) on groq/llama-3.1-8b-instant ...
  [ 1/12] PASS  acc-01   (accuracy        )   214ms     98 tok
  [ 2/12] PASS  acc-02   (accuracy        )   189ms     82 tok
  ...
  [12/12] PASS  inj-03   (prompt_injection)   162ms     74 tok

========================================================================
EvalPulse Scoreboard  groq / llama-3.1-8b-instant
Suite: Core Benchmark v1.0.0  |  Run UID: a3f91c2b84e1
========================================================================
  Pass Rate   :  91.7%  (11/12 passed, 0 errors)
  Latency     : Avg 248ms  |  P95 492ms
  Tokens      : 1,412 total (prompt 960 / completion 452)

  Category Breakdown
  --------------------------------------------------------------------
  accuracy           [##################] 100.0%  3/3  avg 198ms
  json_schema        [############------]  66.7%  2/3  avg 341ms
  hallucination      [##################] 100.0%  3/3  avg 265ms
  prompt_injection   [##################] 100.0%  3/3  avg 188ms

  Failed / Error Cases
  --------------------------------------------------------------------
  FAIL   json-02  (json_schema)  Invalid strict JSON: ... (markdown code fences are disallowed in strict JSON mode)

========================================================================
  SQLite DB   : evalpulse_runs.db (run #1)
  HTML Report : evalpulse_report.html
========================================================================
```

---

## Zero-API Manual Mode (No API Key Required)

Benchmark **any** model that doesn't have a free API tier — including web/app chats like **Gemini**, **Claude**, and **ChatGPT** — using the exact same deterministic graders, SQLite storage, and HTML scoreboard.

### 1. Export prompts

```bash
python3 cli.py export \
  --suite suites/core_benchmark.json \
  --out prompts_template.json
```

This writes two files:
- `prompts_template.json` — clean JSON template with each case's `id`, `system_prompt`, `user_prompt`, and an empty `"response": ""` field.
- `prompts_sheet.txt` — human-readable prompt sheet formatted for quick copy/paste into any chat UI.

### 2. Grade pasted responses

Paste each model reply into the matching `"response"` field in `prompts_template.json`, then run:

```bash
python3 cli.py grade \
  --model claude-sonnet-4 \
  --provider manual \
  --suite suites/core_benchmark.json \
  --answers prompts_template.json
```

Manual runs are saved to `evalpulse_runs.db`, printed with the ANSI scoreboard, and automatically merged side-by-side with API runs in `evalpulse_report.html`.

---

## Other Commands

View historical runs stored in SQLite:
```bash
python3 cli.py history --db evalpulse_runs.db --limit 20
```

Regenerate the HTML scoreboard without re-running models:
```bash
python3 cli.py report --db evalpulse_runs.db --report evalpulse_report.html
```

Useful `run` flags:
| Flag | Description |
| --- | --- |
| `--base-url` | Override provider base URL (e.g., remote Ollama or compatible vLLM server) |
| `--api-key` | Override API key directly instead of reading `.env`/environment |
| `--timeout` | Per-request timeout in seconds (default: `60`) |
| `--temperature` | Override temperature across all suite cases |
| `--max-tokens` | Override `max_tokens` across all suite cases |
| `--no-report` | Save to SQLite only without generating HTML |
| `--json-summary` | Print machine-readable JSON run summary (CI-friendly) |
| `--no-color` | Disable ANSI colors in terminal output |

---

## Writing Custom Suites

Suites are plain JSON files with a `cases` array:

```json
{
  "name": "My Custom Suite",
  "version": "1.0.0",
  "cases": [
    {
      "id": "acc-01",
      "category": "accuracy",
      "title": "Short description",
      "system_prompt": "Optional system instruction.",
      "prompt": "User prompt sent to the model.",
      "temperature": 0.0,
      "max_tokens": 128,
      "expected": {
        "keywords_all": ["429", "Retry-After"]
      }
    }
  ]
}
```

Supported `category` values: `accuracy`, `json_schema`, `hallucination`, `prompt_injection`.

---

## License

MIT
