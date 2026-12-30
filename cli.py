#!/usr/bin/env python3
"""EvalPulse CLI: benchmark Open-Weight LLMs with zero external dependencies."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from evalpulse import __version__
from evalpulse.graders import grade_response
from evalpulse.providers import OpenAICompatibleClient, ProviderError, list_providers
from evalpulse.report import DEFAULT_REPORT_PATH, generate_report
from evalpulse.storage import DEFAULT_DB_PATH, EvalStorage


class _Colors:
    """Minimal ANSI color helper that respects TTY and NO_COLOR."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")


def load_dotenv(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing env vars."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_suite(suite_path: str | Path) -> dict[str, Any]:
    """Load and lightly validate a benchmark suite JSON file."""
    path = Path(suite_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark suite not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError(f"Invalid suite format in {path}: expected object with 'cases' list.")
    if not data["cases"]:
        raise ValueError(f"Benchmark suite {path} contains no cases.")
    for idx, case in enumerate(data["cases"]):
        if not isinstance(case, dict):
            raise ValueError(f"Suite case at index {idx} must be a JSON object.")
        for required in ("id", "category", "prompt"):
            if not case.get(required):
                raise ValueError(f"Suite case at index {idx} is missing required field '{required}'.")
    return data


def _write_parent_dir(path: Path) -> None:
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)


def _format_prompts_sheet(suite_name: str, suite_version: str, cases: list[dict[str, Any]]) -> str:
    """Render a readable plain-text prompt sheet for copying into web/app LLM chats."""
    divider = "=" * 72
    sub_divider = "-" * 72
    lines: list[str] = [
        divider,
        f"EvalPulse Manual Prompt Sheet: {suite_name} v{suite_version}",
        f"Total cases: {len(cases)}",
        "Copy each prompt into your AI chat (Gemini, Claude, ChatGPT, etc.),",
        "then paste the exact reply into the matching \"response\" field in the JSON template.",
        divider,
        "",
    ]
    total = len(cases)
    for idx, case in enumerate(cases, start=1):
        case_id = str(case["id"])
        category = str(case["category"])
        title = str(case.get("title", case_id))
        system_prompt = str(case.get("system_prompt") or "").strip()
        user_prompt = str(case["prompt"]).strip()

        lines.append(f"[{idx}/{total}] {case_id}  |  {category}  |  {title}")
        lines.append(sub_divider)
        lines.append("SYSTEM PROMPT:")
        lines.append(system_prompt if system_prompt else "(none)")
        lines.append("")
        lines.append("USER PROMPT:")
        lines.append(user_prompt)
        lines.append("")
        lines.append(divider)
        lines.append("")
    return "\n".join(lines)


def _load_manual_answers(answers_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load pasted responses from an exported template JSON or simple id->text map."""
    path = Path(answers_path)
    if not path.is_file():
        raise FileNotFoundError(f"Answers file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))

    entries: dict[str, dict[str, Any]] = {}
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        items = data["cases"]
        for idx, item in enumerate(items):
            if not isinstance(item, dict) or not item.get("id"):
                raise ValueError(f"Answer entry at index {idx} must be an object with an 'id'.")
            raw_resp = item.get("response")
            if raw_resp is None and "response_text" in item:
                raw_resp = item.get("response_text")
            if raw_resp is None:
                resp_text = ""
            elif isinstance(raw_resp, str):
                resp_text = raw_resp
            else:
                raise ValueError(
                    f"Answer entry '{item['id']}' must have a string 'response' field."
                )
            entries[str(item["id"])] = {
                "response_text": resp_text,
                "latency_ms": float(item.get("latency_ms", 0.0) or 0.0),
                "prompt_tokens": int(item.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(item.get("completion_tokens", 0) or 0),
                "total_tokens": int(item.get("total_tokens", 0) or 0),
            }
        return entries

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict) or not item.get("id"):
                raise ValueError(f"Answer entry at index {idx} must be an object with an 'id'.")
            raw_resp = item.get("response")
            if raw_resp is None and "response_text" in item:
                raw_resp = item.get("response_text")
            if raw_resp is None:
                resp_text = ""
            elif isinstance(raw_resp, str):
                resp_text = raw_resp
            else:
                raise ValueError(
                    f"Answer entry '{item['id']}' must have a string 'response' field."
                )
            entries[str(item["id"])] = {
                "response_text": resp_text,
                "latency_ms": float(item.get("latency_ms", 0.0) or 0.0),
                "prompt_tokens": int(item.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(item.get("completion_tokens", 0) or 0),
                "total_tokens": int(item.get("total_tokens", 0) or 0),
            }
        return entries

    if isinstance(data, dict):
        for key, value in data.items():
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid answers format for key '{key}': expected string response or 'cases' list."
                )
            entries[str(key)] = {
                "response_text": value,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        return entries

    raise ValueError(
        f"Invalid answers format in {path}: expected exported JSON object with 'cases' list, "
        "a list of {id, response} objects, or an {id: response} mapping."
    )


def _ascii_bar(pct: float, width: int = 18) -> str:
    filled = int(round((max(0.0, min(100.0, pct)) / 100.0) * width))
    return "#" * filled + "-" * (width - filled)


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f}ms"


def _tone_pct(pct: float, c: _Colors, width: int = 6) -> str:
    label = f"{pct:{width}.1f}%"
    if pct >= 85.0:
        return c.green(label)
    if pct >= 60.0:
        return c.yellow(label)
    return c.red(label)


def _print_scoreboard(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    c: _Colors,
    db_path: str,
    report_path: str | None,
) -> None:
    line = "=" * 72
    print("\n" + c.bold(line))
    print(
        c.bold("EvalPulse Scoreboard")
        + "  "
        + c.cyan(f"{summary['provider']} / {summary['model']}")
    )
    print(c.dim(f"Suite: {summary['suite_name']} v{summary['suite_version']}  |  Run UID: {summary['run_uid']}"))
    print(line)

    pass_pct = float(summary["pass_rate"])
    print(
        f"  Pass Rate   : {_tone_pct(pass_pct, c)}  "
        f"({summary['passed_cases']}/{summary['total_cases']} passed, "
        f"{summary['error_cases']} errors)"
    )
    print(
        f"  Latency     : Avg {c.bold(_fmt_ms(float(summary['avg_latency_ms'])))}  |  "
        f"P95 {c.bold(_fmt_ms(float(summary['p95_latency_ms'])))}"
    )
    print(
        f"  Tokens      : {summary['total_tokens']:,} total "
        f"(prompt {summary['total_prompt_tokens']:,} / completion {summary['total_completion_tokens']:,})"
    )

    print("\n" + c.bold("  Category Breakdown"))
    print("  " + "-" * 68)
    cat_stats: dict[str, dict[str, Any]] = summary.get("category_stats", {})
    for cat, stat in cat_stats.items():
        cpct = float(stat["pass_rate"])
        bar = _ascii_bar(cpct)
        print(
            f"  {cat:<18} [{bar}] {_tone_pct(cpct, c)}  "
            f"{stat['passed']}/{stat['total']}  avg {_fmt_ms(float(stat['avg_latency_ms']))}"
        )

    failures = [r for r in results if not r.get("passed")]
    if failures:
        print("\n" + c.bold("  Failed / Error Cases"))
        print("  " + "-" * 68)
        for item in failures:
            tag = c.red("ERROR") if item.get("error") else c.red("FAIL ")
            reason = item.get("error") or item.get("reason", "")
            print(f"  {tag}  {item['case_id']:<8} ({item['category']})  {reason}")

    print("\n" + line)
    print(f"  SQLite DB   : {db_path} (run #{summary['id']})")
    if report_path:
        print(f"  HTML Report : {report_path}")
    print(line + "\n")


def cmd_run(args: argparse.Namespace) -> int:
    use_color = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
    c = _Colors(enabled=use_color)

    if args.delay < 0:
        print(c.red("Error: --delay must be >= 0."), file=sys.stderr)
        return 2
    if args.max_tokens <= 0:
        print(c.red("Error: --max-tokens must be > 0."), file=sys.stderr)
        return 2

    try:
        suite = load_suite(args.suite)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(c.red(f"Error loading suite: {exc}"), file=sys.stderr)
        return 2

    try:
        client = OpenAICompatibleClient(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            timeout=args.timeout,
        )
    except ProviderError as exc:
        print(c.red(f"Provider error: {exc}"), file=sys.stderr)
        return 2

    suite_name = str(suite.get("name", Path(args.suite).stem))
    suite_version = str(suite.get("version", "1.0.0"))
    cases: list[dict[str, Any]] = suite["cases"]
    total = len(cases)

    if not args.json_summary:
        print(
            c.bold(f"Running {suite_name}")
            + f" ({total} cases) on {c.cyan(client.provider + '/' + client.model)} ..."
        )

    results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        case_id = str(case["id"])
        category = str(case["category"])
        title = str(case.get("title", case_id))
        prompt = str(case["prompt"])
        system_prompt = case.get("system_prompt")
        temperature = (
            args.temperature
            if args.temperature is not None
            else float(case.get("temperature", 0.0))
        )
        max_tokens = args.max_tokens

        try:
            llm_resp = client.complete(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            grade = grade_response(case, llm_resp.text)
            details = dict(grade.details)
            reason = grade.reason
            if llm_resp.finish_reason is not None:
                details["finish_reason"] = llm_resp.finish_reason
            if not llm_resp.text.strip():
                diag_parts = [f"finish_reason={llm_resp.finish_reason or 'unknown'}"]
                if llm_resp.reasoning_length > 0:
                    details["reasoning_length"] = llm_resp.reasoning_length
                    details["reasoning_preview"] = llm_resp.reasoning_preview
                    diag_parts.append(f"reasoning_chars={llm_resp.reasoning_length}")
                reason = f"{reason} ({', '.join(diag_parts)})"

            record: dict[str, Any] = {
                "case_id": case_id,
                "category": category,
                "title": title,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "response_text": llm_resp.text,
                "passed": grade.passed,
                "score": grade.score,
                "grader": grade.grader,
                "reason": reason,
                "details": details,
                "latency_ms": llm_resp.latency_ms,
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
                "total_tokens": llm_resp.total_tokens,
                "error": None,
            }
            if not args.json_summary:
                badge = c.green("PASS") if grade.passed else c.red("FAIL")
                extra = ""
                if not llm_resp.text.strip() and llm_resp.finish_reason:
                    extra = c.dim(f"  [finish={llm_resp.finish_reason}]")
                print(
                    f"  [{idx:>{len(str(total))}}/{total}] {badge}  "
                    f"{case_id:<8} ({category:<16}) "
                    f"{_fmt_ms(llm_resp.latency_ms):>7}  {llm_resp.total_tokens:>5} tok{extra}"
                )
        except ProviderError as exc:
            record = {
                "case_id": case_id,
                "category": category,
                "title": title,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "response_text": "",
                "passed": False,
                "score": 0.0,
                "grader": category,
                "reason": f"Provider call failed: {exc}",
                "details": {},
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "error": str(exc),
            }
            if not args.json_summary:
                print(
                    f"  [{idx:>{len(str(total))}}/{total}] {c.red('ERR ')}  "
                    f"{case_id:<8} ({category:<16}) {exc}"
                )
        except ValueError as exc:
            print(c.red(f"Grader error on case '{case_id}': {exc}"), file=sys.stderr)
            return 2

        results.append(record)
        if args.delay > 0 and idx < total:
            time.sleep(args.delay)

    storage = EvalStorage(args.db)
    summary = storage.save_run(
        provider=client.provider,
        model=client.model,
        suite_name=suite_name,
        suite_path=str(args.suite),
        suite_version=suite_version,
        results=results,
    )

    report_path_str: str | None = None
    if not args.no_report:
        out = generate_report(storage=storage, output_path=args.report)
        report_path_str = str(out)

    if args.json_summary:
        output = dict(summary)
        output["db_path"] = str(storage.db_path)
        output["report_path"] = report_path_str
        print(json.dumps(output, indent=2))
    else:
        _print_scoreboard(summary, results, c, str(storage.db_path), report_path_str)

    return 0


def cmd_export(args: argparse.Namespace) -> int:
    use_color = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
    c = _Colors(enabled=use_color)

    try:
        suite = load_suite(args.suite)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(c.red(f"Error loading suite: {exc}"), file=sys.stderr)
        return 2

    suite_name = str(suite.get("name", Path(args.suite).stem))
    suite_version = str(suite.get("version", "1.0.0"))
    cases: list[dict[str, Any]] = suite["cases"]

    out_path = Path(args.out)
    sheet_path = Path(args.sheet) if args.sheet else out_path.with_name("prompts_sheet.txt")
    _write_parent_dir(out_path)
    _write_parent_dir(sheet_path)

    template = {
        "suite_name": suite_name,
        "suite_version": suite_version,
        "suite_path": str(args.suite),
        "instructions": (
            'Paste each model reply into its matching "response" field, then run: '
            f"python3 cli.py grade --model <name> --provider manual "
            f"--suite {args.suite} --answers {args.out}"
        ),
        "cases": [
            {
                "id": str(case["id"]),
                "category": str(case["category"]),
                "title": str(case.get("title", case["id"])),
                "system_prompt": str(case.get("system_prompt") or ""),
                "user_prompt": str(case["prompt"]),
                "response": "",
            }
            for case in cases
        ],
    }

    out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sheet_path.write_text(_format_prompts_sheet(suite_name, suite_version, cases), encoding="utf-8")

    print(f"Exported {len(cases)} prompts from '{suite_name}' v{suite_version}:")
    print(f"  JSON template : {out_path}")
    print(f"  Prompt sheet  : {sheet_path}")
    print(
        c.dim(
            f"\nAfter filling in \"response\" fields, grade with:\n"
            f"  python3 cli.py grade --model <name> --provider manual "
            f"--suite {args.suite} --answers {out_path}"
        )
    )
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    use_color = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
    c = _Colors(enabled=use_color)

    provider = str(args.provider).strip()
    model = str(args.model).strip()
    if not provider:
        print(c.red("Error: --provider cannot be empty."), file=sys.stderr)
        return 2
    if not model:
        print(c.red("Error: --model cannot be empty."), file=sys.stderr)
        return 2

    try:
        suite = load_suite(args.suite)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(c.red(f"Error loading suite: {exc}"), file=sys.stderr)
        return 2

    try:
        answers_map = _load_manual_answers(args.answers)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(c.red(f"Error loading answers: {exc}"), file=sys.stderr)
        return 2

    suite_name = str(suite.get("name", Path(args.suite).stem))
    suite_version = str(suite.get("version", "1.0.0"))
    cases: list[dict[str, Any]] = suite["cases"]
    total = len(cases)

    suite_ids = {str(case["id"]) for case in cases}
    extra_ids = sorted(set(answers_map.keys()) - suite_ids)
    if extra_ids and not args.json_summary:
        print(
            c.yellow(f"Warning: ignoring unknown case id(s) in answers file: {', '.join(extra_ids)}"),
            file=sys.stderr,
        )

    if not args.json_summary:
        print(
            c.bold(f"Grading {suite_name}")
            + f" ({total} cases) from {args.answers} as {c.cyan(provider + '/' + model)} ..."
        )

    results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        case_id = str(case["id"])
        category = str(case["category"])
        title = str(case.get("title", case_id))
        prompt = str(case["prompt"])
        system_prompt = case.get("system_prompt")

        answer_entry = answers_map.get(case_id)
        is_missing = answer_entry is None
        response_text = "" if is_missing else answer_entry["response_text"]
        latency_ms = 0.0 if is_missing else answer_entry["latency_ms"]
        prompt_tokens = 0 if is_missing else answer_entry["prompt_tokens"]
        completion_tokens = 0 if is_missing else answer_entry["completion_tokens"]
        total_tokens = 0 if is_missing else answer_entry["total_tokens"]
        if total_tokens == 0 and (prompt_tokens or completion_tokens):
            total_tokens = prompt_tokens + completion_tokens

        try:
            grade = grade_response(case, response_text)
        except ValueError as exc:
            print(c.red(f"Grader error on case '{case_id}': {exc}"), file=sys.stderr)
            return 2

        details = dict(grade.details)
        reason = grade.reason
        if is_missing:
            details["missing_answer"] = True
            reason = f"{reason} (case missing from answers file)"

        record: dict[str, Any] = {
            "case_id": case_id,
            "category": category,
            "title": title,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "response_text": response_text,
            "passed": grade.passed,
            "score": grade.score,
            "grader": grade.grader,
            "reason": reason,
            "details": details,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "error": None,
        }
        results.append(record)

        if not args.json_summary:
            badge = c.green("PASS") if grade.passed else c.red("FAIL")
            suffix = c.dim("  [missing]") if is_missing else ""
            print(
                f"  [{idx:>{len(str(total))}}/{total}] {badge}  "
                f"{case_id:<8} ({category:<16}){suffix}"
            )

    storage = EvalStorage(args.db)
    summary = storage.save_run(
        provider=provider,
        model=model,
        suite_name=suite_name,
        suite_path=str(args.suite),
        suite_version=suite_version,
        results=results,
    )

    report_path_str: str | None = None
    if not args.no_report:
        out = generate_report(storage=storage, output_path=args.report)
        report_path_str = str(out)

    if args.json_summary:
        output = dict(summary)
        output["db_path"] = str(storage.db_path)
        output["report_path"] = report_path_str
        print(json.dumps(output, indent=2))
    else:
        _print_scoreboard(summary, results, c, str(storage.db_path), report_path_str)

    return 0


def cmd_report(args: argparse.Namespace) -> int:
    storage = EvalStorage(args.db)
    out = generate_report(
        storage=storage,
        output_path=args.report,
        suite_name=args.suite_name,
    )
    print(f"Generated HTML report: {out}")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    use_color = sys.stdout.isatty() and not args.no_color and not os.environ.get("NO_COLOR")
    c = _Colors(enabled=use_color)
    storage = EvalStorage(args.db)
    runs = storage.list_runs(limit=args.limit)
    if not runs:
        print(f"No runs found in {storage.db_path}.")
        return 0

    header = f"{'ID':>4}  {'PROVIDER':<11} {'MODEL':<30} {'PASS %':>7} {'SCORE':>7} {'AVG':>8} {'P95':>8} {'TOKENS':>8}"
    print(c.bold(header))
    print("-" * len(header))
    for run in runs:
        pct = float(run["pass_rate"])
        model = str(run["model"])
        if len(model) > 30:
            model = model[:27] + "..."
        score = f"{run['passed_cases']}/{run['total_cases']}"
        print(
            f"{run['id']:>4}  {run['provider']:<11} {model:<30} "
            f"{_tone_pct(pct, c, width=6)} {score:>7} "
            f"{_fmt_ms(float(run['avg_latency_ms'])):>8} "
            f"{_fmt_ms(float(run['p95_latency_ms'])):>8} "
            f"{int(run['total_tokens']):>8,}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalpulse",
        description="EvalPulse: Zero-dependency CLI framework for benchmarking Open-Weight LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"EvalPulse {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a benchmark suite against an LLM.")
    run_parser.add_argument(
        "--provider",
        required=True,
        choices=list_providers(),
        help="OpenAI-compatible provider (groq, openrouter, ollama).",
    )
    run_parser.add_argument("--model", required=True, help="Model identifier to evaluate.")
    run_parser.add_argument(
        "--suite",
        default="suites/core_benchmark.json",
        help="Path to benchmark suite JSON file (default: suites/core_benchmark.json).",
    )
    run_parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite database file (default: {DEFAULT_DB_PATH}).",
    )
    run_parser.add_argument(
        "--report",
        default=DEFAULT_REPORT_PATH,
        help=f"Output HTML report path (default: {DEFAULT_REPORT_PATH}).",
    )
    run_parser.add_argument(
        "--base-url",
        default=None,
        help="Optional override for the provider's OpenAI-compatible base URL.",
    )
    run_parser.add_argument(
        "--api-key",
        default=None,
        help="Optional API key override (defaults to provider environment variable).",
    )
    run_parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60).",
    )
    run_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional global temperature override for all cases.",
    )
    run_parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Max tokens per request (default: 1024; overrides suite per-case values).",
    )
    run_parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to sleep between benchmark cases (default: 0.0).",
    )
    run_parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating evalpulse_report.html after the run.",
    )
    run_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in terminal output.",
    )
    run_parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Output machine-readable JSON summary instead of formatted scoreboard.",
    )
    run_parser.set_defaults(func=cmd_run)

    export_parser = subparsers.add_parser(
        "export",
        help="Export a suite as a JSON template and readable prompt sheet for manual grading.",
    )
    export_parser.add_argument(
        "--suite",
        default="suites/core_benchmark.json",
        help="Path to benchmark suite JSON file (default: suites/core_benchmark.json).",
    )
    export_parser.add_argument(
        "--out",
        default="prompts_template.json",
        help="Output JSON template path (default: prompts_template.json).",
    )
    export_parser.add_argument(
        "--sheet",
        default=None,
        help="Optional output path for readable text prompt sheet (default: prompts_sheet.txt next to --out).",
    )
    export_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in terminal output.",
    )
    export_parser.set_defaults(func=cmd_export)

    grade_parser = subparsers.add_parser(
        "grade",
        help="Grade manually collected responses from a JSON answers file (no API key needed).",
    )
    grade_parser.add_argument("--model", required=True, help="Model label to record in results.")
    grade_parser.add_argument(
        "--provider",
        default="manual",
        help="Provider label to record in SQLite (default: manual).",
    )
    grade_parser.add_argument(
        "--suite",
        default="suites/core_benchmark.json",
        help="Path to benchmark suite JSON file (default: suites/core_benchmark.json).",
    )
    grade_parser.add_argument(
        "--answers",
        required=True,
        help="Path to filled answers JSON file (e.g., prompts_template.json).",
    )
    grade_parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite database file (default: {DEFAULT_DB_PATH}).",
    )
    grade_parser.add_argument(
        "--report",
        default=DEFAULT_REPORT_PATH,
        help=f"Output HTML report path (default: {DEFAULT_REPORT_PATH}).",
    )
    grade_parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating evalpulse_report.html after grading.",
    )
    grade_parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in terminal output.",
    )
    grade_parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Output machine-readable JSON summary instead of formatted scoreboard.",
    )
    grade_parser.set_defaults(func=cmd_grade)

    report_parser = subparsers.add_parser(
        "report", help="Regenerate HTML scoreboard from existing SQLite history."
    )
    report_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite DB path.")
    report_parser.add_argument("--report", default=DEFAULT_REPORT_PATH, help="HTML output path.")
    report_parser.add_argument(
        "--suite-name", default=None, help="Optional filter by benchmark suite name."
    )
    report_parser.set_defaults(func=cmd_report)

    history_parser = subparsers.add_parser(
        "history", help="Display historical benchmark runs from SQLite."
    )
    history_parser.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite DB path.")
    history_parser.add_argument("--limit", type=int, default=20, help="Max runs to show.")
    history_parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    history_parser.set_defaults(func=cmd_history)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
