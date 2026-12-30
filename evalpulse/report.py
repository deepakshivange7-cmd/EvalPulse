"""Self-contained dark-mode HTML scoreboard generator for EvalPulse."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from pathlib import Path
from typing import Any

from evalpulse.storage import EvalStorage

DEFAULT_REPORT_PATH = "evalpulse_report.html"

CATEGORY_ORDER = ["accuracy", "json_schema", "hallucination", "prompt_injection"]
CATEGORY_LABELS = {
    "accuracy": "Accuracy",
    "json_schema": "JSON Schema",
    "hallucination": "Hallucination",
    "prompt_injection": "Prompt Injection",
}


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category.replace("_", " ").title())


def _score_class(pct: float) -> str:
    if pct >= 85.0:
        return "good"
    if pct >= 60.0:
        return "warn"
    return "bad"


def _fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f}ms"


def _fmt_timestamp(iso_ts: str) -> str:
    if not iso_ts:
        return "-"
    return iso_ts.replace("T", " ").replace("+00:00", " UTC")


def _collect_categories(runs: list[dict[str, Any]]) -> list[str]:
    present: set[str] = set()
    for run in runs:
        present.update(run.get("category_stats", {}).keys())
    ordered = [c for c in CATEGORY_ORDER if c in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _build_kpi_cards(
    latest_runs: list[dict[str, Any]], all_runs: list[dict[str, Any]]
) -> str:
    if not latest_runs:
        return ""
    top_run = latest_runs[0]
    fastest_run = min(latest_runs, key=lambda r: float(r.get("avg_latency_ms", 0.0)))
    total_cases_graded = sum(int(r.get("total_cases", 0)) for r in all_runs)

    return f"""
    <section class="kpis">
      <div class="kpi-card">
        <div class="kpi-label">Top Model</div>
        <div class="kpi-value mono">{_esc(top_run['model'])}</div>
        <div class="kpi-sub">{_esc(top_run['provider'])} &middot; {top_run['pass_rate']:.1f}% pass rate</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Best Pass Rate</div>
        <div class="kpi-value {_score_class(float(top_run['pass_rate']))}">{top_run['pass_rate']:.1f}%</div>
        <div class="kpi-sub">{top_run['passed_cases']}/{top_run['total_cases']} cases passed</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Fastest Avg Latency</div>
        <div class="kpi-value accent">{_fmt_ms(float(fastest_run['avg_latency_ms']))}</div>
        <div class="kpi-sub mono">{_esc(fastest_run['model'])} (P95 {_fmt_ms(float(fastest_run['p95_latency_ms']))})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Models / Runs</div>
        <div class="kpi-value">{len(latest_runs)} / {len(all_runs)}</div>
        <div class="kpi-sub">{total_cases_graded} total case evaluations</div>
      </div>
    </section>
    """


def _build_comparison_table(
    latest_runs: list[dict[str, Any]], categories: list[str]
) -> str:
    if not latest_runs:
        return """
        <section class="card empty">
          <h2>No benchmark runs recorded yet</h2>
          <p>Run <code>python3 cli.py run --provider groq --model llama-3.1-8b-instant</code> to populate this scoreboard.</p>
        </section>
        """

    cat_headers = "".join(
        f'<th class="num">{_esc(_category_label(cat))}</th>' for cat in categories
    )

    rows_html: list[str] = []
    for idx, run in enumerate(latest_runs, start=1):
        pct = float(run.get("pass_rate", 0.0))
        tone = _score_class(pct)
        cat_stats = run.get("category_stats", {})

        cat_cells: list[str] = []
        for cat in categories:
            stat = cat_stats.get(cat)
            if not stat:
                cat_cells.append('<td class="num muted">&mdash;</td>')
            else:
                cpct = float(stat["pass_rate"])
                ctone = _score_class(cpct)
                cat_cells.append(
                    f'<td class="num">'
                    f'<span class="pill {ctone}">{stat["passed"]}/{stat["total"]}</span>'
                    f'<div class="cell-sub">{cpct:.0f}%</div>'
                    f'</td>'
                )

        rank_cls = "rank gold" if idx == 1 else "rank"
        rows_html.append(
            f"""
            <tr>
              <td><span class="{rank_cls}">#{idx}</span></td>
              <td>
                <div class="model-name mono">{_esc(run['model'])}</div>
                <div class="model-meta">
                  <span class="provider-tag">{_esc(run['provider'])}</span>
                  <span class="muted">{_esc(run['suite_name'])}</span>
                </div>
              </td>
              <td>
                <div class="score-wrap">
                  <div class="score-top">
                    <strong class="{tone}">{pct:.1f}%</strong>
                    <span class="muted">{run['passed_cases']}/{run['total_cases']}</span>
                  </div>
                  <div class="bar-track">
                    <div class="bar-fill {tone}" style="width:{max(0.0, min(100.0, pct)):.1f}%"></div>
                  </div>
                </div>
              </td>
              {''.join(cat_cells)}
              <td class="num mono">{_fmt_ms(float(run['avg_latency_ms']))}</td>
              <td class="num mono">{_fmt_ms(float(run['p95_latency_ms']))}</td>
              <td class="num mono">{int(run['total_tokens']):,}</td>
            </tr>
            """
        )

    return f"""
    <section class="card">
      <div class="section-head">
        <div>
          <h2>Model Comparison Scoreboard</h2>
          <p class="muted">Latest run per provider/model pair, ranked by pass rate and average latency.</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Model</th>
              <th style="min-width:170px">Pass Rate</th>
              {cat_headers}
              <th class="num">Avg Latency</th>
              <th class="num">P95 Latency</th>
              <th class="num">Tokens</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>
    """


def _build_category_matrix(
    latest_runs: list[dict[str, Any]], categories: list[str]
) -> str:
    if not latest_runs or not categories:
        return ""

    cards: list[str] = []
    for cat in categories:
        bars: list[str] = []
        for run in latest_runs:
            stat = run.get("category_stats", {}).get(cat)
            if not stat:
                continue
            pct = float(stat["pass_rate"])
            tone = _score_class(pct)
            label = f"{run['model']} ({run['provider']})"
            bars.append(
                f"""
                <div class="cat-row">
                  <div class="cat-row-head">
                    <span class="mono truncate" title="{_esc(label)}">{_esc(run['model'])}</span>
                    <span class="{tone} mono">{pct:.0f}%</span>
                  </div>
                  <div class="bar-track thin">
                    <div class="bar-fill {tone}" style="width:{max(0.0, min(100.0, pct)):.1f}%"></div>
                  </div>
                </div>
                """
            )
        cards.append(
            f"""
            <div class="cat-card">
              <div class="cat-title">{_esc(_category_label(cat))}</div>
              {''.join(bars) if bars else '<p class="muted">No data</p>'}
            </div>
            """
        )

    return f"""
    <section class="card">
      <div class="section-head">
        <div>
          <h2>Category Breakdown</h2>
          <p class="muted">Side-by-side reliability comparison across evaluation dimensions.</p>
        </div>
      </div>
      <div class="cat-grid">
        {''.join(cards)}
      </div>
    </section>
    """


def _build_drilldown(latest_runs: list[dict[str, Any]], categories: list[str]) -> str:
    if not latest_runs:
        return ""

    cases_map: dict[str, dict[str, Any]] = {}
    for run in latest_runs:
        model_key = f"{run['provider']}::{run['model']}"
        for res in run.get("results", []):
            cid = str(res["case_id"])
            entry = cases_map.setdefault(
                cid,
                {
                    "case_id": cid,
                    "category": str(res["category"]),
                    "title": str(res.get("title", cid)),
                    "prompt": str(res.get("prompt", "")),
                    "system_prompt": res.get("system_prompt") or "",
                    "responses": {},
                },
            )
            entry["responses"][model_key] = res

    ordered_cases = sorted(
        cases_map.values(),
        key=lambda c: (
            categories.index(c["category"]) if c["category"] in categories else 99,
            c["case_id"],
        ),
    )

    cat_buttons = ['<button class="filter-btn active" data-cat-filter="all">All</button>']
    for cat in categories:
        cat_buttons.append(
            f'<button class="filter-btn" data-cat-filter="{_esc(cat)}">{_esc(_category_label(cat))}</button>'
        )

    case_blocks: list[str] = []
    for case in ordered_cases:
        responses = case["responses"]
        total_models = len(responses)
        passed_models = sum(1 for r in responses.values() if r.get("passed"))
        has_failure = passed_models < total_models
        status_attr = "has_fail" if has_failure else "all_pass"
        summary_tone = "good" if not has_failure else ("warn" if passed_models > 0 else "bad")

        sys_block = ""
        if case["system_prompt"]:
            sys_block = f"""
            <div class="prompt-box">
              <div class="box-label">System Prompt</div>
              <pre>{_esc(case['system_prompt'])}</pre>
            </div>
            """

        model_cards: list[str] = []
        for run in latest_runs:
            model_key = f"{run['provider']}::{run['model']}"
            res = responses.get(model_key)
            if res is None:
                continue
            if res.get("error"):
                badge = '<span class="status-badge bad">ERROR</span>'
                output_text = str(res["error"])
                card_tone = "card-bad"
            elif res.get("passed"):
                badge = '<span class="status-badge good">PASS</span>'
                output_text = str(res.get("response_text", ""))
                card_tone = "card-good"
            else:
                badge = '<span class="status-badge bad">FAIL</span>'
                output_text = str(res.get("response_text", ""))
                card_tone = "card-bad"

            reason = str(res.get("reason", ""))
            latency = _fmt_ms(float(res.get("latency_ms", 0.0)))
            tokens = int(res.get("total_tokens", 0))
            score = float(res.get("score", 0.0)) * 100.0

            model_cards.append(
                f"""
                <div class="model-resp {card_tone}">
                  <div class="resp-head">
                    <div>
                      <span class="mono resp-model">{_esc(run['model'])}</span>
                      <span class="provider-tag">{_esc(run['provider'])}</span>
                    </div>
                    {badge}
                  </div>
                  <div class="resp-meta mono">
                    <span>Score: {score:.0f}%</span>
                    <span>Latency: {latency}</span>
                    <span>Tokens: {tokens:,}</span>
                  </div>
                  <div class="resp-reason">{_esc(reason)}</div>
                  <pre class="resp-output">{_esc(output_text or "(empty response)")}</pre>
                </div>
                """
            )

        open_attr = " open" if has_failure else ""
        case_blocks.append(
            f"""
            <details class="case-item" data-category="{_esc(case['category'])}" data-status="{status_attr}"{open_attr}>
              <summary class="case-summary">
                <div class="case-left">
                  <span class="case-id mono">{_esc(case['case_id'])}</span>
                  <span class="cat-badge">{_esc(_category_label(case['category']))}</span>
                  <span class="case-title">{_esc(case['title'])}</span>
                </div>
                <span class="pill {summary_tone} mono">{passed_models}/{total_models} passed</span>
              </summary>
              <div class="case-body">
                {sys_block}
                <div class="prompt-box">
                  <div class="box-label">User Prompt</div>
                  <pre>{_esc(case['prompt'])}</pre>
                </div>
                <div class="resp-grid">
                  {''.join(model_cards)}
                </div>
              </div>
            </details>
            """
        )

    return f"""
    <section class="card">
      <div class="section-head">
        <div>
          <h2>Per-Case Drilldown</h2>
          <p class="muted">Inspect exact prompts, deterministic grader verdicts, and model outputs side-by-side.</p>
        </div>
        <div class="actions">
          <button class="filter-btn" id="expandAllBtn" type="button">Expand All</button>
          <button class="filter-btn" id="collapseAllBtn" type="button">Collapse All</button>
        </div>
      </div>
      <div class="filter-bar">
        <div class="filter-group" id="catFilters">
          {''.join(cat_buttons)}
        </div>
        <div class="filter-group" id="statusFilters">
          <button class="filter-btn active" data-status-filter="all">All Cases</button>
          <button class="filter-btn" data-status-filter="has_fail">Has Failures</button>
          <button class="filter-btn" data-status-filter="all_pass">All Passed</button>
        </div>
      </div>
      <div class="case-list" id="caseList">
        {''.join(case_blocks)}
      </div>
      <p class="muted empty-filter" id="emptyFilterMsg" hidden>No cases match the selected filters.</p>
    </section>
    """


def _build_history_table(all_runs: list[dict[str, Any]]) -> str:
    if not all_runs:
        return ""

    rows: list[str] = []
    for run in all_runs:
        pct = float(run.get("pass_rate", 0.0))
        tone = _score_class(pct)
        rows.append(
            f"""
            <tr>
              <td class="mono muted">#{run['id']}</td>
              <td class="mono">{_esc(run['run_uid'])}</td>
              <td><span class="provider-tag">{_esc(run['provider'])}</span></td>
              <td class="mono">{_esc(run['model'])}</td>
              <td class="muted">{_esc(run['suite_name'])}</td>
              <td class="num"><span class="{tone} mono">{pct:.1f}%</span> <span class="muted">({run['passed_cases']}/{run['total_cases']})</span></td>
              <td class="num mono">{_fmt_ms(float(run['avg_latency_ms']))}</td>
              <td class="num mono">{_fmt_ms(float(run['p95_latency_ms']))}</td>
              <td class="num mono">{int(run['total_tokens']):,}</td>
              <td class="num muted mono">{_esc(_fmt_timestamp(str(run['created_at'])))}</td>
            </tr>
            """
        )

    return f"""
    <section class="card">
      <div class="section-head">
        <div>
          <h2>Run History</h2>
          <p class="muted">Chronological log stored in SQLite (newest first).</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Run UID</th>
              <th>Provider</th>
              <th>Model</th>
              <th>Suite</th>
              <th class="num">Pass Rate</th>
              <th class="num">Avg</th>
              <th class="num">P95</th>
              <th class="num">Tokens</th>
              <th class="num">Timestamp</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
    </section>
    """


def render_html_report(
    latest_runs: list[dict[str, Any]],
    all_runs: list[dict[str, Any]],
    db_path: str = "",
) -> str:
    """Render a complete, self-contained dark-mode HTML scoreboard string."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    categories = _collect_categories(latest_runs)

    kpis_html = _build_kpi_cards(latest_runs, all_runs)
    comparison_html = _build_comparison_table(latest_runs, categories)
    matrix_html = _build_category_matrix(latest_runs, categories)
    drilldown_html = _build_drilldown(latest_runs, categories)
    history_html = _build_history_table(all_runs)
    db_note = f"Source: {_esc(db_path)} &middot; " if db_path else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvalPulse &mdash; Open-Weight LLM Scoreboard</title>
<style>
  :root {{
    --bg: #090d13;
    --surface: #111822;
    --surface-2: #0d131b;
    --border: #1e2a3a;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --good: #10b981;
    --good-bg: rgba(16, 185, 129, 0.14);
    --warn: #f59e0b;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --bad: #f43f5e;
    --bad-bg: rgba(244, 63, 94, 0.14);
    --sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--sans);
    background: radial-gradient(circle at top right, #122036 0%, var(--bg) 42%);
    color: var(--text);
    line-height: 1.5;
    min-height: 100vh;
  }}
  .container {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 28px 20px 56px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 24px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .logo {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #38bdf8, #6366f1);
    display: grid;
    place-items: center;
    font-family: var(--mono);
    font-weight: 800;
    font-size: 16px;
    color: #081018;
    box-shadow: 0 8px 24px rgba(56, 189, 248, 0.22);
  }}
  h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 4px; font-size: 16px; letter-spacing: -0.01em; }}
  p {{ margin: 0; }}
  .subtitle {{ color: var(--muted); font-size: 13px; }}
  .meta-pill {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 999px;
  }}
  .mono {{ font-family: var(--mono); }}
  .muted {{ color: var(--muted); }}
  .good {{ color: var(--good); }}
  .warn {{ color: var(--warn); }}
  .bad {{ color: var(--bad); }}
  .accent {{ color: var(--accent); }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  .kpi-value {{
    font-size: 22px;
    font-weight: 700;
    line-height: 1.25;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 20px;
  }}
  .card.empty {{ text-align: center; padding: 48px 20px; }}
  .card.empty code {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    padding: 3px 8px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
  }}
  .section-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 16px;
  }}
  .section-head p {{ font-size: 13px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{
    text-align: left;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 600;
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  td {{
    padding: 12px;
    border-bottom: 1px solid rgba(30, 42, 58, 0.7);
    vertical-align: middle;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr:hover {{ background: rgba(255, 255, 255, 0.02); }}
  .num {{ text-align: right; white-space: nowrap; }}
  .rank {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--muted);
  }}
  .rank.gold {{ color: #fbbf24; }}
  .model-name {{ font-weight: 600; font-size: 13px; }}
  .model-meta {{ display: flex; align-items: center; gap: 8px; margin-top: 3px; font-size: 12px; }}
  .provider-tag {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    padding: 1px 7px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.12);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.28);
  }}
  .pill {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .pill.good {{ background: var(--good-bg); color: var(--good); }}
  .pill.warn {{ background: var(--warn-bg); color: var(--warn); }}
  .pill.bad {{ background: var(--bad-bg); color: var(--bad); }}
  .cell-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; font-family: var(--mono); }}
  .score-wrap {{ min-width: 150px; }}
  .score-top {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 5px; font-family: var(--mono); }}
  .bar-track {{
    width: 100%;
    height: 8px;
    background: var(--surface-2);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(30, 42, 58, 0.8);
  }}
  .bar-track.thin {{ height: 6px; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-fill.good {{ background: var(--good); }}
  .bar-fill.warn {{ background: var(--warn); }}
  .bar-fill.bad {{ background: var(--bad); }}
  .cat-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px;
  }}
  .cat-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }}
  .cat-title {{
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    margin-bottom: 10px;
  }}
  .cat-row {{ margin-bottom: 10px; }}
  .cat-row:last-child {{ margin-bottom: 0; }}
  .cat-row-head {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 4px;
  }}
  .truncate {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .filter-group, .actions {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .filter-btn {{
    appearance: none;
    background: var(--surface-2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 11px;
    font-size: 12px;
    font-family: var(--sans);
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s, background 0.15s;
  }}
  .filter-btn:hover {{ color: var(--text); border-color: #334863; }}
  .filter-btn.active {{
    background: rgba(56, 189, 248, 0.14);
    color: var(--accent);
    border-color: rgba(56, 189, 248, 0.45);
  }}
  .case-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .case-item {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }}
  .case-summary {{
    list-style: none;
    cursor: pointer;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 14px;
    user-select: none;
  }}
  .case-summary::-webkit-details-marker {{ display: none; }}
  .case-summary:hover {{ background: rgba(255, 255, 255, 0.025); }}
  .case-left {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .case-id {{
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
  }}
  .cat-badge {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(148, 163, 184, 0.12);
    color: #cbd5e1;
  }}
  .case-title {{ font-size: 13px; font-weight: 600; }}
  .case-body {{
    padding: 14px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .prompt-box {{
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .box-label {{
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 5px;
    font-weight: 700;
  }}
  pre {{
    margin: 0;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
    color: #d6e0ea;
  }}
  .resp-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr));
    gap: 12px;
  }}
  .model-resp {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }}
  .model-resp.card-good {{ border-left: 3px solid var(--good); }}
  .model-resp.card-bad {{ border-left: 3px solid var(--bad); }}
  .resp-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .resp-model {{ font-size: 12px; font-weight: 700; margin-right: 6px; overflow-wrap: anywhere; }}
  .status-badge {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
    flex-shrink: 0;
  }}
  .status-badge.good {{ background: var(--good-bg); color: var(--good); }}
  .status-badge.bad {{ background: var(--bad-bg); color: var(--bad); }}
  .resp-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
  }}
  .resp-reason {{
    font-size: 12px;
    color: #cbd5e1;
    background: rgba(255, 255, 255, 0.03);
    border-radius: 6px;
    padding: 6px 8px;
    overflow-wrap: anywhere;
  }}
  .resp-output {{
    background: var(--bg);
    border: 1px solid rgba(30, 42, 58, 0.9);
    border-radius: 6px;
    padding: 8px 10px;
    max-height: 240px;
    overflow: auto;
    overflow-wrap: anywhere;
  }}
  .empty-filter {{ text-align: center; padding: 20px 0 4px; font-size: 13px; }}
  footer {{
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    margin-top: 16px;
  }}
</style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="logo">EP</div>
        <div>
          <h1>EvalPulse Scoreboard</h1>
          <div class="subtitle">Zero-dependency Open-Weight LLM benchmark report</div>
        </div>
      </div>
      <div class="meta-pill">Generated {generated_at}</div>
    </header>
    {kpis_html}
    {comparison_html}
    {matrix_html}
    {drilldown_html}
    {history_html}
    <footer>{db_note}EvalPulse v0.1.0 &middot; Deterministic offline grading</footer>
  </div>
<script>
(function () {{
  var activeCat = "all";
  var activeStatus = "all";
  var cases = Array.prototype.slice.call(document.querySelectorAll(".case-item"));
  var emptyMsg = document.getElementById("emptyFilterMsg");

  function applyFilters() {{
    var visible = 0;
    cases.forEach(function (el) {{
      var catOk = activeCat === "all" || el.getAttribute("data-category") === activeCat;
      var statusOk = activeStatus === "all" || el.getAttribute("data-status") === activeStatus;
      var show = catOk && statusOk;
      el.style.display = show ? "" : "none";
      if (show) visible += 1;
    }});
    if (emptyMsg) emptyMsg.hidden = visible > 0;
  }}

  function bindGroup(selector, attr, onSelect) {{
    var buttons = Array.prototype.slice.call(document.querySelectorAll(selector));
    buttons.forEach(function (btn) {{
      btn.addEventListener("click", function () {{
        buttons.forEach(function (b) {{ b.classList.remove("active"); }});
        btn.classList.add("active");
        onSelect(btn.getAttribute(attr));
        applyFilters();
      }});
    }});
  }}

  bindGroup("[data-cat-filter]", "data-cat-filter", function (val) {{ activeCat = val; }});
  bindGroup("[data-status-filter]", "data-status-filter", function (val) {{ activeStatus = val; }});

  var expandBtn = document.getElementById("expandAllBtn");
  var collapseBtn = document.getElementById("collapseAllBtn");
  if (expandBtn) {{
    expandBtn.addEventListener("click", function () {{
      cases.forEach(function (el) {{ if (el.style.display !== "none") el.open = true; }});
    }});
  }}
  if (collapseBtn) {{
    collapseBtn.addEventListener("click", function () {{
      cases.forEach(function (el) {{ el.open = false; }});
    }});
  }}
}})();
</script>
</body>
</html>
"""


def generate_report(
    storage: EvalStorage,
    output_path: str | Path = DEFAULT_REPORT_PATH,
    suite_name: str | None = None,
    history_limit: int = 50,
) -> Path:
    """Query SQLite storage and write the self-contained HTML scoreboard."""
    latest_runs = storage.get_latest_runs_by_model(suite_name=suite_name)
    all_runs = storage.list_runs(limit=history_limit, suite_name=suite_name)
    html_content = render_html_report(
        latest_runs=latest_runs,
        all_runs=all_runs,
        db_path=str(storage.db_path),
    )
    out = Path(output_path)
    if out.parent and str(out.parent) not in ("", "."):
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_content, encoding="utf-8")
    return out
