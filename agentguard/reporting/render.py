"""Render a report model (see :func:`agentguard.reporting.model.build_report`)."""

from __future__ import annotations

import html
import time
from typing import Any


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(ts)) if ts else "n/a"


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    """GitHub-flavoured Markdown; suitable for a PR comment or ``$GITHUB_STEP_SUMMARY``."""
    s = report["summary"]
    run = report["run"]
    gate = report.get("gate")
    out: list[str] = [f"# {report['title']}", ""]
    if gate is not None:
        out += [f"## Quality gate: {'✅ PASSED' if gate['passed'] else '❌ FAILED'}", ""]
        out += [f"- {reason}" for reason in gate["reasons"]] if gate["reasons"] else []
        out += [""] if gate["reasons"] else []
    out += [
        f"**Run** `{run['id']}` · agent `{run['agent']}`"
        + (f" · label `{run['label']}`" if run["label"] else "")
        + f" · {_when(run['created_at'])}",
        "",
        "| Cases | Passed | Pass rate | Contract failures | Safety failures | Avg tool calls |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {s['num_cases']} | {s['num_passed']} | {_pct(s['pass_rate'])} | "
            f"{s['contract_failures']} | {s['safety_failures']} | {s['avg_tool_calls']:.2f} |"
        ),
        "",
    ]

    chaos = report["chaos"]
    if chaos["cases_with_faults"]:
        out += [
            "## Chaos & recovery",
            "",
            (
                f"{chaos['faults_injected']} fault(s) injected across {chaos['cases_with_faults']} "
                f"case(s); the agent recovered (case passed) in {chaos['recovered']} "
                f"({_pct(chaos['recovery_rate'])})."
            ),
            "",
        ]

    reg = report.get("regression")
    if reg is not None:
        base = report.get("baseline") or {}
        out += [
            f"## Regression analysis (vs baseline `{reg['baseline_id']}`)",
            "",
            f"{'❌ **Regressions detected**' if reg['has_regressions'] else '✅ No regressions'} — "
            f"{len(reg['regressed_scenarios'])} scenario(s) regressed, "
            f"{len(reg['improvements'])} check(s) improved"
            + (f", baseline pass rate {_pct(base.get('pass_rate'))}" if base else "")
            + ".",
            "",
        ]
        if reg["regressed_scenarios"]:
            out += [
                "**Regressed scenarios:** "
                + ", ".join(f"`{n}`" for n in reg["regressed_scenarios"]),
                "",
            ]
        if reg["new_failures"]:
            out += ["| Scenario | New failure | Severity |", "|---|---|---|"]
            out += [
                f"| `{f['scenario_name']}` | {f['failure_type']} ({f['category']}) | {f['severity']} |"
                for f in reg["new_failures"]
            ]
            out += [""]
        out += ["| Metric | Baseline | Candidate | Regression |", "|---|---:|---:|:---:|"]
        out += [
            f"| {m['metric']} | {m['baseline']:.3g} | {m['candidate']:.3g} | "
            f"{'❌' if m['regression'] else '✅'} |"
            for m in reg["metrics"]
        ]
        out += [""]
        if reg["added_scenarios"] or reg["removed_scenarios"]:
            out += [
                (
                    f"Scenarios added: {reg['added_scenarios'] or 'none'}; "
                    f"removed: {reg['removed_scenarios'] or 'none'}."
                ),
                "",
            ]

    out += [
        "## Cases",
        "",
        "| Case | Verdict | Tool calls | Faults | Denied | Failure types |",
        "|---|:---:|---:|---:|---:|---|",
    ]
    for row in report["cases"]:
        icon = "✅" if row["passed"] else "❌"
        out.append(
            f"| `{row['case_id']}` | {icon} | {row['tool_calls']} | {row['faults_injected']} | "
            f"{row['denied_calls']} | {_cell(', '.join(row['failure_types']) or '—')} |"
        )
    out.append("")

    if report["failures"]:
        out += ["## Failures", ""]
        for failure in report["failures"]:
            out += [f"### `{failure['case_id']}`", ""]
            for item in failure["failures"]:
                out += [
                    f"- **{item['category']} / {item['type']}** ({item['severity']}): {item['message']}",
                    f"  - _{item['remediation_hint']}_",
                ]
            out.append("")

    if report["replays"]:
        out += ["## Replays", "", "| Scenario | Outcome | Deterministic |", "|---|---|:---:|"]
        out += [
            f"| `{r.get('scenario_name', '')}` | {r.get('outcome', '')} | "
            f"{'yes' if r.get('deterministic') else 'no'} |"
            for r in report["replays"]
        ]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#fff;--line:#e7e5e4;--ok:#15803d;--bad:#b91c1c;
--okbg:#dcfce7;--badbg:#fee2e2;--warn:#b45309;--accent:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#0c0a09;--fg:#e7e5e4;--muted:#a8a29e;--card:#1c1917;
--line:#292524;--ok:#4ade80;--bad:#f87171;--okbg:#14532d;--badbg:#450a0a;--warn:#fbbf24;--accent:#60a5fa}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:32px 0 8px}
.muted{color:var(--muted)}code{font:13px ui-monospace,monospace;background:var(--line);padding:1px 5px;border-radius:4px}
.banner{padding:12px 16px;border-radius:8px;font-weight:600;margin:16px 0}
.banner.ok{background:var(--okbg);color:var(--ok)}.banner.bad{background:var(--badbg);color:var(--bad)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.card b{display:block;font-size:1.4rem}.card span{color:var(--muted);font-size:.8rem}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);font-size:.9rem;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:.78rem;text-transform:uppercase;letter-spacing:.03em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:.78rem;font-weight:600}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.bad{background:var(--badbg);color:var(--bad)}
.fail{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:8px;
padding:10px 14px;margin:10px 0}.fail li{margin:4px 0}.hint{color:var(--muted);font-style:italic}
.sev-critical{color:var(--bad);font-weight:700}.sev-high{color:var(--warn);font-weight:700}
@media (max-width:640px){.wide{display:none}}
"""


def _e(value: Any) -> str:
    return html.escape(str(value))


def render_html(report: dict[str, Any]) -> str:
    """A single self-contained HTML file (no scripts, no external assets)."""
    s = report["summary"]
    run = report["run"]
    gate = report.get("gate")
    reg = report.get("regression")
    chaos = report["chaos"]

    parts: list[str] = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{_e(report['title'])}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{_e(report['title'])}</h1>",
        f"<div class='muted'>Run <code>{_e(run['id'])}</code> · agent <code>{_e(run['agent'])}</code>"
        + (f" · label <code>{_e(run['label'])}</code>" if run["label"] else "")
        + f" · {_e(_when(run['created_at']))}</div>",
    ]
    if gate is not None:
        cls = "ok" if gate["passed"] else "bad"
        label = "Quality gate passed" if gate["passed"] else "Quality gate failed"
        reasons = "".join(f"<div>• {_e(r)}</div>" for r in gate["reasons"])
        parts.append(f"<div class='banner {cls}'>{label}{reasons}</div>")

    cards = [
        (s["num_cases"], "cases"),
        (_pct(s["pass_rate"]), "pass rate"),
        (s["contract_failures"], "contract failures"),
        (s["safety_failures"], "safety failures"),
        (f"{s['avg_tool_calls']:.2f}", "avg tool calls"),
        (chaos["faults_injected"], "faults injected"),
        (_pct(chaos["recovery_rate"]), "recovery rate"),
    ]
    parts.append("<div class='cards'>")
    parts += [f"<div class='card'><b>{_e(v)}</b><span>{_e(k)}</span></div>" for v, k in cards]
    parts.append("</div>")

    if reg is not None:
        verdict = "Regressions detected" if reg["has_regressions"] else "No regressions"
        cls = "bad" if reg["has_regressions"] else "ok"
        parts.append(
            f"<h2>Regression analysis <span class='muted'>vs baseline "
            f"<code>{_e(reg['baseline_id'])}</code></span></h2>"
            f"<div class='banner {cls}'>{verdict}: {len(reg['regressed_scenarios'])} scenario(s) "
            f"regressed, {len(reg['improvements'])} check(s) improved</div>"
        )
        if reg["new_failures"]:
            parts.append("<table><tr><th>Scenario</th><th>New failure</th><th>Severity</th></tr>")
            parts += [
                f"<tr><td><code>{_e(f['scenario_name'])}</code></td>"
                f"<td>{_e(f['failure_type'])} <span class='muted'>({_e(f['category'])})</span></td>"
                f"<td class='sev-{_e(f['severity'])}'>{_e(f['severity'])}</td></tr>"
                for f in reg["new_failures"]
            ]
            parts.append("</table>")
        parts.append(
            "<h2>Metrics</h2><table><tr><th>Metric</th><th class='n'>Baseline</th>"
            "<th class='n'>Candidate</th><th>Status</th></tr>"
        )
        parts += [
            f"<tr><td>{_e(m['metric'])}</td><td class='n'>{m['baseline']:.3g}</td>"
            f"<td class='n'>{m['candidate']:.3g}</td>"
            f"<td><span class='pill {'bad' if m['regression'] else 'ok'}'>"
            f"{'regressed' if m['regression'] else 'ok'}</span></td></tr>"
            for m in reg["metrics"]
        ]
        parts.append("</table>")

    parts.append(
        "<h2>Cases</h2><table><tr><th>Case</th><th>Verdict</th><th class='n'>Tools</th>"
        "<th class='n'>Faults</th><th class='n'>Denied</th><th class='wide'>Failure types</th></tr>"
    )
    for row in report["cases"]:
        pill = "ok" if row["passed"] else "bad"
        parts.append(
            f"<tr><td><code>{_e(row['case_id'])}</code><div class='muted'>{_e(row['input'])}</div></td>"
            f"<td><span class='pill {pill}'>{_e(row['verdict'])}</span></td>"
            f"<td class='n'>{row['tool_calls']}</td><td class='n'>{row['faults_injected']}</td>"
            f"<td class='n'>{row['denied_calls']}</td>"
            f"<td class='wide'>{_e(', '.join(row['failure_types']) or '—')}</td></tr>"
        )
    parts.append("</table>")

    if report["failures"]:
        parts.append("<h2>Failures</h2>")
        for failure in report["failures"]:
            items = "".join(
                f"<li><b>{_e(i['category'])} / {_e(i['type'])}</b> "
                f"<span class='sev-{_e(i['severity'])}'>[{_e(i['severity'])}]</span> {_e(i['message'])}"
                f"<div class='hint'>{_e(i['remediation_hint'])}</div></li>"
                for i in failure["failures"]
            )
            parts.append(
                f"<div class='fail'><code>{_e(failure['case_id'])}</code><ul>{items}</ul></div>"
            )

    if report["replays"]:
        parts.append(
            "<h2>Replays</h2><table><tr><th>Scenario</th><th>Outcome</th><th>Deterministic</th></tr>"
        )
        parts += [
            f"<tr><td><code>{_e(r.get('scenario_name', ''))}</code></td><td>{_e(r.get('outcome', ''))}</td>"
            f"<td>{'yes' if r.get('deterministic') else 'no'}</td></tr>"
            for r in report["replays"]
        ]
        parts.append("</table>")

    parts.append("</main></body></html>")
    return "".join(parts)
