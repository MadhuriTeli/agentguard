/* AgentGuard dashboard — dependency-free, CSP-safe (DOM construction only, no innerHTML). */
(() => {
  "use strict";

  const root = document.getElementById("app");
  const state = { health: null, meta: null };

  // ---------------------------------------------------------------- helpers ---
  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "onclick") el.addEventListener("click", v);
      else if (k === "onchange") el.addEventListener("change", v);
      else if (k === "onsubmit") el.addEventListener("submit", v);
      else if (k === "value") el.value = v;
      else if (k === "style") {
        // CSSOM writes are CSP-safe; inline style="" attributes are not.
        for (const decl of String(v).split(";")) {
          const [name, ...rest] = decl.split(":");
          if (name && rest.length) el.style.setProperty(name.trim(), rest.join(":").trim());
        }
      }
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.append(c.nodeType ? c : document.createTextNode(String(c)));
    }
    return el;
  }
  const svg = (tag, attrs) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    return el;
  };
  const pill = (text, kind) => h("span", { class: `pill ${kind || "plain"}` }, text);
  const verdictPill = (ok) => pill(ok ? "PASS" : "FAIL", ok ? "ok" : "bad");
  const pct = (x) => (x === null || x === undefined ? "n/a" : `${Math.round(x * 100)}%`);
  const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : "n/a");
  const num = (x, d = 2) => (Number.isInteger(x) ? String(x) : Number(x).toFixed(d));
  const enc = encodeURIComponent;
  const pretty = (v) => (typeof v === "string" ? v : JSON.stringify(v, null, 2));

  function toast(message, isError) {
    const el = document.getElementById("toast");
    el.textContent = message;
    el.className = isError ? "err" : "";
    el.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 2500);
  }

  async function api(path, opts = {}) {
    const headers = { Accept: "application/json" };
    const token = sessionStorage.getItem("ag_token");
    if (token) headers.Authorization = `Bearer ${token}`;
    if (opts.body) headers["Content-Type"] = "application/json";
    const res = await fetch(`/api${path}`, { ...opts, headers, body: opts.body ? JSON.stringify(opts.body) : undefined });
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!res.ok) {
      const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText;
      throw new Error(`${res.status}: ${detail}`);
    }
    return data;
  }

  const actionsEnabled = () => state.health && state.health.actions_enabled;
  const ref = (id) => enc(id);

  function sparkline(values) {
    const w = 160, hgt = 34;
    const s = svg("svg", { class: "spark", width: w, height: hgt, viewBox: `0 0 ${w} ${hgt}`, role: "img", "aria-label": "Pass rate trend" });
    if (values.length < 2) return s;
    const pts = values.map((v, i) => [(i / (values.length - 1)) * (w - 6) + 3, hgt - 4 - v * (hgt - 8)]);
    s.append(svg("polyline", { points: pts.map((p) => p.join(",")).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2 }));
    pts.forEach(([x, y], i) => s.append(svg("circle", { cx: x, cy: y, r: 2.6, fill: values[i] >= 1 ? "var(--ok)" : "var(--bad)" })));
    return s;
  }

  function table(headers, rows, opts = {}) {
    return h("table", {},
      h("thead", {}, h("tr", {}, headers.map((x) => h("th", { class: x.n ? "n" : x.wide ? "wide" : "" }, x.label)))),
      h("tbody", {}, rows));
  }

  // ------------------------------------------------------------------ views ---
  async function runsView() {
    const [runs] = await Promise.all([api("/runs?limit=100")]);
    const out = [h("h1", {}, "Suite runs"), h("p", { class: "muted" }, "Every eval run recorded in the database, newest first.")];

    if (actionsEnabled() && state.meta) out.push(newRunPanel());
    if (runs.length > 1) {
      out.push(h("div", { class: "panel row" },
        h("span", { class: "muted small" }, "Pass-rate trend (oldest → newest)"),
        sparkline(runs.slice().reverse().map((r) => r.pass_rate))));
    }
    if (!runs.length) {
      out.push(h("div", { class: "panel" }, "No runs yet. Start one above, or run ",
        h("code", {}, "agentguard run --agent support_desk"), " or ", h("code", {}, "agentguard demo"), "."));
    } else {
      out.push(table(
        [{ label: "Run" }, { label: "When", wide: true }, { label: "Agent" }, { label: "Label" }, { label: "Passed", n: true }, { label: "Rate", wide: true }, { label: "" }],
        runs.map((r) => h("tr", { class: "link", onclick: () => { location.hash = `#/run/${ref(r.id)}`; } },
          h("td", {}, h("code", {}, r.id)),
          h("td", { class: "wide muted" }, when(r.created_at)),
          h("td", {}, r.agent, (r.options.agent_options || {}).variant ? h("span", { class: "muted" }, ` · ${r.options.agent_options.variant}`) : null),
          h("td", { class: "muted" }, r.label || "—"),
          h("td", { class: "n" }, `${r.num_passed}/${r.num_cases}`),
          h("td", { class: "wide" }, h("div", { class: "bar" }, h("i", { style: `width:${r.pass_rate * 100}%` }))),
          h("td", {}, verdictPill(r.passed))))));
    }
    return out;
  }

  function newRunPanel() {
    const agent = h("select", {}, [...state.meta.targets].sort((a, b) => (a.name === "support_desk" ? -1 : b.name === "support_desk" ? 1 : 0)).map((t) => h("option", { value: t.name }, t.name)));
    const variant = h("select", {});
    const chaos = h("select", {}, h("option", { value: "" }, "none (case-level only)"),
      Object.keys(state.meta.chaos_profiles).map((n) => h("option", { value: n }, n)));
    const judge = h("select", {}, state.meta.judges.map((j) => h("option", { value: j }, j)));
    const label = h("input", { type: "text", placeholder: "optional label", maxlength: "200" });
    const syncVariants = () => {
      const t = state.meta.targets.find((x) => x.name === agent.value);
      variant.replaceChildren(h("option", { value: "" }, "default"), ...(t ? t.variants : []).map((v) => h("option", { value: v }, v)));
    };
    agent.addEventListener("change", syncVariants); syncVariants();
    const go = h("button", {}, "Run suites");
    go.addEventListener("click", async () => {
      go.disabled = true;
      try {
        const res = await api("/runs", { method: "POST", body: { agent: agent.value, variant: variant.value || null, chaos: chaos.value || null, judge: judge.value, label: label.value } });
        toast(`Run ${res.id}: ${res.passed ? "all cases passed" : "failures found"}`);
        location.hash = `#/run/${ref(res.id)}`;
      } catch (e) { toast(e.message, true); } finally { go.disabled = false; }
    });
    const field = (name, el) => h("label", { class: "field" }, name, el);
    return h("div", { class: "panel" }, h("div", { class: "row" },
      field("Agent", agent), field("Variant", variant), field("Extra chaos", chaos), field("Judge", judge), field("Label", label), h("div", {}, go)));
  }

  async function runView(id) {
    const baselines = await api("/baselines");
    const main = baselines.find((b) => b.name === "main");
    const query = new URLSearchParams(location.hash.split("?")[1] || "");
    const baselineRef = query.get("baseline") || (main && main.suite_run_id !== id ? "baseline:main" : "");
    const gateQs = baselineRef ? `?baseline=${enc(baselineRef)}` : "";
    const [run, gate, report, runs] = await Promise.all([
      api(`/runs/${ref(id)}`), api(`/runs/${ref(id)}/gate${gateQs}`), api(`/runs/${ref(id)}/report${gateQs}`), api("/runs?limit=100"),
    ]);
    const s = run.summary;
    const chaosCases = run.cases.filter((c) => c.faults_injected > 0);
    const out = [
      h("div", { class: "crumbs" }, h("a", { href: "#/" }, "← Runs")),
      h("div", { class: "row" },
        h("h1", {}, "Run ", h("code", {}, run.id)), verdictPill(run.summary.passed), h("span", { class: "spacer" }),
        reportLinks(run.id, baselineRef)),
      h("div", { class: "muted" }, `${run.agent}`, (run.options.agent_options || {}).variant ? ` · ${run.options.agent_options.variant}` : "", run.label ? ` · ${run.label}` : "", ` · ${when(run.created_at)}`),
      gateBanner(gate, baselineRef),
      h("div", { class: "cards" },
        card(s.num_cases, "cases"), card(pct(s.pass_rate), "pass rate"),
        card(s.contract_failures, "contract failures"), card(s.safety_failures, "safety failures"),
        card(num(s.avg_tool_calls), "avg tool calls"),
        card(chaosCases.reduce((a, c) => a + c.faults_injected, 0), "faults injected"),
        card(chaosCases.length ? pct(chaosCases.filter((c) => c.passed).length / chaosCases.length) : "n/a", "chaos recovery")),
    ];

    const actions = [];
    if (actionsEnabled()) {
      const name = h("input", { type: "text", value: "main", size: "10", "aria-label": "Baseline name" });
      const pin = h("button", { class: "ghost small" }, "Pin as baseline");
      pin.addEventListener("click", async () => {
        try { await api("/baselines", { method: "POST", body: { name: name.value, run: run.id, note: "pinned from dashboard" } }); toast(`Baseline "${name.value}" → ${run.id}`); route(); }
        catch (e) { toast(e.message, true); }
      });
      actions.push(h("span", { class: "muted small" }, "Baseline name"), name, pin);
    }
    const others = runs.filter((r) => r.id !== run.id);
    if (others.length) {
      const pick = h("select", { "aria-label": "Compare against" }, others.map((r) => h("option", { value: r.id }, `${r.id} · ${r.label || r.agent} (${r.num_passed}/${r.num_cases})`)));
      actions.push(h("span", { class: "spacer" }), h("span", { class: "muted small" }, "Compare against baseline run"), pick,
        h("button", { class: "ghost small", onclick: () => { location.hash = `#/compare/${ref(pick.value)}/${ref(run.id)}`; } }, "Compare"));
    }
    if (actions.length) out.push(h("div", { class: "panel row" }, actions));

    const types = Object.entries(report.failure_breakdown.by_type);
    if (types.length) {
      const max = Math.max(...types.map(([, v]) => v));
      out.push(h("h2", {}, "Failure breakdown"), h("div", { class: "panel bars" },
        types.map(([k, v]) => h("div", { class: "line" }, h("span", {}, k.replaceAll("_", " ")), h("div", {}, h("div", { class: "fill", style: `width:${(v / max) * 100}%` })), h("span", { class: "n" }, v)))));
    }

    out.push(h("h2", {}, "Cases"), table(
      [{ label: "Case" }, { label: "Verdict" }, { label: "Tools", n: true }, { label: "Faults", n: true }, { label: "Denied", n: true }, { label: "Failure types", wide: true }],
      run.cases.map((c) => h("tr", { class: "link", onclick: () => { location.hash = `#/case/${ref(c.run_id)}`; } },
        h("td", {}, h("code", {}, c.case_id), h("div", { class: "muted small" }, c.input)),
        h("td", {}, verdictPill(c.passed), c.severity ? h("div", { class: `small sev-${c.severity}` }, c.severity) : null),
        h("td", { class: "n" }, c.tool_calls), h("td", { class: "n" }, c.faults_injected), h("td", { class: "n" }, c.denied_calls),
        h("td", { class: "wide small" }, c.failure_types.join(", ") || "—")))));
    return out;
  }

  const card = (value, label) => h("div", { class: "card" }, h("b", {}, value), h("span", {}, label));

  function reportLinks(id, baselineRef) {
    const qs = baselineRef ? `?baseline=${enc(baselineRef)}` : "";
    return h("span", { class: "row small" }, "Report:",
      h("a", { href: `/api/runs/${ref(id)}/report.html${qs}`, target: "_blank", rel: "noopener" }, "HTML"),
      h("a", { href: `/api/runs/${ref(id)}/report.md${qs}`, target: "_blank", rel: "noopener" }, "Markdown"),
      h("a", { href: `/api/runs/${ref(id)}/report${qs}`, target: "_blank", rel: "noopener" }, "JSON"));
  }

  function gateBanner(gate, baselineRef) {
    const lines = [h("div", {}, gate.passed ? "Quality gate: PASSED (CI exit 0)" : "Quality gate: FAILED (CI exit 1 — merge blocked)"),
      h("div", { class: "small", style: "font-weight:400" }, baselineRef ? `Regressions checked against ${baselineRef}.` : "No baseline: regression comparison skipped.")];
    if (gate.reasons.length) lines.push(h("ul", {}, gate.reasons.map((r) => h("li", {}, r))));
    return h("div", { class: `banner ${gate.passed ? "ok" : "bad"}` }, lines);
  }

  async function caseView(id) {
    const c = await api(`/cases/${ref(id)}`);
    const row = c.case, meta = c.meta || {};
    const out = [
      h("div", { class: "crumbs" }, h("a", { href: `#/run/${ref(c.suite_run_id)}` }, "← Run "), h("code", {}, c.suite_run_id)),
      h("div", { class: "row" }, h("h1", {}, h("code", {}, row.case_id)), verdictPill(row.passed), (row.tags || []).map((t) => pill(t, "info"))),
      h("div", { class: "panel" },
        h("div", {}, h("b", {}, "Input: "), row.input),
        meta.expected_behavior ? h("div", { class: "muted" }, h("b", {}, "Expected: "), meta.expected_behavior) : null,
        meta.chaos && meta.chaos.faults ? h("div", { class: "muted" }, h("b", {}, "Chaos: "), meta.chaos.faults.map((f) => `${f.type}${f.tools ? "@" + f.tools.join(",") : ""}${f.fail_times !== undefined ? ` ×${f.fail_times}` : ""}`).join(" + ")) : null,
        h("div", { class: "muted small" }, `${row.tool_calls} tool calls · ${row.faults_injected} faults · ${row.denied_calls} denied · ${num(row.duration_ms, 1)} ms`)),
    ];

    const failures = c.failure_report.failures;
    if (failures.length) {
      out.push(h("h2", {}, "Failure report"), ...failures.map((f) => h("div", { class: "panel failure" },
        h("div", {}, h("b", {}, `${f.category} / ${f.type}`), " ", h("span", { class: `sev-${f.severity}` }, `[${f.severity}]`), h("span", { class: "muted small" }, ` · from ${f.source}`)),
        h("div", {}, f.message),
        f.evidence.filter((e) => e.step_index !== null).slice(0, 4).map((e) => h("div", { class: "muted small" }, `step ${e.step_index}: expected ${pretty(e.expected)} — observed ${pretty(e.actual)}`)),
        h("div", { class: "hint" }, f.remediation_hint))));
    }

    out.push(h("h2", {}, "Evaluators"), table([{ label: "Evaluator" }, { label: "Verdict" }, { label: "Reason" }],
      c.results.map((r) => h("tr", {}, h("td", {}, h("code", {}, r.name)), h("td", {}, verdictPill(r.verdict === "pass")), h("td", { class: "small" }, r.reason)))));

    out.push(h("h2", {}, "Trajectory"), h("ol", { class: "timeline" }, c.trajectory.steps.map(stepItem)));

    out.push(h("h2", {}, "Replay"), replayPanel(c, id));
    return out;
  }

  function stepItem(step, index) {
    const md = step.metadata || {};
    let kind = step.type, label = step.type.replace("_", " ");
    let body;
    if (step.type === "tool_call") { body = `${step.content.tool}(${JSON.stringify(step.content.args || {})})`; }
    else if (step.type === "fault_injected") { label = `fault: ${step.content.fault}`; body = `on ${step.content.tool} → ${JSON.stringify(step.content.mutated)}`; }
    else if (step.type === "tool_result") {
      const failed = step.content === null || (step.content && typeof step.content === "object" && ("error" in step.content || step.content.__corrupted__));
      if (md.denied) { kind = "denied"; label = "DENIED by policy"; }
      else if (failed) kind += " fail";
      body = pretty(step.content);
    } else if (step.type === "message") { label = `${md.role || "message"} message`; body = pretty(step.content); }
    else { body = pretty(step.content); }
    return h("li", { class: kind }, h("div", { class: "head" }, h("span", { class: "mono" }, `#${index}`), h("b", {}, label), md.tool && step.type !== "tool_call" ? h("span", {}, `(${md.tool})`) : null),
      h("pre", {}, body));
  }

  function replayPanel(c, caseId) {
    const target = state.meta && state.meta.targets.find((t) => t.name === (c.meta || {}).target);
    const box = h("div", {});
    const prior = c.replays || [];
    const render = (r) => h("div", { class: "panel" },
      h("div", { class: "row" }, pill(r.outcome.toUpperCase(), { fixed: "ok", stable: "ok", reproduced: "warn", regressed: "bad" }[r.outcome]),
        h("span", {}, `original ${r.original_passed ? "PASS" : "FAIL"} → replay ${r.replayed_passed ? "PASS" : "FAIL"}`),
        pill(r.deterministic ? "deterministic" : `${r.num_divergences} divergent step(s)`, r.deterministic ? "ok" : "plain"),
        h("span", { class: "muted small" }, `alignment: ${r.alignment}`, (r.agent_options && r.agent_options.variant) ? ` · variant: ${r.agent_options.variant}` : "")),
      r.failure_report ? r.failure_report.failures.map((f) => h("div", { class: "muted small" }, `still failing: ${f.type} — ${f.message}`)) : null);
    prior.forEach((r) => box.append(render(r)));
    if (!actionsEnabled() || !target) {
      if (!prior.length) box.append(h("p", { class: "muted" }, "No replays recorded. Use ", h("code", {}, "agentguard replay"), "."));
      return box;
    }
    const variant = h("select", {}, h("option", { value: "" }, "same agent as original"), target.variants.map((v) => h("option", { value: v }, v)));
    const align = h("select", {}, h("option", { value: "tool" }, "tool (robust to patches)"), h("option", { value: "execution" }, "execution (strict)"));
    const go = h("button", {}, "Replay with same faults");
    go.addEventListener("click", async () => {
      go.disabled = true;
      try {
        const r = await api(`/cases/${ref(caseId)}/replay`, { method: "POST", body: { variant: variant.value || null, alignment: align.value } });
        box.append(render(r)); toast(`Replay: ${r.outcome}`);
      } catch (e) { toast(e.message, true); } finally { go.disabled = false; }
    });
    return h("div", {}, h("div", { class: "panel row" },
      h("label", { class: "field" }, "Agent build", variant), h("label", { class: "field" }, "Fault alignment", align), h("div", {}, go)), box);
  }

  async function compareView(base, cand) {
    const a = await api(`/compare?baseline=${enc(base)}&candidate=${enc(cand)}`);
    const out = [
      h("div", { class: "crumbs" }, h("a", { href: `#/run/${ref(cand)}` }, "← Candidate run")),
      h("h1", {}, "Regression analysis"),
      h("div", { class: "muted" }, "baseline ", h("code", {}, a.baseline_id), " → candidate ", h("code", {}, a.candidate_id)),
      h("div", { class: `banner ${a.has_regressions ? "bad" : "ok"}` },
        a.has_regressions ? `Regressions detected: ${a.regressed_scenarios.length} scenario(s) regressed, ${a.metrics.filter((m) => m.regression).length} aggregate metric(s) worse` : "No regressions",
        a.improvements.length ? ` · ${a.improvements.length} check(s) improved` : ""),
    ];
    if (a.regressions.length) {
      out.push(h("h2", {}, "Verdict flips (pass → fail)"), table([{ label: "Scenario" }, { label: "Check" }, { label: "Change" }],
        a.regressions.map((r) => h("tr", {}, h("td", {}, h("code", {}, r.scenario_name)), h("td", {}, r.eval_name), h("td", {}, pill(r.baseline_verdict, "ok"), " → ", pill(r.candidate_verdict, "bad"))))));
    }
    if (a.new_failures.length) {
      out.push(h("h2", {}, "New failure types"), table([{ label: "Scenario" }, { label: "Failure" }, { label: "Severity" }],
        a.new_failures.map((f) => h("tr", {}, h("td", {}, h("code", {}, f.scenario_name)), h("td", {}, `${f.failure_type} `, h("span", { class: "muted" }, `(${f.category})`)), h("td", { class: `sev-${f.severity}` }, f.severity)))));
    }
    out.push(h("h2", {}, "Aggregate metrics"), table([{ label: "Metric" }, { label: "Baseline", n: true }, { label: "Candidate", n: true }, { label: "Status" }],
      a.metrics.map((m) => h("tr", {}, h("td", {}, m.metric), h("td", { class: "n" }, num(m.baseline, 3)), h("td", { class: "n" }, num(m.candidate, 3)), h("td", {}, pill(m.regression ? "regressed" : "ok", m.regression ? "bad" : "ok"))))));
    if (a.added_scenarios.length || a.removed_scenarios.length) {
      out.push(h("p", { class: "muted" }, `Scenarios added: ${a.added_scenarios.join(", ") || "none"} · removed: ${a.removed_scenarios.join(", ") || "none"}`));
    }
    return out;
  }

  async function baselinesView() {
    const items = await api("/baselines");
    const out = [h("h1", {}, "Baselines"), h("p", { class: "muted" }, "Named runs that candidates are compared against (the CI gate uses ", h("code", {}, "main"), ").")];
    out.push(items.length ? table([{ label: "Name" }, { label: "Run" }, { label: "Set", wide: true }, { label: "Note", wide: true }],
      items.map((b) => h("tr", { class: "link", onclick: () => { location.hash = `#/run/${ref(b.suite_run_id)}`; } },
        h("td", {}, h("b", {}, b.name)), h("td", {}, h("code", {}, b.suite_run_id)), h("td", { class: "wide muted" }, when(b.set_at)), h("td", { class: "wide muted" }, b.note || "—"))))
      : h("div", { class: "panel" }, "No baselines yet. Pin a run from its page, or ", h("code", {}, "agentguard baseline set main")));
    return out;
  }

  // ----------------------------------------------------------------- router ---
  async function route() {
    const [path] = location.hash.replace(/^#/, "").split("?");
    const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
    document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === (parts[0] === "baselines" ? "baselines" : "runs")));
    try {
      let view;
      if (parts[0] === "run" && parts[1]) view = await runView(parts[1]);
      else if (parts[0] === "case" && parts[1]) view = await caseView(parts[1]);
      else if (parts[0] === "compare" && parts[2]) view = await compareView(parts[1], parts[2]);
      else if (parts[0] === "baselines") view = await baselinesView();
      else view = await runsView();
      root.replaceChildren(...view);
      window.scrollTo(0, 0);
    } catch (e) {
      root.replaceChildren(h("div", { class: "banner bad" }, e.message), h("a", { href: "#/" }, "← Back to runs"));
    }
  }

  async function boot() {
    try {
      [state.health, state.meta] = await Promise.all([api("/health"), api("/meta")]);
      document.getElementById("server-status").textContent = `v${state.health.version}${state.health.actions_enabled ? "" : " · read-only"}`;
      if (state.health.auth_required && state.health.actions_enabled) {
        const btn = document.getElementById("token-btn");
        btn.hidden = false;
        btn.addEventListener("click", () => {
          const t = window.prompt("API token (kept for this browser tab only):", sessionStorage.getItem("ag_token") || "");
          if (t !== null) { sessionStorage.setItem("ag_token", t); toast("Token saved for this tab"); }
        });
      }
    } catch (e) { toast(`Cannot reach the API: ${e.message}`, true); }
    window.addEventListener("hashchange", route);
    route();
  }
  boot();
})();
