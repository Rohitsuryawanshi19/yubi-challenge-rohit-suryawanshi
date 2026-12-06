"""Self-contained static HTML dashboard (inline CSS/JS/SVG, zero network, PII-safe)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from voiceguard.models import Verdict
from voiceguard.redact import has_pii, redact_text
from voiceguard.rules import load_policies, resolve_policy_path


def _build_latency_histogram_svg(latencies_ms: list[float]) -> str:
    """Render an inline SVG latency histogram without external libraries."""
    if not latencies_ms:
        return "<svg width='600' height='120'><text x='16' y='60' fill='currentColor'>No latency samples</text></svg>"
    lo = min(latencies_ms)
    hi = max(latencies_ms)
    if hi <= lo:
        hi = lo + 1.0
    n_bins = 10
    width_per_bin = (hi - lo) / n_bins
    counts = [0] * n_bins
    for x in latencies_ms:
        idx = min(n_bins - 1, max(0, int((x - lo) / width_per_bin)))
        counts[idx] += 1
    max_c = max(counts) or 1

    w, h, pad_l, pad_b = 640, 170, 36, 28
    bar_w = (w - pad_l - 16) / n_bins
    bars = []
    for i, c in enumerate(counts):
        bh = ((h - pad_b - 16) * c) / max_c
        x = pad_l + i * bar_w + 2
        y = h - pad_b - bh
        edge_lo = lo + i * width_per_bin
        bars.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(4.0, bar_w - 4):.1f}' height='{bh:.1f}' rx='3' fill='var(--accent)' opacity='0.85'>"
            f"<title>{edge_lo:.2f}-{edge_lo + width_per_bin:.2f} ms: {c} calls</title></rect>"
            f"<text x='{x + bar_w / 2 - 2:.1f}' y='{h - 10}' font-size='10' text-anchor='middle' fill='var(--muted)'>{edge_lo:.1f}</text>"
        )
    return (
        f"<svg viewBox='0 0 {w} {h}' width='100%' height='{h}' role='img' aria-label='Latency histogram (ms)'>"
        f"{''.join(bars)}"
        f"<text x='{w / 2:.0f}' y='{h - 1}' font-size='10' text-anchor='middle' fill='var(--muted)'>Latency bucket lower bound (ms)</text>"
        f"</svg>"
    )


def write_html_report(
    verdicts: list[Verdict],
    metrics: dict[str, Any],
    out_path: str | Path,
    latencies_ms: list[float] | None = None,
    policy_path: str | Path | None = None,
    profile: str | None = None,
) -> Path:
    """Render self-contained static HTML dashboard verified free of raw PII (I3)."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_policy = resolve_policy_path(profile=profile, policy_path=policy_path)
    policy_map = load_policies(resolved_policy).get("policy_map", {})
    reg_map = {pid: str(cfg.get("regulation_ref", "")) for pid, cfg in policy_map.items()}

    sc = metrics.get("status_counts", {})
    sev = metrics.get("severity_counts", {})
    lat = metrics.get("latency_ms", {})
    env = metrics.get("environment", {})
    eval_block = metrics.get("evaluation", {})
    per_policy = eval_block.get("per_policy", {})
    cal = metrics.get("calibration", {})
    bm = metrics.get("business_metrics", {})
    bm_counts = bm.get("tier_resolved_counts", {})
    bm_shares = bm.get("tier_resolved_shares", {})

    policy_rows = ""
    for pid, vals in per_policy.items():
        reg = reg_map.get(pid, "")
        policy_rows += (
            f"<tr><td>{html.escape(pid)}</td>"
            f"<td>{html.escape(reg or '-')}</td>"
            f"<td>{vals['precision']:.4f}</td>"
            f"<td>{vals['recall']:.4f}</td>"
            f"<td>{vals['f1']:.4f}</td>"
            f"<td>{vals['support']}</td>"
            f"<td>{vals['tp']} / {vals['fp']} / {vals['fn']} / {vals['tn']}</td></tr>\n"
        )

    sev_total = max(1, sum(sev.values()))
    sev_bars = ""
    for level in ("CRITICAL", "HIGH", "MED", "LOW"):
        cnt = sev.get(level, 0)
        pct = (cnt * 100.0) / sev_total
        sev_bars += (
            f"<div class='sev-row'><span>{level} ({cnt})</span>"
            f"<div class='bar-bg'><div class='bar-fill {level.lower()}' style='width:{pct:.1f}%'></div></div></div>"
        )

    cal_rows = ""
    for row in cal.get("reliability", []):
        cal_rows += (
            f"<tr><td>{html.escape(str(row['bin']))}</td><td>{row['count']}</td>"
            f"<td>{row['mean_prob']:.4f}</td><td>{row['emp_pos_rate']:.4f}</td></tr>\n"
        )

    drill_items = []
    for v in verdicts:
        if v.status == "clean" and len(drill_items) >= 25:
            continue
        if len(drill_items) >= 120:
            break
        pols = []
        for viol in v.violations:
            reg = viol.regulation_ref or reg_map.get(viol.policy_id, "")
            reg_suffix = f"; {reg}" if reg else ""
            pols.append(f"{viol.policy_id} ({viol.severity}, T{viol.tier}, p={viol.confidence:.2f}{reg_suffix})")
        ev_texts = []
        for viol in v.violations:
            for tidx in viol.evidence_turns[:2]:
                if 0 <= tidx < len(v.redacted_turns):
                    t = v.redacted_turns[tidx]
                    ev_texts.append(f"[{tidx} {t.speaker}] {redact_text(t.text)}")
        if not ev_texts and v.redacted_turns:
            ev_texts = [f"[0 {v.redacted_turns[0].speaker}] {redact_text(v.redacted_turns[0].text)}"]
        joined_ev = " | ".join(ev_texts)
        if has_pii(joined_ev):
            joined_ev = "[REDACTED]"
        drill_items.append(
            {
                "call_id": v.call_id,
                "status": v.status,
                "policies": ", ".join(pols) or (v.review_reason or "clean"),
                "evidence": joined_ev[:220],
            }
        )

    hist_svg = _build_latency_histogram_svg(latencies_ms or [])
    drill_json = json.dumps(drill_items).replace("</", "<\\/")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>VoiceGuard Audit Dashboard</title>
<style>
  :root {{
    --bg:#0b1020; --card:#131b31; --fg:#e6ecf5; --muted:#93a4c3; --border:#253252;
    --accent:#38bdf8; --ok:#22c55e; --bad:#ef4444; --warn:#f59e0b;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg:#f5f7fb; --card:#ffffff; --fg:#0f172a; --muted:#475569; --border:#dbe2ee; --accent:#0284c7; }}
  }}
  :root[data-theme="light"] {{ --bg:#f5f7fb; --card:#ffffff; --fg:#0f172a; --muted:#475569; --border:#dbe2ee; --accent:#0284c7; }}
  :root[data-theme="dark"] {{ --bg:#0b1020; --card:#131b31; --fg:#e6ecf5; --muted:#93a4c3; --border:#253252; --accent:#38bdf8; }}
  body {{ font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--fg); margin:0; padding:24px; line-height:1.45; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }}
  button, input, select {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:6px 10px; font-size:13px; }}
  h1,h2 {{ margin:0 0 10px; font-weight:600; }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin:16px 0 24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .label {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
  .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .two-col {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; margin-bottom:24px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; margin-bottom:24px; }}
  th,td {{ text-align:left; padding:9px 12px; border-bottom:1px solid var(--border); font-size:13px; vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; }}
  .sev-row {{ margin:8px 0; font-size:13px; }}
  .bar-bg {{ background:var(--border); border-radius:6px; height:10px; margin-top:4px; overflow:hidden; }}
  .bar-fill {{ height:100%; }}
  .bar-fill.critical {{ background:#ef4444; }} .bar-fill.high {{ background:#f97316; }}
  .bar-fill.med {{ background:#eab308; }} .bar-fill.low {{ background:#38bdf8; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .clean {{ background:rgba(34,197,94,.16); color:var(--ok); }}
  .violation {{ background:rgba(239,68,68,.16); color:var(--bad); }}
  .needs_review {{ background:rgba(245,158,11,.16); color:var(--warn); }}
  .controls {{ display:flex; gap:8px; margin-bottom:10px; flex-wrap:wrap; }}
</style>
</head>
<body>
  <div class="topbar">
    <h1>VoiceGuard — Safety &amp; Invariant Audit Report</h1>
    <button id="themeBtn" type="button">Toggle Light/Dark</button>
  </div>
  <div class="meta">OS: {html.escape(str(env.get('os', 'n/a')))} | Python {html.escape(str(env.get('python_version', 'n/a')))} | CPUs: {env.get('cpu_count', 'n/a')} | Workers: {env.get('workers', 'n/a')} | Profile: {html.escape(str(metrics.get('profile', profile or 'default')))} | Elapsed: {metrics.get('elapsed_s', 0)}s</div>
  <div class="grid">
    <div class="card"><div class="label">Total Calls</div><div class="val">{metrics.get('total_calls', 0):,}</div></div>
    <div class="card"><div class="label">Clean / Violation / Review</div><div class="val">{sc.get('clean',0):,} / {sc.get('violation',0):,} / {sc.get('needs_review',0):,}</div></div>
    <div class="card"><div class="label">Throughput &amp; 100k/day</div><div class="val">{metrics.get('throughput_calls_per_sec', 0)} /s ({metrics.get('requirement_100k_per_day_factor', 0)}x)</div></div>
    <div class="card"><div class="label">Latency p50 / p95 / p99</div><div class="val">{lat.get('p50', 0)} / {lat.get('p95', 0)} / {lat.get('p99', 0)} ms</div></div>
    <div class="card"><div class="label">Macro F1</div><div class="val">{eval_block.get('macro_f1', 'n/a')}</div></div>
    <div class="card"><div class="label">Tier 2 ECE</div><div class="val">{cal.get('overall_ece', 'n/a')}</div></div>
  </div>
  <div class="two-col">
    <div class="card"><h2>Severity Distribution</h2>{sev_bars}</div>
    <div class="card"><h2>Per-Call Latency Histogram (ms)</h2>{hist_svg}</div>
  </div>
  <div class="card" style="margin-bottom:24px;">
    <h2>Business &amp; Cost Efficiency (Tier Resolution)</h2>
    <div class="grid" style="margin:10px 0 8px;">
      <div class="card"><div class="label">Resolved at Tier 1 (Rules)</div><div class="val">{bm_shares.get('tier1', 0.0)*100:.2f}% ({bm_counts.get('tier1', 0):,})</div></div>
      <div class="card"><div class="label">Resolved at Tier 2 (ML)</div><div class="val">{bm_shares.get('tier2', 0.0)*100:.2f}% ({bm_counts.get('tier2', 0):,})</div></div>
      <div class="card"><div class="label">Resolved at Tier 3 (Judge)</div><div class="val">{bm_shares.get('tier3', 0.0)*100:.2f}% ({bm_counts.get('tier3', 0):,})</div></div>
      <div class="card"><div class="label">Est. Cost / 1,000 Calls</div><div class="val">${bm.get('estimated_cost_per_1k_calls_usd', 0.0):.4f}</div></div>
    </div>
    <div class="meta" style="margin-bottom:0;"><strong>Cost Assumption:</strong> {html.escape(str(bm.get('assumption_note', 'n/a')))}</div>
  </div>
  {"<h2>Per-Policy Metrics</h2><table><thead><tr><th>Policy</th><th>Regulation Ref</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th><th>TP / FP / FN / TN</th></tr></thead><tbody>" + policy_rows + "</tbody></table>" if policy_rows else ""}
  {"<h2>Calibration Reliability Table</h2><table><thead><tr><th>Confidence Bin</th><th>Count</th><th>Mean Prob</th><th>Empirical Rate</th></tr></thead><tbody>" + cal_rows + "</tbody></table>" if cal_rows else ""}
  <h2>Violation Drill-Down (Redacted Evidence)</h2>
  <div class="controls">
    <select id="statusFilter"><option value="">All statuses</option><option value="violation">violation</option><option value="needs_review">needs_review</option><option value="clean">clean</option></select>
    <input id="searchBox" type="search" placeholder="Filter call_id or policy..." />
  </div>
  <table>
    <thead><tr><th>Call ID</th><th>Status</th><th>Findings</th><th>Redacted Evidence</th></tr></thead>
    <tbody id="drillBody"></tbody>
  </table>
<script>
const ROWS = {drill_json};
const body = document.getElementById('drillBody');
const statusEl = document.getElementById('statusFilter');
const searchEl = document.getElementById('searchBox');
function esc(s) {{ return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function render() {{
  const st = statusEl.value, q = searchEl.value.toLowerCase();
  const filtered = ROWS.filter(r => (!st || r.status === st) && (!q || r.call_id.toLowerCase().includes(q) || r.policies.toLowerCase().includes(q)));
  body.innerHTML = filtered.map(r => `<tr><td><code>${{esc(r.call_id)}}</code></td><td><span class="badge ${{esc(r.status)}}">${{esc(r.status)}}</span></td><td>${{esc(r.policies)}}</td><td>${{esc(r.evidence)}}</td></tr>`).join('');
}}
statusEl.addEventListener('change', render);
searchEl.addEventListener('input', render);
document.getElementById('themeBtn').addEventListener('click', () => {{
  const cur = document.documentElement.getAttribute('data-theme');
  document.documentElement.setAttribute('data-theme', cur === 'light' ? 'dark' : 'light');
}});
render();
</script>
</body>
</html>
"""
    if has_pii(doc):
        raise ValueError("Invariant I3 violated: raw PII detected in HTML report output.")
    target.write_text(doc, encoding="utf-8")
    return target
