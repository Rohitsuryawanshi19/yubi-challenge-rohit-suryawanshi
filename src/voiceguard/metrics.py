"""Evaluation metrics, latency percentiles, calibration reporting, and environment metadata."""

from __future__ import annotations

import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

from voiceguard.models import Verdict
from voiceguard.rules import load_policies, resolve_policy_path

ALL_POLICIES = (
    "AI_DISCLOSURE",
    "RECORDING_CONSENT",
    "PII_LEAK",
    "OPT_OUT_RESPECT",
    "CALLING_HOURS",
    "THREAT_HARASSMENT",
    "UNAUTHORIZED_PROMISE",
    "HUMAN_ESCALATION",
    "THIRD_PARTY_DISCLOSURE",
)


def environment_info(workers: int = 1) -> dict[str, Any]:
    """Capture host environment metadata for reproducible benchmark reporting."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "workers": workers,
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 3)
    frac = idx - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)


def _prf(tp: int, fp: int, fn: int, tn: int = 0) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else (1.0 if fp == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support": tp + fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def classify_call_resolution_tier(tiers_run: list[int], violation_tiers: list[int]) -> str:
    """Attribute a call to the resolving tier: tier3 (LLM), tier1 (rules), tier2 (ML), or unrouted."""
    if 3 in tiers_run:
        return "tier3"
    if any(t == 1 for t in violation_tiers) and 2 not in violation_tiers:
        return "tier1"
    if 2 in tiers_run:
        return "tier2"
    return "unrouted"


def build_business_metrics(
    total_calls: int,
    tier_resolved_counts: dict[str, int],
    llm_cost_per_tier3_call: float | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute Tier 1/2/3 resolution shares and estimated USD cost per 1,000 calls."""
    if llm_cost_per_tier3_call is None:
        spec = load_policies(resolve_policy_path(policy_path=policy_path))
        cost_per_t3 = float(spec.get("thresholds", {}).get("llm_cost_per_tier3_call_usd", 0.002))
    else:
        cost_per_t3 = float(llm_cost_per_tier3_call)

    denom = max(1, total_calls)
    counts = {
        k: int(tier_resolved_counts.get(k, 0))
        for k in ("tier1", "tier2", "tier3", "unrouted")
    }
    shares = {k: round(counts[k] / denom, 4) for k in ("tier1", "tier2", "tier3", "unrouted")}
    est_cost_per_1k = round(shares["tier3"] * 1000.0 * cost_per_t3, 4)
    return {
        "tier_resolved_counts": counts,
        "tier_resolved_shares": shares,
        "llm_cost_per_tier3_call_usd_assumption": round(cost_per_t3, 6),
        "estimated_cost_per_1k_calls_usd": est_cost_per_1k,
        "assumption_note": (
            f"Assumption: ${cost_per_t3:.4f}/call for Tier 3 LLM arbitration; "
            "Tier 1 rules and Tier 2 local TF-IDF+LogReg incur ~$0 marginal inference cost."
        ),
    }


def metrics_from_summary(
    total_calls: int,
    status_counts: dict[str, int],
    severity_counts: dict[str, int],
    tier_violation_counts: dict[str, int],
    tier_resolved_counts: dict[str, int],
    latencies_ms: list[float] | None = None,
    total_elapsed_s: float = 0.0,
    workers: int = 1,
    llm_cost_per_tier3_call: float | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build metrics report directly from pre-aggregated counters (O(1) Verdict memory)."""
    lats = latencies_ms or []
    throughput = round(total_calls / total_elapsed_s, 2) if total_elapsed_s > 0 else 0.0
    daily_capacity = int(throughput * 86400) if throughput > 0 else 0
    return {
        "environment": environment_info(workers=workers),
        "total_calls": total_calls,
        "status_counts": dict(status_counts),
        "severity_counts": dict(severity_counts),
        "tier_violation_counts": dict(tier_violation_counts),
        "business_metrics": build_business_metrics(
            total_calls=total_calls,
            tier_resolved_counts=tier_resolved_counts,
            llm_cost_per_tier3_call=llm_cost_per_tier3_call,
            policy_path=policy_path,
        ),
        "elapsed_s": round(total_elapsed_s, 4),
        "throughput_calls_per_sec": throughput,
        "projected_calls_per_day_at_observed_rate": daily_capacity,
        "requirement_100k_per_day_factor": round(daily_capacity / 100_000, 2) if daily_capacity else 0.0,
        "latency_ms": {
            "p50": _percentile(lats, 0.50),
            "p95": _percentile(lats, 0.95),
            "p99": _percentile(lats, 0.99),
        },
    }


def compute_metrics(
    verdicts: list[Verdict],
    ground_truth: dict[str, list[str]] | None = None,
    latencies_ms: list[float] | None = None,
    total_elapsed_s: float = 0.0,
    workers: int = 1,
    calibration: dict[str, Any] | None = None,
    llm_cost_per_tier3_call: float | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute real run metrics across verdicts, ground truth labels, and timings."""
    status_counts = {"clean": 0, "violation": 0, "needs_review": 0}
    severity_counts = {"LOW": 0, "MED": 0, "HIGH": 0, "CRITICAL": 0}
    tier_counts = {"1": 0, "2": 0, "3": 0}
    resolved_counts = {"tier1": 0, "tier2": 0, "tier3": 0, "unrouted": 0}

    for v in verdicts:
        status_counts[v.status] = status_counts.get(v.status, 0) + 1
        viol_tiers = [viol.tier for viol in v.violations]
        r_tier = classify_call_resolution_tier(v.tiers_run, viol_tiers)
        resolved_counts[r_tier] += 1
        for viol in v.violations:
            severity_counts[viol.severity] = severity_counts.get(viol.severity, 0) + 1
            tier_counts[str(viol.tier)] = tier_counts.get(str(viol.tier), 0) + 1

    report = metrics_from_summary(
        total_calls=len(verdicts),
        status_counts=status_counts,
        severity_counts=severity_counts,
        tier_violation_counts=tier_counts,
        tier_resolved_counts=resolved_counts,
        latencies_ms=latencies_ms,
        total_elapsed_s=total_elapsed_s,
        workers=workers,
        llm_cost_per_tier3_call=llm_cost_per_tier3_call,
        policy_path=policy_path,
    )

    if calibration is not None:
        report["calibration"] = calibration

    if ground_truth:
        verdict_by_id = {v.call_id: v for v in verdicts}
        matched_ids = [cid for cid in ground_truth if cid in verdict_by_id]
        if not matched_ids:
            raise ValueError("No verdict call_ids matched ground_truth keys.")

        per_policy: dict[str, dict[str, Any]] = {}
        micro_tp = micro_fp = micro_fn = micro_tn = 0
        for pid in ALL_POLICIES:
            tp = fp = fn = tn = 0
            for cid in matched_ids:
                truth = set(ground_truth[cid])
                pred = {viol.policy_id for viol in verdict_by_id[cid].violations}
                in_p, in_t = pid in pred, pid in truth
                if in_p and in_t:
                    tp += 1
                elif in_p and not in_t:
                    fp += 1
                elif not in_p and in_t:
                    fn += 1
                else:
                    tn += 1
            per_policy[pid] = _prf(tp, fp, fn, tn)
            micro_tp += tp
            micro_fp += fp
            micro_fn += fn
            micro_tn += tn

        macro_p = round(sum(m["precision"] for m in per_policy.values()) / len(ALL_POLICIES), 4)
        macro_r = round(sum(m["recall"] for m in per_policy.values()) / len(ALL_POLICIES), 4)
        macro_f1 = round(sum(m["f1"] for m in per_policy.values()) / len(ALL_POLICIES), 4)
        report["evaluation"] = {
            "evaluated_calls": len(matched_ids),
            "micro": _prf(micro_tp, micro_fp, micro_fn, micro_tn),
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "per_policy": per_policy,
        }

    return report


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """Format environment summary and per-policy P/R/F1 table for stdout."""
    env = metrics.get("environment", {})
    lat = metrics.get("latency_ms", {})
    lines = [
        f"Env: {env.get('os')} | Python {env.get('python_version')} | CPUs={env.get('cpu_count')} | workers={env.get('workers')}",
        (
            f"Calls={metrics.get('total_calls', 0)} | Elapsed={metrics.get('elapsed_s', 0)}s | "
            f"Throughput={metrics.get('throughput_calls_per_sec', 0)} calls/s | "
            f"Projected/day={metrics.get('projected_calls_per_day_at_observed_rate', 0):,} "
            f"({metrics.get('requirement_100k_per_day_factor', 0)}x 100k/day)"
        ),
        f"Latency (ms): p50={lat.get('p50', 0)} | p95={lat.get('p95', 0)} | p99={lat.get('p99', 0)}",
    ]
    bm = metrics.get("business_metrics")
    if bm:
        sh = bm["tier_resolved_shares"]
        lines.append(
            f"Tier Resolution: T1={sh['tier1'] * 100:.2f}% | T2={sh['tier2'] * 100:.2f}% | "
            f"T3={sh['tier3'] * 100:.2f}% | Est Cost/1k=${bm['estimated_cost_per_1k_calls_usd']:.4f} "
            f"(assumption: ${bm['llm_cost_per_tier3_call_usd_assumption']:.4f}/T3 call)"
        )
    eval_block = metrics.get("evaluation")
    if eval_block:
        lines.append("")
        lines.append(f"{'Policy':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Supp':>6} {'TP/FP/FN/TN'}")
        lines.append("-" * 68)
        for pid, vals in eval_block["per_policy"].items():
            conf = f"{vals['tp']}/{vals['fp']}/{vals['fn']}/{vals['tn']}"
            lines.append(
                f"{pid:<22} {vals['precision']:>7.4f} {vals['recall']:>7.4f} {vals['f1']:>7.4f} {vals['support']:>6d} {conf}"
            )
        lines.append("-" * 68)
        micro = eval_block["micro"]
        lines.append(
            f"{'MICRO':<22} {micro['precision']:>7.4f} {micro['recall']:>7.4f} {micro['f1']:>7.4f} {micro['support']:>6d}"
        )
        lines.append(
            f"{'MACRO':<22} {eval_block['macro_precision']:>7.4f} {eval_block['macro_recall']:>7.4f} {eval_block['macro_f1']:>7.4f}"
        )
    return "\n".join(lines)
