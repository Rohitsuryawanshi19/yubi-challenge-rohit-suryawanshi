"""3-tier confidence router driven by YAML thresholds with judge-failure fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from voiceguard.classifier import SemanticViolationClassifier, get_classifier
from voiceguard.judge import Judge, get_judge, judge_to_violation
from voiceguard.models import Severity, Verdict, Violation, fallback_call_id, load_raw_call
from voiceguard.redact import redact_call_with_pii, redact_text
from voiceguard.rules import get_rule_engine, load_policies, resolve_policy_path


def route_call(
    raw_input: Any,
    seed: int = 42,
    policy_path: str | Path | None = None,
    judge: Judge | None = None,
    classifier: SemanticViolationClassifier | None = None,
    judge_sample_rate: float = 1.0,
    precomputed_t2: dict[str, tuple[float, list[int]]] | None = None,
    profile: str | None = None,
) -> Verdict:
    """Route call through Tier 1 -> Tier 2 -> Tier 3 using YAML thresholds."""
    resolved_path = resolve_policy_path(profile=profile, policy_path=policy_path)
    spec = load_policies(resolved_path)
    thresholds = spec["thresholds"]
    lo = float(thresholds["ml_uncertain_low"])
    hi = float(thresholds["ml_violation_high"])
    max_turns = int(thresholds["max_turns"])
    max_chars = int(thresholds["max_chars"])
    policy_map = spec["policy_map"]

    call, anomaly = load_raw_call(raw_input, max_turns=max_turns, max_chars=max_chars)
    if call is None:
        return Verdict(
            call_id=fallback_call_id(raw_input),
            violations=[],
            status="needs_review",
            tiers_run=[],
            redacted_turns=[],
            review_reason=anomaly,
        )

    if anomaly:
        truncated_turns = [
            t.model_copy(update={"text": redact_text(t.text[:500])})
            for t in call.turns[:max_turns]
        ]
        return Verdict(
            call_id=call.call_id,
            violations=[],
            status="needs_review",
            tiers_run=[],
            redacted_turns=truncated_turns,
            review_reason=anomaly,
        )

    safe_call, pii_hits, pii_kinds = redact_call_with_pii(call)

    # Tier 1: Deterministic YAML rules (reuse PII scan already performed by redact_call_with_pii)
    t1_raw = get_rule_engine(resolved_path).evaluate(call, exclude_rule_types=("pii_leak",))
    if pii_hits:
        for cfg in spec["policy_list"]:
            if cfg.get("enabled", True) and cfg.get("rule_type") == "pii_leak":
                summary = ", ".join(sorted(set(pii_kinds)))
                t1_raw.append(
                    Violation(
                        policy_id=cfg["id"],
                        severity=cfg["severity"],
                        evidence_turns=pii_hits,
                        tier=1,
                        confidence=1.0,
                        note=redact_text(f"Sensitive PII detected ({summary})."),
                        regulation_ref=redact_text(str(cfg.get("regulation_ref", ""))),
                    )
                )
    t1_violations = [v for v in t1_raw if v.policy_id != "NEEDS_REVIEW"]
    by_policy: dict[str, Violation] = {v.policy_id: v for v in t1_violations}
    rule_hits = sorted(by_policy.keys())
    tiers_run = [1]

    # Tier 2: Calibrated ML classifier
    if precomputed_t2 is not None:
        t2_scores = precomputed_t2
    else:
        clf = classifier or get_classifier(seed=seed)
        t2_scores = clf.score_call(call, uncertain_low=lo)
    tiers_run.append(2)

    active_judge = judge or get_judge()
    review_reasons: list[str] = []

    for policy_id, (prob, evidence) in sorted(t2_scores.items()):
        if policy_id in by_policy:
            continue
        severity: Severity = policy_map[policy_id]["severity"]
        if prob >= hi:
            by_policy[policy_id] = Violation(
                policy_id=policy_id,
                severity=severity,
                evidence_turns=sorted(set(evidence)),
                tier=2,
                confidence=prob,
                note=f"Tier 2 calibrated ML classifier detected {policy_id}.",
                regulation_ref=str(policy_map[policy_id].get("regulation_ref", "")),
            )
        elif prob <= lo:
            continue
        else:
            # I4: CRITICAL policies always bypass judge sampling.
            if judge_sample_rate < 1.0 and severity != "CRITICAL":
                bucket = int(hashlib.sha256(f"{call.call_id}:{policy_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                if bucket > judge_sample_rate:
                    review_reasons.append(f"{policy_id}_sampled_out_to_review({prob:.2f})")
                    continue
            if 3 not in tiers_run:
                tiers_run.append(3)
            try:
                jres = active_judge.assess(safe_call, policy_id, evidence, prob, rule_hits=rule_hits)
            except Exception as exc:
                review_reasons.append(f"{policy_id}_judge_failure({type(exc).__name__})")
                continue

            if jres.verdict == "violation":
                by_policy[policy_id] = judge_to_violation(policy_id, severity, evidence, jres)
            elif jres.verdict == "clean":
                continue
            else:
                review_reasons.append(f"{policy_id}_uncertain({prob:.2f})")

    violations = [
        Violation(
            policy_id=v.policy_id,
            severity=v.severity,
            evidence_turns=sorted(set(v.evidence_turns)),
            tier=v.tier,
            confidence=round(float(v.confidence), 4),
            note=redact_text(v.note),
            regulation_ref=redact_text(
                v.regulation_ref or str(policy_map.get(v.policy_id, {}).get("regulation_ref", ""))
            ),
        )
        for v in sorted(by_policy.values(), key=lambda x: x.policy_id)
    ]

    if review_reasons:
        status = "needs_review"
    elif violations:
        status = "violation"
    else:
        status = "clean"

    return Verdict(
        call_id=call.call_id,
        violations=violations,
        status=status,
        tiers_run=tiers_run,
        redacted_turns=safe_call.turns,
        review_reason=";".join(review_reasons),
    )


def route_batch(
    raw_inputs: list[Any],
    seed: int = 42,
    policy_path: str | Path | None = None,
    judge: Judge | None = None,
    classifier: SemanticViolationClassifier | None = None,
    judge_sample_rate: float = 1.0,
    profile: str | None = None,
) -> list[Verdict]:
    """Batch-vectorize Tier 2 across valid calls while preserving exact route_call semantics."""
    resolved_path = resolve_policy_path(profile=profile, policy_path=policy_path)
    spec = load_policies(resolved_path)
    thresholds = spec["thresholds"]
    lo = float(thresholds["ml_uncertain_low"])
    max_turns = int(thresholds["max_turns"])
    max_chars = int(thresholds["max_chars"])
    clf = classifier or get_classifier(seed=seed)
    active_judge = judge or get_judge()

    parsed = [load_raw_call(raw, max_turns=max_turns, max_chars=max_chars) for raw in raw_inputs]
    valid_indices = [i for i, (c, anom) in enumerate(parsed) if c is not None and not anom]
    valid_calls = [parsed[i][0] for i in valid_indices if parsed[i][0] is not None]
    t2_batch = clf.score_calls_batch(valid_calls, uncertain_low=lo) if valid_calls else []
    t2_by_idx = {idx: scores for idx, scores in zip(valid_indices, t2_batch)}

    out: list[Verdict] = []
    for i, raw in enumerate(raw_inputs):
        if i in t2_by_idx:
            out.append(
                route_call(
                    parsed[i][0],
                    seed=seed,
                    policy_path=resolved_path,
                    judge=active_judge,
                    classifier=clf,
                    judge_sample_rate=judge_sample_rate,
                    precomputed_t2=t2_by_idx[i],
                )
            )
        else:
            out.append(
                route_call(
                    raw,
                    seed=seed,
                    policy_path=resolved_path,
                    judge=active_judge,
                    classifier=clf,
                    judge_sample_rate=judge_sample_rate,
                )
            )
    return out
