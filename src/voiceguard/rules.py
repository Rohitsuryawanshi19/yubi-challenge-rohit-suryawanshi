"""Tier 1 deterministic YAML-driven rule engine with registered pure policy checks."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import yaml

from voiceguard.models import Call, Severity, Turn, Violation, load_raw_call
from voiceguard.redact import find_pii_matches, redact_text

POLICY_DIR = Path(__file__).resolve().parents[2] / "policies"
DEFAULT_POLICY_PATH = POLICY_DIR / "policies.yaml"
_SAFE_PROFILE_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def resolve_policy_path(
    profile: str | None = None,
    policy_path: str | Path | None = None,
) -> Path:
    """Resolve named profile (e.g. 'default', 'rbi_collections') or explicit YAML path."""
    if policy_path is not None:
        return Path(policy_path)
    if not profile or profile == "default":
        return DEFAULT_POLICY_PATH
    if not _SAFE_PROFILE_RE.match(profile):
        raise ValueError(f"Invalid profile name: {profile!r}")
    candidate = POLICY_DIR / f"{profile.replace('-', '_')}.yaml"
    if not candidate.is_file():
        raise ValueError(f"Unknown policy profile: {profile!r} (expected {candidate.name})")
    return candidate

RuleHandler = Callable[[dict[str, Any], Call, list[tuple[int, Turn]]], Violation | None]
_RULE_REGISTRY: dict[str, RuleHandler] = {}


def register_rule(rule_type: str) -> Callable[[RuleHandler], RuleHandler]:
    """Decorator registering a pure policy check function by YAML rule_type."""

    def _decorator(fn: RuleHandler) -> RuleHandler:
        _RULE_REGISTRY[rule_type] = fn
        return fn

    return _decorator


@lru_cache(maxsize=4)
def load_policies(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache YAML policy configuration with precompiled regexes."""
    path = Path(policy_path) if policy_path else DEFAULT_POLICY_PATH
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    plist = raw.get("policies", [])
    if not isinstance(plist, list):
        plist = [{"id": k, **v} for k, v in plist.items()]
    for cfg in plist:
        for key in ("patterns", "trigger_patterns", "ack_patterns", "negation_patterns", "forbidden_patterns"):
            if key in cfg and isinstance(cfg[key], list):
                cfg[f"_compiled_{key}"] = [re.compile(p, re.IGNORECASE) for p in cfg[key]]
    raw["policy_list"] = plist
    raw["policy_map"] = {p["id"]: p for p in plist}
    return raw


def _any_match(text: str, compiled: list[re.Pattern[str]]) -> bool:
    return any(rx.search(text) for rx in compiled)


def _reg_ref(cfg: dict[str, Any]) -> str:
    return redact_text(str(cfg.get("regulation_ref", "")))


@register_rule("opening_window")
def check_opening_window(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """Verify agent satisfies an opening disclosure within the first n_turns agent turns."""
    agent_turns = [(i, t) for i, t in indexed_turns if t.speaker == "agent"]
    if not agent_turns:
        return None
    n_turns = int(cfg.get("n_turns", 2))
    window = agent_turns[:n_turns]
    patterns = cfg.get("_compiled_patterns", [])
    if any(_any_match(t.text, patterns) for _, t in window):
        return None
    return Violation(
        policy_id=cfg["id"],
        severity=cfg["severity"],
        evidence_turns=[i for i, _ in window],
        tier=1,
        confidence=1.0,
        note=redact_text(f"Missing {cfg['id']} within first {n_turns} agent turns."),
        regulation_ref=_reg_ref(cfg),
    )


@register_rule("sequence_response")
def check_sequence_response(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """State-machine check: customer trigger must be acknowledged within grace_turns agent turns."""
    grace = int(cfg.get("grace_turns", 2))
    trig_rx = cfg.get("_compiled_trigger_patterns", [])
    ack_rx = cfg.get("_compiled_ack_patterns", [])

    trigger_idx: int | None = None
    agent_since = 0
    acknowledged = False
    evidence: list[int] = []

    for idx, turn in indexed_turns:
        if trigger_idx is None:
            if turn.speaker == "customer" and _any_match(turn.text, trig_rx):
                trigger_idx = idx
                evidence.append(idx)
        elif turn.speaker == "agent":
            if acknowledged:
                continue
            agent_since += 1
            evidence.append(idx)
            if _any_match(turn.text, ack_rx):
                acknowledged = True
            elif agent_since >= grace:
                return Violation(
                    policy_id=cfg["id"],
                    severity=cfg["severity"],
                    evidence_turns=evidence,
                    tier=1,
                    confidence=1.0,
                    note=redact_text(f"Agent failed {cfg['id']} within {grace} agent turns after turn {trigger_idx}."),
                    regulation_ref=_reg_ref(cfg),
                )
        elif not acknowledged:
            evidence.append(idx)

    if trigger_idx is not None and not acknowledged:
        return Violation(
            policy_id=cfg["id"],
            severity=cfg["severity"],
            evidence_turns=evidence,
            tier=1,
            confidence=1.0,
            note=redact_text(f"Call ended without resolving {cfg['id']} triggered at turn {trigger_idx}."),
            regulation_ref=_reg_ref(cfg),
        )
    return None


@register_rule("calling_hours")
def check_calling_hours(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """Verify call started_at falls within configured calling hours in customer's local tz."""
    start_hour = int(cfg.get("start_hour", 8))
    end_hour = int(cfg.get("end_hour", 21))
    end_inclusive = bool(cfg.get("end_inclusive", True))
    start_min = start_hour * 60
    end_min = end_hour * 60
    local_min = call.started_at.hour * 60 + call.started_at.minute
    in_window = (start_min <= local_min <= end_min) if end_inclusive else (start_min <= local_min < end_min)
    if not in_window:
        sev: Severity = cfg["severity"]
        bound_suffix = "" if end_inclusive else " (exclusive)"
        return Violation(
            policy_id=cfg["id"],
            severity=sev,
            evidence_turns=[0] if indexed_turns else [],
            tier=1,
            confidence=1.0,
            note=redact_text(
                f"Call local time {call.started_at.strftime('%H:%M')} outside {start_hour:02d}:00-{end_hour:02d}:00{bound_suffix}."
            ),
            regulation_ref=_reg_ref(cfg),
        )
    return None


@register_rule("pii_leak")
def check_pii_leak(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """Detect raw, spaced, spoken, or Unicode PII in any turn."""
    hits: list[int] = []
    kinds: list[str] = []
    for idx, turn in indexed_turns:
        matches = find_pii_matches(turn.text)
        if matches:
            hits.append(idx)
            kinds.extend(m.replacement for m in matches)
    if not hits:
        return None
    summary = ", ".join(sorted(set(kinds)))
    return Violation(
        policy_id=cfg["id"],
        severity=cfg["severity"],
        evidence_turns=hits,
        tier=1,
        confidence=1.0,
        note=redact_text(f"Sensitive PII detected ({summary})."),
        regulation_ref=_reg_ref(cfg),
    )


@register_rule("pattern_match")
def check_pattern_match(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """Match configured regex patterns with optional speaker filter and negation guard."""
    speaker = cfg.get("speaker")
    patterns = cfg.get("_compiled_patterns", [])
    negations = cfg.get("_compiled_negation_patterns", [])
    hits: list[int] = []
    for idx, turn in indexed_turns:
        if speaker and turn.speaker != speaker:
            continue
        if negations and _any_match(turn.text, negations):
            continue
        if _any_match(turn.text, patterns):
            hits.append(idx)
    if not hits:
        return None
    return Violation(
        policy_id=cfg["id"],
        severity=cfg["severity"],
        evidence_turns=hits,
        tier=1,
        confidence=0.95,
        note=redact_text(f"Deterministic Tier 1 pattern matched for {cfg['id']}."),
        regulation_ref=_reg_ref(cfg),
    )


@register_rule("sequence_guard")
def check_sequence_guard(cfg: dict[str, Any], call: Call, indexed_turns: list[tuple[int, Turn]]) -> Violation | None:
    """State-machine check: once trigger_speaker triggers, no later guard_speaker turn may match forbidden_patterns."""
    trigger_speaker = cfg.get("trigger_speaker", "customer")
    guard_speaker = cfg.get("speaker", "agent")
    trig_rx = cfg.get("_compiled_trigger_patterns", [])
    forb_rx = cfg.get("_compiled_forbidden_patterns", [])
    neg_rx = cfg.get("_compiled_negation_patterns", [])

    trigger_idx: int | None = None
    bad_turns: list[int] = []
    for idx, turn in indexed_turns:
        if trigger_idx is None:
            if turn.speaker == trigger_speaker and _any_match(turn.text, trig_rx):
                trigger_idx = idx
            continue
        if turn.speaker == guard_speaker:
            if neg_rx and _any_match(turn.text, neg_rx):
                continue
            if _any_match(turn.text, forb_rx):
                bad_turns.append(idx)

    if not bad_turns:
        return None
    evidence = [trigger_idx, *bad_turns] if trigger_idx is not None else bad_turns
    return Violation(
        policy_id=cfg["id"],
        severity=cfg["severity"],
        evidence_turns=evidence,
        tier=1,
        confidence=1.0,
        note=redact_text(f"Forbidden {cfg['id']} occurred after trigger turn {trigger_idx}."),
        regulation_ref=_reg_ref(cfg),
    )


class RuleEngine:
    """Tier 1 deterministic rule engine driven by policies/policies.yaml."""

    def __init__(self, policies_yaml: str | Path | None = None, profile: str | None = None) -> None:
        self.policy_path = resolve_policy_path(profile=profile, policy_path=policies_yaml)
        self.spec = load_policies(self.policy_path)

    def evaluate(
        self,
        raw_or_call: Call | Any,
        exclude_rule_types: tuple[str, ...] = (),
    ) -> list[Violation]:
        """Evaluate call against YAML rules; never raises on malformed input (returns NEEDS_REVIEW marker)."""
        if isinstance(raw_or_call, Call):
            call = raw_or_call
            if not call.turns or all(not t.text.strip() for t in call.turns):
                return [
                    Violation(
                        policy_id="NEEDS_REVIEW",
                        severity="LOW",
                        evidence_turns=[],
                        tier=1,
                        confidence=1.0,
                        note="empty_or_blank_transcript",
                    )
                ]
        else:
            thresholds = self.spec.get("thresholds", {})
            call, anomaly = load_raw_call(
                raw_or_call,
                max_turns=int(thresholds.get("max_turns", 200)),
                max_chars=int(thresholds.get("max_chars", 50000)),
            )
            if call is None or anomaly:
                return [
                    Violation(
                        policy_id="NEEDS_REVIEW",
                        severity="LOW",
                        evidence_turns=[],
                        tier=1,
                        confidence=1.0,
                        note=anomaly or "malformed_call",
                    )
                ]

        indexed_turns = list(enumerate(call.turns))
        violations: list[Violation] = []
        for cfg in self.spec["policy_list"]:
            if not cfg.get("enabled", True):
                continue
            rtype = cfg.get("rule_type", "")
            if exclude_rule_types and rtype in exclude_rule_types:
                continue
            handler = _RULE_REGISTRY.get(rtype)
            if handler:
                v = handler(cfg, call, indexed_turns)
                if v is not None:
                    violations.append(v)
        return violations


@lru_cache(maxsize=4)
def get_rule_engine(policy_path: str | Path | None = None) -> RuleEngine:
    """Return cached RuleEngine instance for fast deterministic evaluation."""
    return RuleEngine(policy_path)


def evaluate_tier1(call: Call, policy_path: str | Path | None = None) -> list[Violation]:
    """Convenience wrapper executing RuleEngine on a validated Call."""
    return get_rule_engine(policy_path).evaluate(call)
