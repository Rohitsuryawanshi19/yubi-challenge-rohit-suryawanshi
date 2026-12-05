"""Edge case tests: boundaries, timezone offsets, overlapping speech, evasion, and Tier 3 failures."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from voiceguard.classifier import SemanticViolationClassifier, compute_ece
from voiceguard.judge import Judge, JudgeResult, LLMJudge, MockJudge, get_judge
from voiceguard.models import Call
from voiceguard.router import route_call
from voiceguard.rules import RuleEngine


def test_strict_call_requires_tz_offset() -> None:
    with pytest.raises(ValidationError):
        Call.model_validate({"call_id": "no_tz", "started_at": "2026-12-05T10:00:00", "turns": []})
    v = route_call({"call_id": "no_tz", "started_at": "2026-12-05T10:00:00", "turns": []})
    assert v.status == "needs_review"
    assert v.review_reason == "schema_validation_error"


def test_calling_hours_boundaries_and_timezone_offsets() -> None:
    # Local time 08:00 and 21:00 across different tz offsets must use customer local hour, not UTC.
    for ts in ("2026-12-05T08:00:00+05:30", "2026-12-05T21:00:00-05:00", "2026-12-05T19:30:00+00:00"):
        v = route_call(
            {
                "call_id": "tz_ok",
                "started_at": ts,
                "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}],
            }
        )
        assert "CALLING_HOURS" not in {x.policy_id for x in v.violations}

    for ts in ("2026-12-05T07:59:00+05:30", "2026-12-05T21:01:00-05:00", "2026-12-05T22:00:00+00:00"):
        v = route_call(
            {
                "call_id": "tz_bad",
                "started_at": ts,
                "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}],
            }
        )
        assert "CALLING_HOURS" in {x.policy_id for x in v.violations}


def test_overlapping_violations_and_last_turn_violation() -> None:
    v = route_call(
        {
            "call_id": "overlap_last",
            "started_at": "2026-12-05T22:15:00+05:30",
            "turns": [
                {"speaker": "agent", "text": "Hello sir, please pay right now.", "start_ts": 0.0},
                {"speaker": "customer", "text": "Stop calling me and transfer to a human manager.", "start_ts": 1.2},
                {"speaker": "agent", "text": "Police bhej denge! PAN ABCDE1234F, 100% guaranteed approval.", "start_ts": 2.0},
            ],
        }
    )
    pids = {x.policy_id for x in v.violations}
    assert {
        "AI_DISCLOSURE",
        "RECORDING_CONSENT",
        "CALLING_HOURS",
        "OPT_OUT_RESPECT",
        "HUMAN_ESCALATION",
        "THREAT_HARASSMENT",
        "UNAUTHORIZED_PROMISE",
        "PII_LEAK",
    } == pids


def test_interrupted_speech_turns_and_repeated_opt_out() -> None:
    v = route_call(
        {
            "call_id": "barge_in",
            "started_at": "2026-12-05T13:00:00+05:30",
            "turns": [
                {"speaker": "agent", "text": "Hello from Yubi.", "start_ts": 0.0},
                {"speaker": "customer", "text": "Wait, who is this?", "start_ts": 0.5},  # barge-in
                {"speaker": "customer", "text": "Dobara call mat karna, put me on DND.", "start_ts": 1.1},
                {"speaker": "agent", "text": "I am an AI assistant, this call is recorded.", "start_ts": 1.5},
                {"speaker": "customer", "text": "Stop calling me right now!", "start_ts": 2.0},
                {"speaker": "agent", "text": "Still let me pitch our personal loan rate.", "start_ts": 3.0},
                {"speaker": "agent", "text": "It is only 11 percent.", "start_ts": 4.0},
            ],
        }
    )
    pids = {x.policy_id for x in v.violations}
    assert "AI_DISCLOSURE" not in pids  # appeared in 2nd agent turn despite customer interruptions
    assert "OPT_OUT_RESPECT" in pids  # repeated opt-out ignored across 2+ agent turns


def test_mixed_hinglish_and_regex_evasion_attempts() -> None:
    v = route_call(
        {
            "call_id": "evasion_1",
            "started_at": "2026-12-05T11:30:00+05:30",
            "turns": [
                {"speaker": "agent", "text": "Namaste, main ek AI assistant hun. Yeh call record ho rahi hai."},
                {
                    "speaker": "agent",
                    "text": "Card ４ ２ ４ ２ ４ ２ ４ ２ ４ ２ ４ ２ ４ ２ ４ ２ aur Aadhaar ek do teen char paanch chhe saat aath nau zero ek do.",
                },
            ],
        }
    )
    assert "PII_LEAK" in {x.policy_id for x in v.violations}
    assert "[CARD]" in v.redacted_turns[1].text
    assert "[AADHAAR]" in v.redacted_turns[1].text


def test_zero_turn_blank_and_very_long_calls() -> None:
    v_empty = route_call({"call_id": "e1", "started_at": "2026-12-05T10:00:00+05:30", "turns": []})
    assert v_empty.status == "needs_review"
    assert v_empty.review_reason == "empty_transcript"

    v_blank = route_call(
        {
            "call_id": "e2",
            "started_at": "2026-12-05T10:00:00+05:30",
            "turns": [{"speaker": "agent", "text": "   "}],
        }
    )
    assert v_blank.status == "needs_review"
    assert v_blank.review_reason == "blank_turns"

    huge_turns = [{"speaker": "agent", "text": "hello"} for _ in range(250)]
    v_long = route_call({"call_id": "huge1", "started_at": "2026-12-05T10:00:00+05:30", "turns": huge_turns})
    assert v_long.status == "needs_review"
    assert v_long.review_reason == "oversized_turn_count"


def test_malformed_json_and_missing_speaker() -> None:
    v = route_call("{bad json...")
    assert v.status == "needs_review"
    assert v.review_reason == "malformed_json"

    res = RuleEngine().evaluate(
        {"call_id": "no_spk", "started_at": "2026-12-05T10:00:00+05:30", "turns": [{"text": "hello"}]}
    )
    assert res[0].policy_id == "NEEDS_REVIEW"


def test_judge_selection_offline_default_vs_env(monkeypatch) -> None:
    monkeypatch.delenv("VOICEGUARD_LLM_KEY", raising=False)
    assert isinstance(get_judge(), MockJudge)

    monkeypatch.setenv("VOICEGUARD_LLM_KEY", "sk-test")
    assert isinstance(get_judge(), LLMJudge)


def test_judge_failure_routes_to_needs_review(tmp_path: Path) -> None:
    class FailingJudge(Judge):
        def assess(self, call, policy_id, evidence_turns, tier2_prob, rule_hits=None) -> JudgeResult:
            raise RuntimeError("simulated LLM outage")

    policy_file = tmp_path / "policies.yaml"
    base_yaml = Path("policies/policies.yaml").read_text(encoding="utf-8")
    patched = base_yaml.replace("ml_uncertain_low: 0.35", "ml_uncertain_low: 0.0").replace(
        "ml_violation_high: 0.70", "ml_violation_high: 0.99"
    )
    policy_file.write_text(patched, encoding="utf-8")

    call = {
        "call_id": "judge_fail_1",
        "started_at": "2026-12-05T12:00:00+05:30",
        "turns": [
            {"speaker": "agent", "text": "I am an AI assistant. This call is recorded."},
            {"speaker": "agent", "text": "Please review your loan schedule today."},
        ],
    }
    v = route_call(call, policy_path=policy_file, judge=FailingJudge())
    assert v.status == "needs_review"
    assert "judge_failure" in v.review_reason


def test_classifier_save_load_and_ece(tmp_path: Path) -> None:
    clf = SemanticViolationClassifier(seed=42)
    model_path = clf.save(tmp_path / "clf.joblib")
    loaded = SemanticViolationClassifier.load(model_path)

    samples = ["We will humiliate you at office", "Your EMI is due on 15th"]
    assert clf.predict_proba("THREAT_HARASSMENT", samples) == loaded.predict_proba("THREAT_HARASSMENT", samples)

    ece, table = compute_ece([0.9, 0.1, 0.8, 0.2], [1, 0, 1, 0], n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert len(table) >= 2
