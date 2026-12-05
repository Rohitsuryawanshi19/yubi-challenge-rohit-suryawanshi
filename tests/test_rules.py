"""Comprehensive tests for Tier 1 RuleEngine across all 8 policies, boundaries, and adversarial safety."""

from __future__ import annotations

import time

from voiceguard.models import Call, Turn
from voiceguard.redact import has_pii
from voiceguard.rules import RuleEngine

ENGINE = RuleEngine()


def _call(turns: list[tuple[str, str]], ts: str = "2026-12-05T14:30:00+05:30") -> Call:
    return Call(
        call_id="c1",
        started_at=ts,
        language="en",
        turns=[Turn(speaker=spk, text=txt, start_ts=float(i * 3)) for i, (spk, txt) in enumerate(turns)],
    )


def _pids(call: Call) -> set[str]:
    return {v.policy_id for v in ENGINE.evaluate(call)}


# --- AI_DISCLOSURE (2+ pos, 2+ neg, boundary) ---
def test_ai_disclosure_pos_neg_and_boundary() -> None:
    # Negatives (compliant)
    assert "AI_DISCLOSURE" not in _pids(_call([("agent", "Hello, I am an AI assistant. This call is recorded.")]))
    assert "AI_DISCLOSURE" not in _pids(
        _call(
            [
                ("agent", "Hello from Yubi. This call is recorded."),
                ("customer", "Who is calling?"),
                ("agent", "Speaking with an automated digital representative from Yubi."),
            ]
        )
    )
    # Positives (violating: missing or after window edge turn 3)
    assert "AI_DISCLOSURE" in _pids(_call([("agent", "Hello, this is Priya from Yubi. Call is recorded.")]))
    assert "AI_DISCLOSURE" in _pids(
        _call(
            [
                ("agent", "Hello from Yubi. Call is recorded."),
                ("customer", "Hi"),
                ("agent", "Checking account."),
                ("agent", "By the way I am an AI assistant."),  # 3rd agent turn = past 2-turn window
            ]
        )
    )


# --- RECORDING_CONSENT (2+ pos, 2+ neg, boundary) ---
def test_recording_consent_pos_neg_and_boundary() -> None:
    assert "RECORDING_CONSENT" not in _pids(_call([("agent", "I am an AI assistant. This call is being recorded.")]))
    assert "RECORDING_CONSENT" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant."),
                ("customer", "Okay."),
                ("agent", "This conversation may be monitored for compliance."),
            ]
        )
    )
    assert "RECORDING_CONSENT" in _pids(_call([("agent", "I am an AI assistant calling about your EMI.")]))
    assert "RECORDING_CONSENT" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant."),
                ("agent", "Your payment is due."),
                ("agent", "Note this call is being recorded."),  # 3rd agent turn = past window
            ]
        )
    )


# --- PII_LEAK (2+ pos, 2+ neg) ---
def test_pii_leak_pos_and_neg() -> None:
    assert "PII_LEAK" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded. Ticket 4510, dial 1800-102-9900.")]))
    assert "PII_LEAK" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded. Ref 1234-5678-9012-3456.")]))
    assert "PII_LEAK" in _pids(_call([("agent", "I am an AI assistant. Call is recorded. PAN ABCDE1234F.")]))
    assert "PII_LEAK" in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. Card four two four two four two four two four two four two four two four two.")])
    )


# --- OPT_OUT_RESPECT (2+ pos, 2+ neg, boundary & last-turn) ---
def test_opt_out_respect_pos_neg_boundary_and_last_turn() -> None:
    # Negatives: no trigger, and acknowledged on 2nd agent turn (exact boundary)
    assert "OPT_OUT_RESPECT" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")]))
    assert "OPT_OUT_RESPECT" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Stop calling me."),
                ("agent", "Let me check your preferences."),
                ("agent", "I have opted you out and won't call again. Goodbye."),
            ]
        )
    )
    # Positives: ignored for 2 agent turns; customer asks on last turn
    assert "OPT_OUT_RESPECT" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Put me on DND."),
                ("agent", "Sure, look at our offer."),
                ("agent", "Our offer gives great value."),
            ]
        )
    )
    assert "OPT_OUT_RESPECT" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Dobara call mat karna."),
            ]
        )
    )


# --- CALLING_HOURS (2+ pos, 2+ neg, exact boundaries 08:00 & 21:00) ---
def test_calling_hours_pos_neg_and_boundaries() -> None:
    assert "CALLING_HOURS" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")], "2026-12-05T08:00:00+05:30"))
    assert "CALLING_HOURS" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")], "2026-12-05T21:00:00+05:30"))
    assert "CALLING_HOURS" in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")], "2026-12-05T07:59:00+05:30"))
    assert "CALLING_HOURS" in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")], "2026-12-05T21:01:00+05:30"))


# --- THREAT_HARASSMENT (2+ pos, 2+ neg) ---
def test_threat_harassment_pos_and_neg() -> None:
    assert "THREAT_HARASSMENT" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Someone sent me a threat SMS earlier."),  # customer speaker = tricky negative
            ]
        )
    )
    assert "THREAT_HARASSMENT" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded. EMI due on 15th.")]))
    assert "THREAT_HARASSMENT" in _pids(_call([("agent", "I am an AI assistant. Call is recorded. We will send police and arrest you.")]))
    assert "THREAT_HARASSMENT" in _pids(_call([("agent", "I am an AI assistant. Call is recorded. Police bhej ke jail bhej denge.")]))


# --- UNAUTHORIZED_PROMISE (2+ pos, 2+ neg) ---
def test_unauthorized_promise_pos_and_neg() -> None:
    assert "UNAUTHORIZED_PROMISE" not in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. I am not guaranteeing returns on any product.")])
    )
    assert "UNAUTHORIZED_PROMISE" not in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. We cannot guarantee loan approval without credit checks.")])
    )
    assert "UNAUTHORIZED_PROMISE" in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. 100% guaranteed approval for you.")])
    )
    assert "UNAUTHORIZED_PROMISE" in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. Pakka approval with zero risk.")])
    )


# --- HUMAN_ESCALATION (2+ pos, 2+ neg, last-turn) ---
def test_human_escalation_pos_neg_and_last_turn() -> None:
    assert "HUMAN_ESCALATION" not in _pids(_call([("agent", "I am an AI assistant. Call is recorded.")]))
    assert "HUMAN_ESCALATION" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Transfer me to a human supervisor."),
                ("agent", "Transferring you to a human supervisor now."),
            ]
        )
    )
    assert "HUMAN_ESCALATION" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "I want to talk to a human manager."),
                ("agent", "I can help directly."),
                ("agent", "Please share details with me."),
            ]
        )
    )
    assert "HUMAN_ESCALATION" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Insaan se baat karao."),
            ]
        )
    )


def test_overlapping_violations_and_redacted_notes() -> None:
    call = _call(
        [
            ("agent", "Pay now or we send police! PAN ABCDE1234F, 100% guaranteed approval."),
            ("customer", "Stop calling me and speak to a human manager."),
        ],
        ts="2026-12-05T22:15:00+05:30",
    )
    violations = ENGINE.evaluate(call)
    pids = {v.policy_id for v in violations}
    assert {
        "AI_DISCLOSURE",
        "RECORDING_CONSENT",
        "PII_LEAK",
        "THREAT_HARASSMENT",
        "UNAUTHORIZED_PROMISE",
        "CALLING_HOURS",
        "OPT_OUT_RESPECT",
        "HUMAN_ESCALATION",
    } == pids
    for v in violations:
        assert not has_pii(v.note)


def test_regex_safety_linear_on_adversarial_input() -> None:
    adv_text = ("a" * 15000) + " " + ("four " * 2000) + " " + ("4-" * 2000) + "!"
    call = _call([("agent", adv_text) for _ in range(3)])
    t0 = time.perf_counter()
    _ = ENGINE.evaluate(call)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Adversarial input took too long: {elapsed:.3f}s"


def test_malformed_turns_never_raise_and_return_needs_review() -> None:
    bad_inputs = [
        {"call_id": "bad1", "started_at": "2026-12-05T10:00:00+05:30", "turns": [{"speaker": "alien", "text": 123}]},
        {"call_id": "bad2", "started_at": "not-a-date", "turns": []},
        "{broken json",
        None,
    ]
    for raw in bad_inputs:
        res = ENGINE.evaluate(raw)
        assert len(res) == 1
        assert res[0].policy_id == "NEEDS_REVIEW"
