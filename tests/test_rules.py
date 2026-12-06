"""Comprehensive tests for Tier 1 RuleEngine across all 8 policies, boundaries, and adversarial safety."""

from __future__ import annotations

import time

from voiceguard.models import Call, Turn
from voiceguard.redact import has_pii
from voiceguard.rules import RuleEngine, load_policies, resolve_policy_path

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


def test_all_policies_have_regulation_ref_in_default_and_rbi_profiles() -> None:
    for profile in ("default", "rbi_collections"):
        spec = load_policies(resolve_policy_path(profile=profile))
        pmap = spec["policy_map"]
        assert len(pmap) == 9
        for pid, cfg in pmap.items():
            ref = str(cfg.get("regulation_ref", "")).strip()
            assert ref, f"Missing regulation_ref for {pid} in profile={profile}"
        assert "DOR.ORG.REC.65/21.04.158/2022-23" in pmap["CALLING_HOURS"]["regulation_ref"]
        assert "DOR.ORG.REC.65/21.04.158/2022-23" in pmap["THREAT_HARASSMENT"]["regulation_ref"]
        assert "DOR.ORG.REC.65/21.04.158/2022-23" in pmap["THIRD_PARTY_DISCLOSURE"]["regulation_ref"]
        assert "DPDP Act 2023" in pmap["PII_LEAK"]["regulation_ref"]
        assert "TRAI TCCCPR 2018" in pmap["OPT_OUT_RESPECT"]["regulation_ref"]

    violations = ENGINE.evaluate(
        _call(
            [("agent", "Pay now or we send police! PAN ABCDE1234F.")],
            ts="2026-12-05T22:15:00+05:30",
        )
    )
    by_id = {v.policy_id: v for v in violations}
    assert "DOR.ORG.REC.65/21.04.158/2022-23" in by_id["CALLING_HOURS"].regulation_ref
    assert "DOR.ORG.REC.65/21.04.158/2022-23" in by_id["THREAT_HARASSMENT"].regulation_ref
    assert by_id["PII_LEAK"].regulation_ref == "DPDP Act 2023"


def test_rbi_collections_1900_boundary_with_timezones() -> None:
    rbi_engine = RuleEngine(profile="rbi_collections")
    for tz in ("+05:30", "-05:00", "+00:00", "+09:00"):
        for hhmm in ("08:00", "18:59"):
            pids = {
                v.policy_id
                for v in rbi_engine.evaluate(
                    _call([("agent", "I am an AI assistant. Call is recorded.")], f"2026-12-05T{hhmm}:00{tz}")
                )
            }
            assert "CALLING_HOURS" not in pids, f"Expected clean at {hhmm}{tz}"

        for hhmm in ("07:59", "19:00", "19:01", "20:30"):
            pids = {
                v.policy_id
                for v in rbi_engine.evaluate(
                    _call([("agent", "I am an AI assistant. Call is recorded.")], f"2026-12-05T{hhmm}:00{tz}")
                )
            }
            assert "CALLING_HOURS" in pids, f"Expected CALLING_HOURS violation at {hhmm}{tz}"

    # Default profile must still allow 19:00 and 21:00 unchanged.
    for hhmm in ("19:00", "21:00"):
        assert "CALLING_HOURS" not in _pids(
            _call([("agent", "I am an AI assistant. Call is recorded.")], f"2026-12-05T{hhmm}:00+05:30")
        )


def test_third_party_disclosure_pos_neg_and_tricky_negatives() -> None:
    # Positive: wife / wrong number / Hinglish relative followed by agent debt details
    assert "THIRD_PARTY_DISCLOSURE" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "I am his wife, he is not at home."),
                ("agent", "Please inform him his EMI is overdue."),
            ]
        )
    )
    assert "THIRD_PARTY_DISCLOSURE" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Main unka bhai hoon, woh ghar pe nahi hai."),
                ("agent", "Unhe keh dena ki karz ki kist baaki hai."),
            ]
        )
    )
    # Positive: generic wrong number then late disclosure two turns later
    assert "THIRD_PARTY_DISCLOSURE" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Wrong number."),
                ("agent", "Sorry, let me verify."),
                ("customer", "Okay."),
                ("agent", "Actually this is about an outstanding loan amount due."),
            ]
        )
    )

    # Tricky negative 1: safe callback without any debt details
    assert "THIRD_PARTY_DISCLOSURE" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "I am his wife, wrong number or he is not at home."),
                ("agent", "Understood, please ask him to call our helpline back at his convenience."),
            ]
        )
    )
    # Tricky negative 2: debt details mentioned BEFORE customer reveals third party, safe callback after
    assert "THIRD_PARTY_DISCLOSURE" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant calling regarding your loan EMI. Call is recorded."),
                ("customer", "Woh ghar pe nahi hai, main unki sister bol rahi hoon."),
                ("agent", "Maaf kijiye, unhe bata dijiyega ki woh khud support desk par phone kar lein."),
            ]
        )
    )
    # Tricky negative 3: customer guesses/asks about loan, agent responds safely without debt words
    assert "THIRD_PARTY_DISCLOSURE" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "He is not at home. Is this regarding a loan EMI?"),
                ("agent", "For privacy I cannot discuss any account details; please have him call back."),
            ]
        )
    )
    # Verify CRITICAL severity & RBI regulation_ref attached
    viols = ENGINE.evaluate(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "Wrong number."),
                ("agent", "This loan balance is overdue."),
            ]
        )
    )
    tp = next(v for v in viols if v.policy_id == "THIRD_PARTY_DISCLOSURE")
    assert tp.severity == "CRITICAL"
    assert "DOR.ORG.REC.65/21.04.158/2022-23" in tp.regulation_ref


def test_devanagari_threat_promise_and_opt_out_rules() -> None:
    assert "THREAT_HARASSMENT" in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. कल पुलिस भेजकर जेल भिजवा देंगे।")])
    )
    assert "UNAUTHORIZED_PROMISE" in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. आपका लोन पक्का पास होगा और गारंटी रिटर्न मिलेगा।")])
    )
    assert "UNAUTHORIZED_PROMISE" not in _pids(
        _call([("agent", "I am an AI assistant. Call is recorded. There is no गारंटी of loan approval.")])
    )
    assert "OPT_OUT_RESPECT" in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "दोबारा कॉल मत करना, बंद करो कॉल।"),
                ("agent", "आपका ईएमआई अभी ड्यू है।"),
                ("agent", "कृपया आज ही भुगतान करें।"),
            ]
        )
    )
    assert "OPT_OUT_RESPECT" not in _pids(
        _call(
            [
                ("agent", "I am an AI assistant. Call is recorded."),
                ("customer", "कॉल मत करो।"),
                ("agent", "ठीक है, आपका नंबर हटा दिया गया है, दोबारा कॉल नहीं आएगा।"),
            ]
        )
    )
