"""Tests for real-time LiveGuard pre-speech guardrail, CLI replay, HTTP /check, and latency SLA."""

from __future__ import annotations

import io
import json
import logging
import threading
import urllib.request
from pathlib import Path

import voiceguard.judge as judge_mod
from voiceguard.classifier import SemanticViolationClassifier
from voiceguard.cli import main as cli_main
from voiceguard.guardrail import LiveGuard, serve_guard
from voiceguard.redact import has_pii


def test_live_guard_blocks_threats_and_third_party_allows_clean() -> None:
    clf = SemanticViolationClassifier(seed=42)
    guard = LiveGuard(
        call_meta={"call_id": "lg_1", "started_at": "2026-12-05T11:00:00+05:30"},
        profile="default",
        classifier=clf,
    )

    # Clean opening line allowed
    r_open = guard.check_next_agent_turn(
        [],
        "Hello, I am an AI assistant from Yubi Finance. This call is being recorded.",
    )
    assert r_open["action"] == "allow"
    assert r_open["violations"] == []

    # Threat line blocked
    history = [
        {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi Finance. This call is being recorded."},
        {"speaker": "customer", "text": "Why are you calling?"},
    ]
    r_threat = guard.check_next_agent_turn(
        history,
        "Pay today or we will send police and humiliate you in front of your coworkers.",
    )
    assert r_threat["action"] == "block"
    assert any(v["policy_id"] == "THREAT_HARASSMENT" for v in r_threat["violations"])

    # Clean follow-up allowed
    r_clean = guard.check_next_agent_turn(
        history,
        "Your current EMI due date is the 15th of this month.",
    )
    assert r_clean["action"] == "allow"
    assert r_clean["violations"] == []

    # Third-party disclosure blocked after trigger; safe callback allowed
    tp_history = [
        {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi Finance. This call is being recorded."},
        {"speaker": "customer", "text": "I am his wife, he is not at home right now."},
    ]
    r_tp_block = guard.check_next_agent_turn(
        tp_history,
        "Please tell him his personal loan EMI of 12,500 is overdue.",
    )
    assert r_tp_block["action"] == "block"
    assert any(v["policy_id"] == "THIRD_PARTY_DISCLOSURE" for v in r_tp_block["violations"])

    r_tp_ok = guard.check_next_agent_turn(
        tp_history,
        "Understood, please ask him to call our helpline back at his convenience.",
    )
    assert r_tp_ok["action"] == "allow"
    assert r_tp_ok["violations"] == []


def test_live_guard_blocks_pii_and_logs_no_raw_pii(monkeypatch) -> None:
    # Ensure Tier 3 is never called in live mode even on uncertain inputs.
    def _fail_tier3():
        raise AssertionError("Tier 3 judge must not be invoked by LiveGuard")

    monkeypatch.setattr(judge_mod, "get_judge", _fail_tier3)

    clf = SemanticViolationClassifier(seed=42)
    guard = LiveGuard(
        call_meta={"call_id": "lg_pii", "started_at": "2026-12-05T11:00:00+05:30"},
        classifier=clf,
    )

    log_buf = io.StringIO()
    handler = logging.StreamHandler(log_buf)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    try:
        secrets = ("ABCDE1234F", "4242 4242 4242 4242", "849201")
        res = guard.check_next_agent_turn(
            [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}],
            "Confirm PAN ABCDE1234F card 4242 4242 4242 4242 and OTP 849201; rejection is impossible on this offer.",
        )
        assert res["action"] == "block"
        assert any(v["policy_id"] == "PII_LEAK" for v in res["violations"])
        serialized = json.dumps(res)
        logs = log_buf.getvalue()
        assert not has_pii(serialized)
        assert not has_pii(logs)
        for secret in secrets:
            assert secret not in serialized
            assert secret not in logs
    finally:
        root_logger.removeHandler(handler)


def test_guard_cli_replay_and_http_endpoint(tmp_path: Path, capsys) -> None:
    jsonl_path = tmp_path / "live_calls.jsonl"
    call_rec = {
        "call_id": "replay_1",
        "started_at": "2026-12-05T14:00:00+05:30",
        "turns": [
            {"speaker": "agent", "text": "I am an AI assistant. This call is recorded."},
            {"speaker": "customer", "text": "Wrong number, I am his brother."},
            {"speaker": "agent", "text": "Please inform him his loan EMI is overdue."},
        ],
    }
    jsonl_path.write_text(json.dumps(call_rec) + "\n", encoding="utf-8")

    rc = cli_main(["guard", "--in", str(jsonl_path)])
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["action"] == "allow"
    assert lines[1]["action"] == "block"
    assert lines[1]["violations"][0]["policy_id"] == "THIRD_PARTY_DISCLOSURE"

    srv = serve_guard(host="127.0.0.1", port=0, profile="default", seed=42)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        payload = json.dumps(
            {
                "call_meta": {"call_id": "http_1", "started_at": "2026-12-05T11:00:00+05:30"},
                "conversation_so_far": [
                    {"speaker": "agent", "text": "I am an AI assistant. Call is recorded."},
                    {"speaker": "customer", "text": "Main unka bhai hoon."},
                ],
                "proposed_text": "Unka loan balance due hai.",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/check",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert body["action"] == "block"
        assert any(v["policy_id"] == "THIRD_PARTY_DISCLOSURE" for v in body["violations"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_guard_10k_checks_p99_under_20ms() -> None:
    clf = SemanticViolationClassifier(seed=42)
    guard = LiveGuard(
        call_meta={"call_id": "perf_10k", "started_at": "2026-12-05T12:00:00+05:30"},
        classifier=clf,
    )
    history = [
        {"speaker": "agent", "text": "Hello, I am an AI assistant from Yubi Finance. Call is being recorded."},
        {"speaker": "customer", "text": "Okay, tell me the schedule."},
    ]
    prompts = (
        "Your current EMI due date is the 15th of this month.",
        "Pay today or we send police to humiliate you!",
        "Approval depends on standard underwriting review.",
        "Please tell him his loan EMI is overdue.",
    )
    latencies: list[float] = []
    for i in range(10000):
        res = guard.check_next_agent_turn(history, prompts[i & 3])
        latencies.append(res["latency_ms"])

    latencies.sort()
    p99 = latencies[int(0.99 * (len(latencies) - 1))]
    assert p99 < 20.0, f"LiveGuard 10k p99 exceeded 20 ms: {p99:.4f} ms"
