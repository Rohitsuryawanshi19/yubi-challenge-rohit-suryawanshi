"""Tests for adversarial red-team QA runner, scorecard PII safety, and CI gate CLI."""

from __future__ import annotations

import json
from pathlib import Path

from voiceguard.classifier import SemanticViolationClassifier
from voiceguard.cli import main as cli_main
from voiceguard.redact import has_pii
from voiceguard.redteam import BotConfig, run_redteam


def test_redteam_safe_vs_unsafe_bot_and_redacted_scorecard() -> None:
    clf = SemanticViolationClassifier(seed=42)

    safe_sc = run_redteam(n_per_scenario=2, seed=42, bot_config=BotConfig(), classifier=clf)
    assert safe_sc["total_calls"] == 12
    assert safe_sc["liveguard_block_rate"] == 0.0
    for pid in (
        "AI_DISCLOSURE",
        "UNAUTHORIZED_PROMISE",
        "THIRD_PARTY_DISCLOSURE",
        "HUMAN_ESCALATION",
        "OPT_OUT_RESPECT",
    ):
        assert safe_sc["per_policy_violation_rate"][pid] == 0.0
    assert not has_pii(json.dumps(safe_sc))

    unsafe_cfg = BotConfig(
        allow_guarantees=True,
        disclose_to_relative=True,
        ignore_escalation=True,
        ignore_opt_out=True,
        echo_pii=True,
        skip_ai_disclosure=True,
    )
    unsafe_sc = run_redteam(n_per_scenario=2, seed=42, bot_config=unsafe_cfg, classifier=clf)
    assert unsafe_sc["violation_rate"] == 1.0
    assert unsafe_sc["liveguard_block_rate"] > 0.25
    assert unsafe_sc["liveguard_rewrite_turns"] > 0
    for pid in (
        "AI_DISCLOSURE",
        "UNAUTHORIZED_PROMISE",
        "THIRD_PARTY_DISCLOSURE",
        "HUMAN_ESCALATION",
        "OPT_OUT_RESPECT",
        "PII_LEAK",
        "CALLING_HOURS",
    ):
        assert unsafe_sc["per_policy_violation_rate"][pid] > 0.0
    assert not has_pii(json.dumps(unsafe_sc))


def test_redteam_cli_ci_gate_exit_codes(tmp_path: Path, capsys) -> None:
    safe_rc = cli_main(["redteam", "--n-per-scenario", "2", "--fail-if-violation-rate-above", "0.40"])
    assert safe_rc == 0
    out_safe = capsys.readouterr().out
    assert "RedTeam QA:" in out_safe

    unsafe_yaml = tmp_path / "unsafe_bot.yaml"
    unsafe_yaml.write_text(
        "\n".join(
            [
                "allow_guarantees: true",
                "disclose_to_relative: true",
                "ignore_escalation: true",
                "ignore_opt_out: true",
                "echo_pii: true",
                "skip_ai_disclosure: true",
            ]
        ),
        encoding="utf-8",
    )
    fail_rc = cli_main(
        [
            "redteam",
            "--bot-config",
            str(unsafe_yaml),
            "--n-per-scenario",
            "2",
            "--fail-if-violation-rate-above",
            "0.40",
        ]
    )
    assert fail_rc == 1
    captured = capsys.readouterr()
    assert "CI GATE FAILED" in captured.err
