"""Tests for DPDP Act 2023 / Rules 2025 retention purge, right to erasure (forget), audit_log, and I1 resume."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from voiceguard.cli import main as cli_main
from voiceguard.pipeline import AuditPipeline
from voiceguard.redact import has_pii
from voiceguard.rules import load_policies


def _rec(cid: str, txt: str = "I am an AI assistant. This call is recorded.") -> dict:
    return {
        "call_id": cid,
        "started_at": "2026-12-05T12:00:00+05:30",
        "turns": [{"speaker": "agent", "text": txt}],
    }


def test_dpdp_purge_keeps_metadata_and_preserves_i1_resume(tmp_path: Path) -> None:
    spec = load_policies()
    assert int(spec["thresholds"]["retention_days"]) == 90

    db = tmp_path / "dpdp_purge.db"
    pipe = AuditPipeline(db_path=db, seed=42)
    pipe.run_records([_rec("c_old", "I am an AI assistant. This call is recorded. We will arrest you!"), _rec("c_fresh")], workers=1)

    old_ts = (datetime.now(timezone.utc) - timedelta(days=120)).isoformat()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE verdicts SET processed_at = ? WHERE call_id = ?", (old_ts, "c_old"))
        conn.commit()

    rc = cli_main(["purge", "--db", str(db), "--actor", "qa:retention_job"])
    assert rc == 0

    v_old = pipe.get_verdict("c_old", actor="qa:inspector")
    v_fresh = pipe.get_verdict("c_fresh", actor="qa:inspector")
    assert v_old is not None
    assert v_old.status == "violation"
    assert [x.policy_id for x in v_old.violations] == ["THREAT_HARASSMENT"]
    assert v_old.redacted_turns == []
    assert v_fresh is not None
    assert len(v_fresh.redacted_turns) == 1

    # I1 resume after purge still skips both c_old and c_fresh cleanly.
    res2 = pipe.run_records([_rec("c_old"), _rec("c_fresh"), _rec("c_new")], workers=1)
    assert res2.resumed_count == 2
    assert res2.newly_processed_count == 1
    assert [v.call_id for v in res2.verdicts] == ["c_old", "c_fresh", "c_new"]

    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0] == 3


def test_dpdp_forget_audit_log_no_pii_and_kill_resume_after_deletion(tmp_path: Path) -> None:
    db = tmp_path / "dpdp_forget.db"
    pipe = AuditPipeline(db_path=db, seed=42)
    records = [
        _rec("c1"),
        _rec("c2", "Confirm PAN ABCDE1234F card 4242 4242 4242 4242."),
        _rec("c3"),
    ]
    pipe.run_records(records, workers=1)

    rc = cli_main(["forget", "--db", str(db), "--call-id", "c2", "--actor", "dpo:user_9876543210"])
    assert rc == 0

    assert pipe.get_verdict("c2", actor="dpo:check") is None
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM verdicts WHERE call_id = 'c2'").fetchone()[0] == 0

    # Verify audit_log tracks writes, reads, and deletions with zero raw PII.
    logs = pipe.list_audit_log()
    actions = [entry["action"] for entry in logs]
    assert "audit_run" in actions
    assert "forget_call" in actions
    assert "read_verdict" in actions
    forget_entry = next(e for e in logs if e["action"] == "forget_call")
    assert forget_entry["target_call_id"] == "c2"
    assert "9876543210" not in json.dumps(logs)
    assert not has_pii(json.dumps(logs))

    # I1 kill/resume after forget cleanly re-audits c2 + new c4 without losing c1/c3.
    updated_batch = [_rec("c1"), _rec("c2"), _rec("c3"), _rec("c4")]

    def _kill(_chunk_idx: int) -> None:
        raise RuntimeError("simulated mid-run crash")

    with pytest.raises(RuntimeError):
        pipe.run_records(updated_batch, workers=1, chunk_size=1, on_chunk_committed=_kill)

    res_final = pipe.run_records(updated_batch, workers=1, chunk_size=2)
    assert [v.call_id for v in res_final.verdicts] == ["c1", "c2", "c3", "c4"]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0] == 4
