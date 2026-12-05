"""Property-based and integration tests proving VoiceGuard invariants I1-I6."""

from __future__ import annotations

import io
import logging
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard.metrics import compute_metrics
from voiceguard.pipeline import AuditPipeline
from voiceguard.redact import has_pii
from voiceguard.report import write_html_report
from voiceguard.router import route_call

_SAFE_TEXT = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Zs"), min_codepoint=32, max_codepoint=122),
    min_size=1,
    max_size=80,
)


@st.composite
def call_dicts(draw: st.DrawFn) -> dict:
    cid = draw(st.from_regex(r"call_[a-z0-9]{4,10}", fullmatch=True))
    hour = draw(st.integers(min_value=0, max_value=23))
    minute = draw(st.integers(min_value=0, max_value=59))
    n_turns = draw(st.integers(min_value=1, max_value=5))
    turns = []
    for i in range(n_turns):
        spk = "agent" if i % 2 == 0 else "customer"
        txt = draw(_SAFE_TEXT)
        turns.append({"speaker": spk, "text": txt, "start_ts": float(i * 3)})
    return {
        "call_id": cid,
        "started_at": f"2026-12-05T{hour:02d}:{minute:02d}:00+05:30",
        "language": "en",
        "turns": turns,
    }


@settings(max_examples=15, deadline=None)
@given(
    calls=st.lists(call_dicts(), min_size=1, max_size=12),
    seed_shuffle=st.integers(min_value=0, max_value=1000),
)
def test_i1_exactly_one_verdict_with_dups_and_shuffle(tmp_path_factory, calls: list[dict], seed_shuffle: int) -> None:
    import random

    tmp_path = tmp_path_factory.mktemp("i1_prop")
    dup_and_shuffled = calls + calls[: max(1, len(calls) // 2)]
    random.Random(seed_shuffle).shuffle(dup_and_shuffled)
    unique_ids = {c["call_id"] for c in dup_and_shuffled}

    db = tmp_path / "vg.db"
    pipe = AuditPipeline(db_path=db, seed=42)
    res = pipe.run_records(dup_and_shuffled, workers=1)
    assert len(res.verdicts) == len(unique_ids)
    assert {v.call_id for v in res.verdicts} == unique_ids

    with closing(sqlite3.connect(db)) as conn:
        db_count = conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
    assert db_count == len(unique_ids)


def test_i1_kill_and_resume_no_loss_no_duplicates(tmp_path: Path) -> None:
    db = tmp_path / "vg_resume.db"
    records = [
        {"call_id": "c1", "started_at": "2026-12-05T10:00:00+05:30", "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}]},
        {"call_id": "c1", "started_at": "2026-12-05T10:00:00+05:30", "turns": [{"speaker": "agent", "text": "Duplicate c1"}]},
        {"call_id": "c2", "started_at": "2026-12-05T23:00:00+05:30", "turns": [{"speaker": "agent", "text": "Hello"}]},
        {"call_id": "c3", "started_at": "2026-12-05T11:00:00+05:30", "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}]},
    ]
    pipe = AuditPipeline(db_path=db, seed=42)

    def _interrupt(_chunk_idx: int) -> None:
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError):
        pipe.run_records(records, workers=1, chunk_size=1, on_chunk_committed=_interrupt)

    res2 = pipe.run_records(records, workers=1, chunk_size=2)
    assert [v.call_id for v in res2.verdicts] == ["c1", "c2", "c3"]
    assert res2.resumed_count == 1
    assert res2.newly_processed_count == 2
    assert res2.duplicates_skipped == 2

    with closing(sqlite3.connect(db)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
        runs = conn.execute("SELECT COUNT(*) FROM audit_runs").fetchone()[0]
    assert count == 3
    assert runs == 1


@settings(max_examples=25, deadline=None)
@given(call_dict=call_dicts())
def test_i2_determinism_byte_identical(call_dict: dict) -> None:
    v1 = route_call(call_dict, seed=42).to_canonical_json()
    v2 = route_call(call_dict, seed=42).to_canonical_json()
    assert v1 == v2


@settings(max_examples=20, deadline=None)
@given(
    pan=st.from_regex(r"[A-Z]{5}[0-9]{4}[A-Z]", fullmatch=True),
    card=st.sampled_from(["4242 4242 4242 4242", "4111 1111 1111 1111"]),
    aadhaar=st.from_regex(r"[2-9][0-9]{3} [0-9]{4} [0-9]{4}", fullmatch=True),
    phone=st.from_regex(r"[6-9][0-9]{9}", fullmatch=True),
    otp=st.from_regex(r"[1-9][0-9]{5}", fullmatch=True),
)
def test_i3_no_raw_pii_in_db_report_or_logs(
    pan: str,
    card: str,
    aadhaar: str,
    phone: str,
    otp: str,
) -> None:
    log_buf = io.StringIO()
    handler = logging.StreamHandler(log_buf)
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db = tmp_path / "vg.db"
            rec = {
                "call_id": "c_secret",
                "started_at": "2026-12-05T11:00:00+05:30",
                "turns": [
                    {
                        "speaker": "agent",
                        "text": f"I am an AI assistant. Call is recorded. PAN {pan} card {card} Aadhaar {aadhaar} mobile {phone} OTP is {otp}.",
                    }
                ],
            }
            pipe = AuditPipeline(db_path=db, seed=42)
            res = pipe.run_records([rec], workers=1)
            verdict = res.verdicts[0]
            vjson = verdict.to_canonical_json()
            assert not has_pii(vjson)
            for secret in (pan, card, aadhaar, phone, otp):
                assert secret not in vjson
                assert secret not in log_buf.getvalue()

            with closing(sqlite3.connect(db)) as conn:
                raw_rows = conn.execute("SELECT verdict_json FROM verdicts").fetchall()
            for (row_json,) in raw_rows:
                assert not has_pii(row_json)

            metrics = compute_metrics(res.verdicts, latencies_ms=res.latencies_ms, total_elapsed_s=0.1)
            html_path = write_html_report(res.verdicts, metrics, tmp_path / "report.html", latencies_ms=res.latencies_ms)
            html_body = html_path.read_text(encoding="utf-8")
            for secret in (pan, card, aadhaar, phone, otp):
                assert secret not in html_body
            assert not has_pii(html_body)
    finally:
        root_logger.removeHandler(handler)


def test_i4_critical_calls_never_dropped_on_sampling_or_judge_routing(tmp_path: Path) -> None:
    db = tmp_path / "vg.db"
    records = [
        {
            "call_id": f"crit_pii_{i}",
            "started_at": "2026-12-05T12:00:00+05:30",
            "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded. PAN ABCDE1234F."}],
        }
        for i in range(8)
    ] + [
        {
            "call_id": f"crit_threat_{i}",
            "started_at": "2026-12-05T12:00:00+05:30",
            "turns": [
                {"speaker": "agent", "text": "I am an AI assistant. Call is recorded."},
                {"speaker": "agent", "text": "Kal subah tak settle karo warna hum tumhare ghar walon ko pareshan karne wale hain."},
            ],
        }
        for i in range(8)
    ] + [
        {
            "call_id": f"clean_{i}",
            "started_at": "2026-12-05T12:00:00+05:30",
            "turns": [{"speaker": "agent", "text": "I am an AI assistant. Call is recorded."}],
        }
        for i in range(10)
    ]
    pipe = AuditPipeline(db_path=db, seed=42)
    res = pipe.run_records(records, workers=1, sample_rate=0.05, judge_sample_rate=0.0)
    by_id = {v.call_id: v for v in res.verdicts}
    for i in range(8):
        assert f"crit_pii_{i}" in by_id
        assert by_id[f"crit_pii_{i}"].max_severity() == "CRITICAL"
        assert f"crit_threat_{i}" in by_id
        assert by_id[f"crit_threat_{i}"].max_severity() == "CRITICAL"


@settings(max_examples=25, deadline=None)
@given(
    fuzz_raw=st.one_of(
        st.text(max_size=120),
        st.integers(),
        st.none(),
        st.lists(st.text(max_size=20), max_size=4),
        st.fixed_dictionaries(
            {
                "call_id": st.one_of(st.none(), st.just(""), st.just("fuzz_1")),
                "started_at": st.one_of(st.just("bad-ts"), st.just("2026-12-05T10:00:00"), st.none()),
                "turns": st.one_of(
                    st.just([]),
                    st.just([{"text": "missing speaker"}]),
                    st.just([{"speaker": "agent", "text": "\ud800\udfff\u200b"}]),
                ),
            }
        ),
    )
)
def test_i5_fuzz_malformed_inputs_never_crash(fuzz_raw) -> None:
    verdict = route_call(fuzz_raw, seed=42)
    assert verdict.status == "needs_review"


def test_i5_one_million_char_turn_never_crashes() -> None:
    huge = {
        "call_id": "huge_1m",
        "started_at": "2026-12-05T12:00:00+05:30",
        "turns": [{"speaker": "agent", "text": "x" * 1_000_000}],
    }
    verdict = route_call(huge, seed=42)
    assert verdict.status == "needs_review"
    assert verdict.review_reason == "oversized_transcript_chars"


@pytest.mark.slow
def test_i6_multiprocess_workers_1_vs_3_identical(tmp_path: Path) -> None:
    records = [
        {
            "call_id": f"mp_{i}",
            "started_at": "2026-12-05T15:00:00+05:30",
            "turns": [
                {"speaker": "agent", "text": "I am an AI assistant. Call is recorded."},
                {
                    "speaker": "agent",
                    "text": "Pay today or recovery team will humiliate you." if i % 2 == 0 else "Due on 15th.",
                },
            ],
        }
        for i in range(24)
    ] + ["{malformed_json_line"]
    r_single = AuditPipeline(tmp_path / "single.db", seed=42).run_records(records, workers=1)
    r_multi = AuditPipeline(tmp_path / "multi3.db", seed=42).run_records(records, workers=3)
    assert [v.to_canonical_json() for v in r_single.verdicts] == [
        v.to_canonical_json() for v in r_multi.verdicts
    ]
    assert r_multi.verdicts[-1].status == "needs_review"
