"""Idempotent, resume-safe, multiprocessing.Pool SQLite audit pipeline (I1-I6)."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from voiceguard.metrics import classify_call_resolution_tier
from voiceguard.models import Verdict, fallback_call_id
from voiceguard.redact import has_pii, redact_text
from voiceguard.router import route_batch
from voiceguard.rules import load_policies, resolve_policy_path

_WORKER_SEED: int = 42
_WORKER_POLICY_PATH: str | None = None
_WORKER_JUDGE_SAMPLE_RATE: float = 1.0
_WORKER_MODEL_PATH: str | None = None
_WORKER_CLF: Any = None


def _init_worker(
    seed: int,
    policy_path: str | None,
    judge_sample_rate: float,
    model_path: str | None,
) -> None:
    """Initialize deterministic Tier 1/2 state once per pure worker process."""
    global _WORKER_SEED, _WORKER_POLICY_PATH, _WORKER_JUDGE_SAMPLE_RATE, _WORKER_MODEL_PATH, _WORKER_CLF
    # Prevent OpenMP/BLAS thread oversubscription across concurrent pool processes.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    _WORKER_SEED = seed
    _WORKER_POLICY_PATH = policy_path
    _WORKER_JUDGE_SAMPLE_RATE = judge_sample_rate
    _WORKER_MODEL_PATH = model_path
    from voiceguard.classifier import SemanticViolationClassifier, get_classifier
    from voiceguard.rules import get_rule_engine

    get_rule_engine(policy_path)
    if model_path and Path(model_path).exists():
        _WORKER_CLF = SemanticViolationClassifier.load(model_path)
    else:
        _WORKER_CLF = get_classifier(seed=seed)


_WorkerRow = tuple[int, str, str, str | None, str, float, str, tuple[str, ...], tuple[str, ...]]


def _eval_batch_worker(batch: list[tuple[int, Any]]) -> list[_WorkerRow]:
    """Pure worker batch evaluation returning compact serialized rows:
    (idx, call_id, status, max_sev, canonical_json, latency_ms, resolved_tier, sevs, tiers).
    """
    t0 = time.monotonic()
    raws = [raw for _, raw in batch]
    try:
        verdicts = route_batch(
            raws,
            seed=_WORKER_SEED,
            policy_path=_WORKER_POLICY_PATH,
            classifier=_WORKER_CLF,
            judge_sample_rate=_WORKER_JUDGE_SAMPLE_RATE,
        )
        batch_ms = (time.monotonic() - t0) * 1000.0
        per_call_ms = batch_ms / max(1, len(batch))
        return [
            (
                idx,
                v.call_id,
                v.status,
                v.max_severity(),
                v.to_canonical_json(),
                per_call_ms,
                classify_call_resolution_tier(v.tiers_run, [viol.tier for viol in v.violations]),
                tuple(viol.severity for viol in v.violations),
                tuple(str(viol.tier) for viol in v.violations),
            )
            for (idx, _), v in zip(batch, verdicts)
        ]
    except Exception as exc:
        per_call_ms = ((time.monotonic() - t0) * 1000.0) / max(1, len(batch))
        out: list[_WorkerRow] = []
        for idx, raw in batch:
            v = Verdict(
                call_id=fallback_call_id(raw),
                violations=[],
                status="needs_review",
                tiers_run=[],
                redacted_turns=[],
                review_reason=f"worker_error:{type(exc).__name__}",
            )
            out.append((idx, v.call_id, v.status, None, v.to_canonical_json(), per_call_ms, "unrouted", (), ()))
        return out


@dataclass
class PipelineResult:
    """Output bundle from running AuditPipeline."""

    verdicts: list[Verdict]
    latencies_ms: list[float]
    total_elapsed_s: float
    throughput_calls_per_sec: float
    resumed_count: int
    duplicates_skipped: int
    newly_processed_count: int
    summary: dict[str, Any] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iter_chunks(items: list[tuple[int, Any]], chunk_size: int) -> Iterable[list[tuple[int, Any]]]:
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


class AuditPipeline:
    """SQLite WAL single-writer, resume-safe, deterministic audit pipeline."""

    def __init__(
        self,
        db_path: str | Path,
        seed: int = 42,
        policy_path: str | Path | None = None,
        model_path: str | Path | None = None,
        profile: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        if policy_path is not None or (profile is not None and profile != "default"):
            self.policy_path: str | None = str(resolve_policy_path(profile=profile, policy_path=policy_path))
        else:
            self.policy_path = None
        self.model_path = str(model_path) if model_path else None
        self._journal_mode = "WAL"
        self._ensure_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db_path, timeout=30.0)) as conn:
            try:
                conn.execute(f"PRAGMA journal_mode={self._journal_mode};")
            except sqlite3.OperationalError:
                self._journal_mode = "DELETE"
                conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn

    def _ensure_schema(self) -> None:
        for mode in ("WAL", "DELETE"):
            self._journal_mode = mode
            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS verdicts (
                            call_id TEXT PRIMARY KEY,
                            status TEXT NOT NULL,
                            verdict_json TEXT NOT NULL,
                            processed_at TEXT NOT NULL,
                            input_order INTEGER NOT NULL,
                            max_severity TEXT,
                            latency_ms REAL NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS audit_runs (
                            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            started_at TEXT NOT NULL,
                            finished_at TEXT NOT NULL,
                            total_input INTEGER NOT NULL,
                            newly_processed INTEGER NOT NULL,
                            duplicates_skipped INTEGER NOT NULL,
                            resumed_skipped INTEGER NOT NULL,
                            workers INTEGER NOT NULL,
                            elapsed_s REAL NOT NULL,
                            throughput_cps REAL NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS audit_log (
                            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            created_at TEXT NOT NULL,
                            actor TEXT NOT NULL,
                            action TEXT NOT NULL,
                            target_call_id TEXT NOT NULL DEFAULT '',
                            detail TEXT NOT NULL DEFAULT ''
                        )
                        """
                    )
                return
            except sqlite3.OperationalError:
                if mode == "DELETE":
                    raise
                for suffix in ("-wal", "-shm"):
                    p = Path(f"{self.db_path}{suffix}")
                    if p.exists():
                        p.unlink()

    def _safe_audit_str(self, value: str) -> str:
        red = redact_text(value)
        return "[REDACTED]" if has_pii(red) else red

    def _insert_audit_log(
        self,
        conn: sqlite3.Connection,
        actor: str,
        action: str,
        target_call_id: str = "",
        detail: str = "",
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_log (created_at, actor, action, target_call_id, detail)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                _utc_now_iso(),
                self._safe_audit_str(actor),
                self._safe_audit_str(action),
                self._safe_audit_str(target_call_id),
                self._safe_audit_str(detail),
            ),
        )

    def get_verdict(self, call_id: str, actor: str = "api:read") -> Verdict | None:
        """Read a single stored verdict and record read access in audit_log."""
        with self._connect() as conn:
            row = conn.execute("SELECT verdict_json FROM verdicts WHERE call_id = ?", (call_id,)).fetchone()
            self._insert_audit_log(
                conn,
                actor=actor,
                action="read_verdict",
                target_call_id=call_id,
                detail=f"found={row is not None}",
            )
            conn.commit()
        return Verdict.model_validate_json(row[0]) if row else None

    def list_audit_log(self) -> list[dict[str, Any]]:
        """Return all DPDP access/deletion audit_log entries in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT log_id, created_at, actor, action, target_call_id, detail FROM audit_log ORDER BY log_id ASC"
            ).fetchall()
        return [
            {
                "log_id": int(lid),
                "created_at": created_at,
                "actor": actor,
                "action": action,
                "target_call_id": target_call_id,
                "detail": detail,
            }
            for lid, created_at, actor, action, target_call_id, detail in rows
        ]

    def purge_expired_transcripts(
        self,
        retention_days: int | None = None,
        as_of: datetime | None = None,
        actor: str = "cli:purge",
    ) -> int:
        """DPDP retention enforcement: strip redacted_turns older than retention_days, keeping verdict metadata."""
        if retention_days is None:
            spec = load_policies(resolve_policy_path(policy_path=self.policy_path))
            days = int(spec.get("thresholds", {}).get("retention_days", 90))
        else:
            days = int(retention_days)
        now_dt = as_of if as_of is not None else datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        cutoff = now_dt - timedelta(days=days)

        purged = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT call_id, verdict_json, processed_at FROM verdicts").fetchall()
            updates: list[tuple[str, str]] = []
            for cid, vjson, proc_at in rows:
                try:
                    dt = datetime.fromisoformat(proc_at)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if dt < cutoff:
                    verdict = Verdict.model_validate_json(vjson)
                    if verdict.redacted_turns:
                        stripped = verdict.model_copy(update={"redacted_turns": []}).to_canonical_json()
                        updates.append((stripped, cid))
            if updates:
                conn.executemany("UPDATE verdicts SET verdict_json = ? WHERE call_id = ?", updates)
                purged = len(updates)
            self._insert_audit_log(
                conn,
                actor=actor,
                action="purge_transcripts",
                detail=f"retention_days={days};purged_count={purged}",
            )
            conn.commit()
        return purged

    def forget_call(self, call_id: str, actor: str = "cli:forget") -> int:
        """DPDP right to erasure: permanently delete all stored rows for call_id."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM verdicts WHERE call_id = ?", (call_id,))
            deleted = int(cur.rowcount or 0)
            self._insert_audit_log(
                conn,
                actor=actor,
                action="forget_call",
                target_call_id=call_id,
                detail=f"deleted_rows={deleted}",
            )
            conn.commit()
        return deleted

    def _existing_verdicts(self) -> dict[str, tuple[Verdict, float]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT call_id, verdict_json, latency_ms FROM verdicts").fetchall()
        return {
            cid: (Verdict.model_validate_json(vjson), float(lat))
            for cid, vjson, lat in rows
        }

    def _run_streaming_summary(
        self,
        records: Iterable[Any],
        workers: int,
        judge_sample_rate: float,
        chunk_size: int,
        on_chunk_committed: Callable[[int], None] | None,
        started_iso: str,
        t_start: float,
    ) -> PipelineResult:
        """True bounded-memory streaming pipeline for large benchmarks (e.g. 1M+ calls)."""
        with self._connect() as conn:
            seen_keys = {row[0] for row in conn.execute("SELECT call_id FROM verdicts").fetchall()}

        total_input = 0
        duplicates_skipped = 0
        resumed_count = len(seen_keys)
        unique_count = 0
        newly_processed = 0

        status_counts = {"clean": 0, "violation": 0, "needs_review": 0}
        severity_counts = {"LOW": 0, "MED": 0, "HIGH": 0, "CRITICAL": 0}
        tier_violation_counts = {"1": 0, "2": 0, "3": 0}
        tier_resolved_counts = {"tier1": 0, "tier2": 0, "tier3": 0, "unrouted": 0}
        latencies: list[float] = []

        window_size = 20000
        sub_size = min(chunk_size, 250)

        def _consume_rows(conn: sqlite3.Connection, rows_batch: list[_WorkerRow]) -> None:
            nonlocal newly_processed
            rows_batch.sort(key=lambda r: r[0])
            now_iso = _utc_now_iso()
            db_rows = []
            for idx, cid, status, max_sev, vjson, lat_ms, r_tier, sevs, tiers in rows_batch:
                db_rows.append((cid, status, vjson, now_iso, idx, max_sev, lat_ms))
                status_counts[status] = status_counts.get(status, 0) + 1
                tier_resolved_counts[r_tier] = tier_resolved_counts.get(r_tier, 0) + 1
                for sv in sevs:
                    severity_counts[sv] = severity_counts.get(sv, 0) + 1
                for tr in tiers:
                    tier_violation_counts[tr] = tier_violation_counts.get(tr, 0) + 1
                latencies.append(lat_ms)
            conn.executemany(
                """
                INSERT OR IGNORE INTO verdicts (
                    call_id, status, verdict_json, processed_at, input_order, max_severity, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                db_rows,
            )
            conn.commit()
            newly_processed += len(db_rows)

        def _iter_pending_windows() -> Iterator[list[tuple[int, Any]]]:
            nonlocal total_input, duplicates_skipped, unique_count
            win: list[tuple[int, Any]] = []
            for raw in records:
                total_input += 1
                key = fallback_call_id(raw)
                if key in seen_keys:
                    duplicates_skipped += 1
                    continue
                seen_keys.add(key)
                win.append((unique_count, raw))
                unique_count += 1
                if len(win) >= window_size:
                    yield win
                    win = []
            if win:
                yield win

        chunk_idx = 0
        with self._connect() as conn:
            if workers > 1:
                ctx = mp.get_context()
                with ctx.Pool(
                    processes=workers,
                    initializer=_init_worker,
                    initargs=(self.seed, self.policy_path, judge_sample_rate, self.model_path),
                ) as pool:
                    buf: list[_WorkerRow] = []
                    for window in _iter_pending_windows():
                        for sub_res in pool.imap_unordered(
                            _eval_batch_worker,
                            _iter_chunks(window, sub_size),
                            chunksize=1,
                        ):
                            buf.extend(sub_res)
                            if len(buf) >= chunk_size:
                                _consume_rows(conn, buf)
                                buf.clear()
                                if on_chunk_committed:
                                    on_chunk_committed(chunk_idx)
                                chunk_idx += 1
                    if buf:
                        _consume_rows(conn, buf)
                        buf.clear()
                        if on_chunk_committed:
                            on_chunk_committed(chunk_idx)
            else:
                _init_worker(self.seed, self.policy_path, judge_sample_rate, self.model_path)
                for window in _iter_pending_windows():
                    for chunk in _iter_chunks(window, chunk_size):
                        _consume_rows(conn, _eval_batch_worker(chunk))
                        if on_chunk_committed:
                            on_chunk_committed(chunk_idx)
                        chunk_idx += 1

        elapsed_s = max(1e-6, time.monotonic() - t_start)
        throughput = round(newly_processed / elapsed_s, 2)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_runs (
                    started_at, finished_at, total_input, newly_processed,
                    duplicates_skipped, resumed_skipped, workers, elapsed_s, throughput_cps
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_iso,
                    _utc_now_iso(),
                    total_input,
                    newly_processed,
                    duplicates_skipped,
                    resumed_count,
                    workers,
                    round(elapsed_s, 4),
                    throughput,
                ),
            )
            self._insert_audit_log(
                conn,
                actor="pipeline:stream",
                action="audit_run",
                detail=f"workers={workers};newly={newly_processed};resumed={resumed_count}",
            )
            conn.commit()

        return PipelineResult(
            verdicts=[],
            latencies_ms=latencies,
            total_elapsed_s=elapsed_s,
            throughput_calls_per_sec=throughput,
            resumed_count=resumed_count,
            duplicates_skipped=duplicates_skipped,
            newly_processed_count=newly_processed,
            summary={
                "total_calls": newly_processed,
                "status_counts": status_counts,
                "severity_counts": severity_counts,
                "tier_violation_counts": tier_violation_counts,
                "tier_resolved_counts": tier_resolved_counts,
            },
        )

    def run_records(
        self,
        records: Iterable[Any],
        workers: int = 1,
        sample_rate: float = 1.0,
        judge_sample_rate: float = 1.0,
        chunk_size: int = 500,
        on_chunk_committed: Callable[[int], None] | None = None,
        collect_verdicts: bool = True,
    ) -> PipelineResult:
        """Audit iterable of raw records idempotently in chunked batches."""
        started_iso = _utc_now_iso()
        t_start = time.monotonic()
        if not collect_verdicts and sample_rate >= 1.0:
            return self._run_streaming_summary(
                records=records,
                workers=workers,
                judge_sample_rate=judge_sample_rate,
                chunk_size=chunk_size,
                on_chunk_committed=on_chunk_committed,
                started_iso=started_iso,
                t_start=t_start,
            )

        total_input = 0
        duplicates_skipped = 0
        deduped: list[tuple[int, str, Any]] = []
        seen_keys: set[str] = set()

        for raw in records:
            total_input += 1
            key = fallback_call_id(raw)
            if key in seen_keys:
                duplicates_skipped += 1
                continue
            seen_keys.add(key)
            deduped.append((len(deduped), key, raw))

        existing = self._existing_verdicts()
        pending: list[tuple[int, Any]] = []
        resumed_count = 0
        for idx, key, raw in deduped:
            if key in existing:
                resumed_count += 1
            else:
                pending.append((idx, raw))

        newly_processed = 0
        newly_raw: dict[str, tuple[str, str | None, float]] = {}

        if pending:
            if workers > 1:
                ctx = mp.get_context()
                sub_size = min(chunk_size, max(8, min(250, (len(pending) + workers * 4 - 1) // (workers * 4))))
                with self._connect() as conn, ctx.Pool(
                    processes=workers,
                    initializer=_init_worker,
                    initargs=(self.seed, self.policy_path, judge_sample_rate, self.model_path),
                ) as pool:
                    buf: list[_WorkerRow] = []
                    chunk_idx = 0
                    for sub_res in pool.imap_unordered(
                        _eval_batch_worker,
                        _iter_chunks(pending, sub_size),
                        chunksize=1,
                    ):
                        buf.extend(sub_res)
                        if len(buf) >= chunk_size:
                            self._commit_chunk_conn(conn, buf, newly_raw)
                            newly_processed += len(buf)
                            buf.clear()
                            if on_chunk_committed:
                                on_chunk_committed(chunk_idx)
                            chunk_idx += 1
                    if buf:
                        self._commit_chunk_conn(conn, buf, newly_raw)
                        newly_processed += len(buf)
                        buf.clear()
                        if on_chunk_committed:
                            on_chunk_committed(chunk_idx)
            else:
                _init_worker(self.seed, self.policy_path, judge_sample_rate, self.model_path)
                with self._connect() as conn:
                    for chunk_idx, chunk in enumerate(_iter_chunks(pending, chunk_size)):
                        flat = _eval_batch_worker(chunk)
                        self._commit_chunk_conn(conn, flat, newly_raw)
                        newly_processed += len(flat)
                        if on_chunk_committed:
                            on_chunk_committed(chunk_idx)

        all_verdicts: list[Verdict] = []
        all_latencies: list[float] = []
        for _, key, _ in deduped:
            if key in existing:
                v, lat = existing[key]
                max_sev = v.max_severity()
            else:
                vjson, max_sev, lat = newly_raw[key]
                v = None
            if sample_rate < 1.0 and max_sev != "CRITICAL":
                bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                if bucket > sample_rate:
                    continue
            if v is None:
                v = Verdict.model_validate_json(vjson)
            all_verdicts.append(v)
            all_latencies.append(lat)

        elapsed_s = max(1e-6, time.monotonic() - t_start)
        throughput = round(len(deduped) / elapsed_s, 2)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_runs (
                    started_at, finished_at, total_input, newly_processed,
                    duplicates_skipped, resumed_skipped, workers, elapsed_s, throughput_cps
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_iso,
                    _utc_now_iso(),
                    total_input,
                    newly_processed,
                    duplicates_skipped + resumed_count,
                    resumed_count,
                    workers,
                    round(elapsed_s, 4),
                    throughput,
                ),
            )
            self._insert_audit_log(
                conn,
                actor="pipeline:run",
                action="audit_run",
                detail=f"workers={workers};newly={newly_processed};resumed={resumed_count}",
            )
            conn.commit()

        return PipelineResult(
            verdicts=all_verdicts,
            latencies_ms=all_latencies,
            total_elapsed_s=elapsed_s,
            throughput_calls_per_sec=throughput,
            resumed_count=resumed_count,
            duplicates_skipped=duplicates_skipped + resumed_count,
            newly_processed_count=newly_processed,
        )

    def _commit_chunk_conn(
        self,
        conn: sqlite3.Connection,
        raw_results: list[_WorkerRow],
        newly_raw: dict[str, tuple[str, str | None, float]],
    ) -> None:
        raw_results.sort(key=lambda r: r[0])
        now_iso = _utc_now_iso()
        rows = []
        for idx, cid, status, max_sev, vjson, lat_ms, *_ in raw_results:
            newly_raw[cid] = (vjson, max_sev, lat_ms)
            rows.append((cid, status, vjson, now_iso, idx, max_sev, lat_ms))
        conn.executemany(
            """
            INSERT OR IGNORE INTO verdicts (
                call_id, status, verdict_json, processed_at, input_order, max_severity, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    def run_jsonl(
        self,
        input_path: str | Path,
        workers: int = 1,
        sample_rate: float = 1.0,
        judge_sample_rate: float = 1.0,
        chunk_size: int = 500,
        on_chunk_committed: Callable[[int], None] | None = None,
        collect_verdicts: bool = True,
    ) -> PipelineResult:
        """Stream non-empty JSONL lines (preserving malformed lines for I5) and run audit."""

        def _line_iter() -> Iterable[str]:
            with Path(input_path).open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        yield stripped

        return self.run_records(
            _line_iter(),
            workers=workers,
            sample_rate=sample_rate,
            judge_sample_rate=judge_sample_rate,
            chunk_size=chunk_size,
            on_chunk_committed=on_chunk_committed,
            collect_verdicts=collect_verdicts,
        )
