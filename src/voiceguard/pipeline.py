"""Idempotent, resume-safe, multiprocessing.Pool SQLite audit pipeline (I1-I6)."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from voiceguard.models import Verdict, fallback_call_id
from voiceguard.router import route_batch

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


def _eval_batch_worker(batch: list[tuple[int, Any]]) -> list[tuple[int, str, str, str | None, str, float]]:
    """Pure worker batch evaluation returning compact serialized rows:
    (idx, call_id, status, max_sev, canonical_json, latency_ms).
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
            (idx, v.call_id, v.status, v.max_severity(), v.to_canonical_json(), per_call_ms)
            for (idx, _), v in zip(batch, verdicts)
        ]
    except Exception as exc:
        per_call_ms = ((time.monotonic() - t0) * 1000.0) / max(1, len(batch))
        out = []
        for idx, raw in batch:
            v = Verdict(
                call_id=fallback_call_id(raw),
                violations=[],
                status="needs_review",
                tiers_run=[],
                redacted_turns=[],
                review_reason=f"worker_error:{type(exc).__name__}",
            )
            out.append((idx, v.call_id, v.status, None, v.to_canonical_json(), per_call_ms))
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
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.policy_path = str(policy_path) if policy_path else None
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
                return
            except sqlite3.OperationalError:
                if mode == "DELETE":
                    raise
                for suffix in ("-wal", "-shm"):
                    p = Path(f"{self.db_path}{suffix}")
                    if p.exists():
                        p.unlink()

    def _existing_verdicts(self) -> dict[str, tuple[Verdict, float]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT call_id, verdict_json, latency_ms FROM verdicts").fetchall()
        return {
            cid: (Verdict.model_validate_json(vjson), float(lat))
            for cid, vjson, lat in rows
        }

    def run_records(
        self,
        records: Iterable[Any],
        workers: int = 1,
        sample_rate: float = 1.0,
        judge_sample_rate: float = 1.0,
        chunk_size: int = 500,
        on_chunk_committed: Callable[[int], None] | None = None,
    ) -> PipelineResult:
        """Audit iterable of raw records idempotently in chunked batches."""
        started_iso = _utc_now_iso()
        t_start = time.monotonic()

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
                    buf: list[tuple[int, str, str, str | None, str, float]] = []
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
        raw_results: list[tuple[int, str, str, str | None, str, float]],
        newly_raw: dict[str, tuple[str, str | None, float]],
    ) -> None:
        raw_results.sort(key=lambda r: r[0])
        now_iso = _utc_now_iso()
        rows = []
        for idx, cid, status, max_sev, vjson, lat_ms in raw_results:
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
        )
