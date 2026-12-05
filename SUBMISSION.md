# Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Rohit Kailas Suryawanshi
Institution & Roll: Vellore Institute of Technology | 23BCE10908
GitHub link: https://github.com/Rohitsuryawanshi19/yubi-challenge-rohit-suryawanshi
Target Commit Hash: <SHA_PLACEHOLDER>

## 1. Problem Definition
Autonomous voice agents handle 100,000+ regulated financial calls/day. Every transcript must be audited for compliance breaches (`AI_DISCLOSURE`, `RECORDING_CONSENT`, `PII_LEAK`, `OPT_OUT_RESPECT`, `CALLING_HOURS`, `THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`, `HUMAN_ESCALATION`) while enforcing six non-negotiable invariants: exactly-once verdicts (`I1`), determinism (`I2`), zero stored raw PII (`I3`), zero dropped `CRITICAL` calls (`I4`), crash-free handling of malformed/oversized payloads (`I5`), and multiprocess-to-single-process parity (`I6`).

## 2. Solution Approach with Usecase
A compliance team runs `make run` (or `voiceguard audit --in calls.jsonl --db out.db --workers 4`) on daily transcripts:
1. Input lines pass through a lenient Pydantic guard (`I5`) and PII redactor (`I3`).
2. Tier 1 (`rules.py`) checks deterministic YAML policies (opening windows, turn-sequence state machines, calling hours, Luhn-checked/spoken/Unicode PII).
3. Tier 2 (`classifier.py`) scores remaining semantic risks (`THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`) using calibrated TF-IDF + LogisticRegression.
4. `router.py` accepts `>= 0.70`, clears `<= 0.35`, and escalates `(0.35, 0.70)` to Tier 3 (`MockJudge` offline default; `LLMJudge` only if `VOICEGUARD_LLM_KEY` is set).
5. Trade-off: running cheap deterministic rules and batch-vectorized ML before selective Tier 3 judging avoids LLM latency/cost on ~95%+ of turns.

## 3. User Interface Design
- **CLI (`cli.py`)**: Five subcommands (`generate`, `audit`, `demo`, `bench`, `report`) print structured summary tables and JSON metrics to stdout.
- **HTML Report (`report.py`)**: Single self-contained `output/report.html` (`43,374` bytes, zero CDN/network calls) featuring summary KPI cards, per-policy P/R/F1/confusion table, severity bars, an inline SVG latency histogram, calibration reliability table, light/dark toggle, and JS-filterable violation drill-down with redacted evidence only.

## 4. System Architecture & Technical Approach
Each call $c$ is mapped to per-policy binary decisions plus a call-level status in `{clean, violation, needs_review}`. Precision/recall priorities follow severity: `CRITICAL` (`PII_LEAK`, `THREAT_HARASSMENT`) prioritizes recall via dual Luhn/spoken/Unicode redaction and Tier 2+3 escalation, whereas `MED`/`HIGH` state-machine rules prioritize exact turn-window boundaries to minimize false positives. Core structures use strict Pydantic models (`Turn`, `Call`, `Violation`, `Verdict`), precompiled YAML regex/state-machine handlers, sparse scipy TF-IDF matrices, and SQLite WAL tables (`verdicts` keyed by `call_id PRIMARY KEY`, `audit_runs` metadata). `multiprocessing.Pool` keeps workers stateless and pure while a single parent writer commits chunked `INSERT OR IGNORE` batches, avoiding SQLite write-lock contention.

## 5. Invariants, Concurrency & Edge Conditions
- **I1**: Input deduplication + `INSERT OR IGNORE` + chunked commits guarantee one row per `call_id`; simulated mid-run kills at 6,000/20,000 rows resumed cleanly to 20,000 unique rows.
- **I2/I6**: Fixed seeds and canonical JSON (excluding wall-clock latency) produce byte-identical hashes across runs and `workers=1` vs `workers=3`/`4`.
- **I3**: Hypothesis-injected PAN, Luhn cards, Aadhaar, phones, and OTPs never appear in SQLite, logs, or `report.html`.
- **I4**: `CRITICAL` calls bypass `sample_rate` and `judge_sample_rate` filtering.
- **I5**: Malformed JSON, missing `tz`, 0-turn, 1M-char turns, Unicode garbage, and judge exceptions return `needs_review`.
- **Edge cases**: Tested overlapping 8-policy calls, barge-in turns, `08:00`/`21:00` local tz offsets, Hinglish/fullwidth evasion, and linear regex runtime.

## 6. Empirical Benchmarks
All numbers measured offline (`--network none`) inside `python:3.11.9-slim` (`Linux 6.18.58.1-microsoft-standard-WSL2`, `Python 3.11.9`, `4` CPUs):
- **`make run` (`demo`, `20,000` heldout calls, `workers=4`)**: `Elapsed=21.2587s` (`Total demo wall time: 30.892s`), `Throughput=940.79 calls/s` (`81,284,256 calls/day`, `812.84x` 100k/day), `p50/p95/p99 = 0.415 / 0.713 / 1.106 ms`, `MICRO/MACRO F1 = 1.0000` (`3,627` violations, `0` FP/FN).
- **`make bench` (`100,000` calls, `output/bench.json`)**:
  - `workers=1`: `231.7649s`, `431.47 calls/s` (`37.28M/day`, `372.79x`), `p50/p95/p99 = 1.384 / 3.462 / 5.418 ms`.
  - `workers=4`: `175.942s`, `568.37 calls/s` (`49.11M/day`, `491.07x`), `p50/p95/p99 = 2.675 / 5.218 / 6.169 ms`.
- **`make test`**: `37 passed in 23.82s`.
- **Caveat**: Generated synthetic `train`/`heldout` splits (strictly disjoint templates) have cleaner signal separation than noisy real ASR audio transcripts; regex coverage cannot capture unseen slang without ML/LLM updates.

## 7. Trade-off Analysis & Scalability
At 10x+ scale (>1M calls/day), three bottlenecks emerge: single-node SQLite single-writer throughput, per-process TF-IDF model memory replication, and batch JSONL ingestion latency. Remediation: replace JSONL polling with partitioned Kafka topics; run stateless sharded workers writing to ClickHouse/PostgreSQL partitioned by `call_date` + `call_id`; serve Tier 2 embeddings/logits via a shared batched inference service; and route Tier 3 uncertain calls onto an async rate-limited LLM judge queue.

## 8. AI Assistance Audit Log
- **Tools used**: Antigravity coding assistant for scaffolding, test generation, and Docker verification.
- **Audit notes (to be completed by candidate from `AUDIT_NOTES.md`)**: `<!-- CANDIDATE_PLACEHOLDER: summarize real bugs/mistakes reviewed in AUDIT_NOTES.md -->`
