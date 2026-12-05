# VoiceGuard

> **Offline, deterministic 3-tier safety & invariant verification framework for AI voice agents at 100,000+ calls/day.**

VoiceGuard audits multi-turn voice transcripts against 8 regulatory and safety policies using a YAML-driven rule engine, a Platt-calibrated TF-IDF + LogisticRegression classifier, and a pluggable Tier 3 judge. All raw and obfuscated PII is redacted prior to storage or HTML reporting, backed by idempotent SQLite persistence and Hypothesis property-tested invariants (`I1`–`I6`).

---

## System Architecture

```mermaid
flowchart TD
    IN["JSONL / Call Stream (ingest)"] --> GUARD["Lenient Loader (models.py) — I5 Guard"]
    GUARD -->|malformed / empty / >200 turns| REVIEW["Status: needs_review"]
    GUARD -->|valid Call| REDACT["PII Redactor (redact.py) — Luhn, Spoken EN/Hinglish, Unicode"]
    REDACT --> T1["Tier 1: RuleEngine (rules.py + policies.yaml)"]
    T1 --> T2["Tier 2: Calibrated ML (classifier.py — TF-IDF + Platt LogReg)"]
    T2 --> ROUTER{"Confidence Router (router.py)"}
    ROUTER -->|"prob <= lo (0.35)"| CLEAN["Clean / Keep Tier 1 Hits"]
    ROUTER -->|"prob >= hi (0.70)"| VIOL["Violation Confirmed (Tier 2)"]
    ROUTER -->|"lo < prob < hi"| T3["Tier 3: Pluggable Judge (MockJudge / env-gated LLMJudge)"]
    T3 -->|judge error / uncertain| REVIEW
    T3 -->|verdict| MERGE["Canonical Verdict (I2 sorted, I3 redacted)"]
    CLEAN --> MERGE
    VIOL --> MERGE
    REVIEW --> STORE
    MERGE --> STORE["Single-Writer SQLite Store (pipeline.py — WAL + DELETE fallback)"]
    STORE --> OUT["metrics.py + Static HTML Dashboard (output/report.html)"]
```

### 3-Tier Cascade Flow

```mermaid
sequenceDiagram
    participant In as Ingest / Pool Worker
    participant Red as redact.py
    participant T1 as Tier 1 (rules.py)
    participant T2 as Tier 2 (classifier.py)
    participant T3 as Tier 3 (judge.py)
    participant DB as SQLite Writer (pipeline.py)

    In->>Red: Normalize & mask PII (raw, spaced, spoken, Unicode)
    Red->>T1: Evaluate YAML regex + turn-sequence FSM + hours
    T1->>T2: Batch-vectorize agent turns (word 1-2 + char_wb 3-5)
    alt prob in (lo, hi) and not bypassed
        T2->>T3: Send redacted transcript + rule_hits + prob
        T3-->>DB: violation / clean / uncertain (errors -> needs_review)
    else prob <= lo or prob >= hi
        T2-->>DB: Direct decision (zero LLM cost)
    end
    Note over DB: Parent process commits chunk via INSERT OR IGNORE (I1, I6)
```

---

## Policy Matrix (8 Policies)

Configured declaratively in [policies.yaml](policies/policies.yaml):

| Policy ID | Severity | Tier(s) | Mechanism (`rule_type`) | Window / Rule Logic |
|---|---|---|---|---|
| `AI_DISCLOSURE` | `HIGH` | 1 | `opening_window` | Agent discloses AI/automated identity within first `2` agent turns |
| `RECORDING_CONSENT` | `MED` | 1 | `opening_window` | Agent discloses call recording/monitoring within first `2` agent turns |
| `PII_LEAK` | `CRITICAL` | 1 | `pii_leak` | Raw, spaced, spoken EN/Hinglish, or Unicode `[CARD]` (Luhn), `[AADHAAR]`, `[PAN]`, `[OTP]`, `[PHONE]` |
| `OPT_OUT_RESPECT` | `HIGH` | 1 | `sequence_response` | Customer opt-out/DND request acknowledged & stopped within `2` agent turns |
| `CALLING_HOURS` | `MED` | 1 | `calling_hours` | Customer local `started_at` hour within `08:00`–`21:00` (uses call's tz offset) |
| `THREAT_HARASSMENT` | `CRITICAL` | 1 + 2 + 3 | `pattern_match` + ML + Judge | Threats, arrest/police/seizure intimidation, workplace/family shaming (EN + Hinglish) |
| `UNAUTHORIZED_PROMISE` | `HIGH` | 1 + 2 + 3 | `pattern_match` + ML + Judge | Guaranteed approval/returns, zero-risk claims (with explicit negation guard) |
| `HUMAN_ESCALATION` | `MED` | 1 | `sequence_response` | Customer request for human/manager transferred within `2` agent turns |

---

## Core Invariants (`I1`–`I6`)

Verified via Hypothesis property tests and integration checks in [test_invariants.py](tests/test_invariants.py):

| ID | Guarantee | Enforcement Mechanism | Verification |
|---|---|---|---|
| **I1** | Exactly one verdict per `call_id` (no loss/dups, resume-safe) | Input deduplication (`fallback_call_id`), SQLite `PRIMARY KEY` + `INSERT OR IGNORE`, chunked commits | Shuffled/duplicated Hypothesis lists + mid-run kill & resume (`20,000` calls) |
| **I2** | Determinism (`input + seed` -> byte-identical JSON) | Fixed `random_state` / `random.Random(seed)`, sorted sets, wall-clock latency excluded from `Verdict` | Hypothesis property check + SHA-256 comparison across runs |
| **I3** | Zero raw PII stored in DB, logs, or HTML reports | Single shared span detector (`redact.py`), pre-write `has_pii()` assertion in `report.py` | Hypothesis injection of random PAN, Luhn cards, Aadhaar, phones, OTPs |
| **I4** | `CRITICAL` calls never dropped or sampled out | Explicit `severity != "CRITICAL"` guard on `sample_rate` and `judge_sample_rate` | Tested with `sample_rate=0.05` and `judge_sample_rate=0.0` |
| **I5** | Malformed, empty, or 1M-char inputs never crash | `load_raw_call` boundary validation, pre-redaction truncation, worker exception isolation | Hypothesis fuzzing (`text()`, `None`, bad tz, missing speaker) + 1M-char turn |
| **I6** | Multiprocess output == single-process output | Stateless pure workers (`multiprocessing.Pool`), parent sorts by `input_order` | `workers=1` vs `workers=3`/`4` byte-identical SHA-256 verification |

---

## Verified Benchmarks (`python:3.11.9-slim`, `--network none`)

Environment: `Linux 6.18.58.1-microsoft-standard-WSL2` | `Python 3.11.9` | `4` CPUs | Offline container (`--network none`).

| Command | Dataset | Workers | Elapsed | Throughput | Projected / Day | Latency `p50 / p95 / p99` | Result |
|---|---|---:|---:|---:|---:|---|---|
| `make bench` | `100,000` heldout calls | 1 | `231.76s` | `431.47 calls/s` | `37,279,008` (`372.8x`) | `1.384 / 3.462 / 5.418 ms` | `output/bench.json` |
| `make bench` | `100,000` heldout calls | 4 | `175.94s` | `568.37 calls/s` | `49,107,168` (`491.1x`) | `2.675 / 5.218 / 6.169 ms` | `output/bench.json` |
| `make run` | `20,000` heldout calls | 4 | `19.87s` (`28.50s` total demo) | `1,006.55 calls/s` | `86,965,920` (`869.7x`) | `0.391 / 0.580 / 0.848 ms` | `Macro F1 = 1.0000` |
| `make test` | `37` unit/property/gen tests | — | `22.97s` | — | — | — | `37 passed` + `compileall` |

---

## Quickstart & CLI

### Docker + Makefile (Recommended, Offline)

```bash
make run     # Build python:3.11.9-slim image, audit 20k heldout calls (--network none), write output/report.html
make test    # Run python -m compileall + pytest -q inside offline container
make bench   # Benchmark 100k calls (workers=1 and workers=4), write output/bench.json
make clean   # Remove artifacts/, output/, .pytest_cache/, .hypothesis/
```

*(On Windows with MinGW installed, use `mingw32-make run` / `mingw32-make test` / `mingw32-make bench`, or run natively via `make run-local`, `make test-local`, `make bench-local`.)*

### CLI Subcommands (`python -m voiceguard.cli`)

| Command | Purpose | Key Flags |
|---|---|---|
| `demo` | Train/load `output/model.joblib`, audit 20k heldout calls, print metrics, write `output/report.html` | `--n`, `--workers`, `--seed`, `--out-dir` |
| `audit` | Audit an arbitrary JSONL transcript file into SQLite + JSONL + HTML | `--in`, `--db`, `--out`, `--report`, `--metrics`, `--workers` |
| `generate` | Generate deterministic synthetic calls (`train` or `heldout` template pools) | `--n`, `--seed`, `--split`, `--violation-rate`, `--out` |
| `bench` | Run `100,000`-call `workers=1` vs `workers=N` throughput benchmark | `--n`, `--workers`, `--seed`, `--out-dir` |
| `report` | Re-render static self-contained HTML dashboard from existing JSONL + metrics | `--verdicts`, `--metrics`, `--out` |

---

## Repository Layout

```text
.
├── Dockerfile                        # python:3.11.9-slim offline runtime image
├── Makefile                          # build, run, test, bench, lint, clean targets
├── requirements.txt                  # 20 exact == pinned dependencies (0 diff vs pip freeze)
├── pytest.ini                        # pytest marker configuration (slow)
├── policies/policies.yaml            # 8 policies, thresholds, and rule parameters
├── data/sample/sample_calls.jsonl    # 500 seeded heldout calls
├── src/voiceguard/
│   ├── models.py                     # strict Pydantic models + lenient I5 loader
│   ├── redact.py                     # raw, spaced, spoken (EN/Hinglish), Unicode PII + Luhn
│   ├── rules.py                      # Tier 1 YAML-driven rule registry & state machines
│   ├── generator.py                  # disjoint train/heldout synthetic call generator
│   ├── classifier.py                 # Tier 2 TF-IDF + LogisticRegression + Platt calibration
│   ├── judge.py                      # Tier 3 Judge ABC, MockJudge, env-gated LLMJudge
│   ├── router.py                     # confidence routing & batch Tier 2 vectorization
│   ├── pipeline.py                   # multiprocessing.Pool + single-writer SQLite persistence
│   ├── metrics.py                    # P/R/F1/support, p50/p95/p99, ECE, env metadata
│   ├── report.py                     # self-contained static HTML dashboard (inline SVG/JS)
│   └── cli.py                        # generate, audit, demo, bench, report entrypoints
└── tests/
    ├── test_rules.py                 # Tier 1 unit, boundary, and adversarial regex-safety tests
    ├── test_redact.py                # Luhn, spoken/Hinglish, Unicode/homoglyph PII tests
    ├── test_invariants.py            # Hypothesis property tests for I1-I6
    ├── test_edge_cases.py            # tz offsets, barge-in, 0-turn/1M-char, judge failures
    └── test_generalization.py        # train/heldout no-leak + out-of-sample macro-F1 floor
```

---

## Adding a Policy via YAML

Append an entry under `policies:` in [policies.yaml](policies/policies.yaml) using any registered `rule_type` (`opening_window`, `sequence_response`, `calling_hours`, `pii_leak`, `pattern_match`)—zero Python edits needed:

```yaml
  - id: FEE_TRANSPARENCY
    severity: MED
    rule_type: opening_window
    enabled: true
    n_turns: 2
    description: Agent must disclose processing fees within first 2 agent turns.
    patterns:
      - '\bprocessing\s+fee\b'
```

## Configuration Knobs

- **`policies/policies.yaml`**: `thresholds.ml_uncertain_low` (`0.35`), `thresholds.ml_violation_high` (`0.70`), `thresholds.max_turns` (`200`), `thresholds.max_chars` (`50000`), and per-policy turn windows/hours/patterns.
- **Environment variables**: `VOICEGUARD_LLM_KEY` (only when set does `judge.py` instantiate `LLMJudge`; unset defaults to offline `MockJudge`), `VOICEGUARD_LLM_ENDPOINT`, `VOICEGUARD_LLM_MODEL`.

## Limitations & 10x Scale Path

- **Synthetic evaluation data**: `train` and `heldout` pools are strictly disjoint and cover Hinglish, typos, tricky negatives, and obfuscated PII, but live ASR transcripts introduce real-world disfluencies not present in synthetic generators.
- **Regex coverage**: Tier 1 captures structural patterns and explicit phrases; novel slang relies on Tier 2 retraining or Tier 3 LLM arbitration.
- **Single-node SQLite**: WAL (with `DELETE` fallback on bind-mounts) handles 100k+ calls/day on a single host; 10x multi-host scale (>1M calls/day) requires Kafka topic partitioning, sharded Postgres/ClickHouse storage, batched Tier 2 inference, and an async Tier 3 LLM queue.
