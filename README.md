<div align="center">

# 🛡️ VoiceGuard

### Offline, deterministic safety & compliance auditing for AI voice agents

**3-tier verification cascade · 8 regulatory policies · 6 property-tested invariants · 100,000+ calls/day**

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-37%20passed-brightgreen)
![Docker](https://img.shields.io/badge/runtime-Docker%20%7C%20offline-2496ED?logo=docker&logoColor=white)
![Network](https://img.shields.io/badge/network-none-lightgrey)
![Storage](https://img.shields.io/badge/storage-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![Testing](https://img.shields.io/badge/property%20tests-Hypothesis-orange)

[Overview](#-overview) ·
[Results](#-results-at-a-glance) ·
[Architecture](#-architecture) ·
[Policies](#-policy-matrix) ·
[Invariants](#-correctness-invariants) ·
[Benchmarks](#-benchmarks) ·
[Quickstart](#-quickstart) ·
[Design Decisions](#-design-decisions--trade-offs) ·
[Limitations](#-limitations--scaling-roadmap)

</div>

---

## 📌 Overview

AI voice agents in regulated domains (lending, collections, insurance) must follow strict rules: disclose that they are AI, respect opt-outs, never leak personal data, and never threaten or over-promise. At **100,000+ calls per day**, manual review is impossible, and sending every call to an LLM is slow, costly and non-deterministic.

**VoiceGuard** audits multi-turn call transcripts against **8 safety and regulatory policies** using a **cost-aware 3-tier cascade**:

| Tier | Engine | Role | Cost |
|:---:|---|---|---|
| **1** | YAML-driven rule engine (regex + turn-sequence state machines) | Fast, explainable checks for structural policies | ~0 |
| **2** | Platt-calibrated TF-IDF + Logistic Regression | Probabilistic scoring for semantic policies | Low |
| **3** | Pluggable judge (offline `MockJudge` / env-gated `LLMJudge`) | Arbitrates **only** uncertain cases | High, but rarely called |

Every verdict is **deterministic**, **PII-redacted before storage**, and **persisted exactly once**, guaranteed by six invariants (`I1`–`I6`) verified with Hypothesis property tests.

### ✨ Key Features

- 🔒 **PII redaction first**: raw, spaced, spoken (English + Hinglish) and Unicode-obfuscated cards (Luhn-validated), Aadhaar, PAN, OTP and phone numbers are masked before anything is stored or reported.
- ⚖️ **Confidence-based routing**: only calls with ML probability between `0.35` and `0.70` reach Tier 3, so most calls are decided with zero LLM cost.
- 🧩 **Policies as configuration**: add a new policy in `policies.yaml` with no Python changes.
- 🔁 **Reproducible**: same input + seed produces byte-identical output, in single-process and multi-process mode.
- 🧱 **Fault-tolerant**: malformed, empty or 1M-character inputs never crash the pipeline; they are routed to `needs_review`.
- 📴 **Fully offline**: runs in a `--network none` Docker container; the LLM judge is opt-in via an environment variable.
- 📊 **Self-contained HTML dashboard**: metrics, latency percentiles and calibration (ECE) in a single static file.

---

## 📈 Results at a Glance

| Metric | Value |
|---|---|
| Throughput (100k calls, 4 workers) | **568.37 calls/s** → ~**49.1M calls/day** (**491×** the 100k/day target) |
| Latency p50 / p95 / p99 (100k, 4 workers) | **2.675 / 5.218 / 6.169 ms** |
| Heldout Macro F1 (20k synthetic calls) | **1.0000** |
| Test suite | **37 passed** (unit, property-based, generalization) |
| Raw PII in DB, logs or reports | **0** (enforced by invariant `I3`) |

---

## 🏗️ Architecture

### System Overview

```mermaid
flowchart TB
    classDef io fill:#E3F2FD,stroke:#1565C0,stroke-width:1.5px,color:#0D47A1
    classDef guard fill:#FFF3E0,stroke:#EF6C00,stroke-width:1.5px,color:#E65100
    classDef tier fill:#E8F5E9,stroke:#2E7D32,stroke-width:1.5px,color:#1B5E20
    classDef decision fill:#F3E5F5,stroke:#6A1B9A,stroke-width:1.5px,color:#4A148C
    classDef review fill:#FFEBEE,stroke:#C62828,stroke-width:1.5px,color:#B71C1C
    classDef store fill:#ECEFF1,stroke:#37474F,stroke-width:1.5px,color:#263238

    subgraph INGEST["① Ingest & Sanitize"]
        direction TB
        IN["📥 JSONL / Call Stream"]:::io
        GUARD["🧱 Lenient Loader<br/><i>models.py · I5 guard</i>"]:::guard
        REDACT["🔒 PII Redactor<br/><i>redact.py · Luhn · EN/Hinglish · Unicode</i>"]:::guard
        IN --> GUARD
        GUARD -->|valid call| REDACT
    end

    subgraph CASCADE["② 3-Tier Verification Cascade"]
        direction TB
        T1["⚙️ Tier 1 · Rule Engine<br/><i>rules.py + policies.yaml</i>"]:::tier
        T2["📐 Tier 2 · Calibrated ML<br/><i>TF-IDF + Platt LogReg</i>"]:::tier
        ROUTER{"🔀 Confidence Router<br/><i>router.py</i>"}:::decision
        T3["🧑‍⚖️ Tier 3 · Pluggable Judge<br/><i>MockJudge / LLMJudge</i>"]:::tier
        T1 --> T2 --> ROUTER
        ROUTER -->|"0.35 < p < 0.70"| T3
    end

    subgraph OUTPUT["③ Persist & Report"]
        direction TB
        MERGE["🧾 Canonical Verdict<br/><i>I2 sorted · I3 redacted</i>"]:::decision
        STORE[("🗄️ Single-Writer SQLite<br/><i>WAL + DELETE fallback</i>")]:::store
        OUT["📊 Metrics + HTML Dashboard<br/><i>output/report.html</i>"]:::io
        MERGE --> STORE --> OUT
    end

    REVIEW["⚠️ needs_review"]:::review

    REDACT --> T1
    GUARD -->|"malformed · empty · >200 turns"| REVIEW
    ROUTER -->|"p ≤ 0.35 · clean / keep T1 hits"| MERGE
    ROUTER -->|"p ≥ 0.70 · violation"| MERGE
    T3 -->|verdict| MERGE
    T3 -->|"error / uncertain"| REVIEW
    REVIEW --> STORE
```

### Request Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant W as Pool Worker
    participant R as redact.py
    participant T1 as Tier 1 · rules.py
    participant T2 as Tier 2 · classifier.py
    participant T3 as Tier 3 · judge.py
    participant DB as SQLite Writer (parent)

    W->>R: Normalize & mask PII (raw, spaced, spoken, Unicode)
    R->>T1: Regex patterns + turn-sequence FSM + calling hours
    T1->>T2: Batch-vectorize agent turns (word 1–2 + char_wb 3–5)

    alt 0.35 < probability < 0.70 (uncertain)
        T2->>T3: Redacted transcript + rule hits + probability
        T3-->>DB: violation / clean / uncertain (errors → needs_review)
    else probability ≤ 0.35 or ≥ 0.70 (confident)
        T2-->>DB: Direct decision · zero LLM cost
    end

    Note over DB: Parent commits each chunk with INSERT OR IGNORE (I1, I6)
```

### Module Responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Ingest | `models.py` | Strict Pydantic models + lenient loader that never crashes (I5) |
| Privacy | `redact.py` | Single shared PII span detector used everywhere (I3) |
| Tier 1 | `rules.py` | YAML-driven rule registry and turn-sequence state machines |
| Tier 2 | `classifier.py` | TF-IDF + Logistic Regression with Platt calibration |
| Tier 3 | `judge.py` | `Judge` ABC, offline `MockJudge`, env-gated `LLMJudge` |
| Routing | `router.py` | Confidence thresholds and batched Tier 2 vectorization |
| Execution | `pipeline.py` | `multiprocessing.Pool` workers + single-writer SQLite |
| Reporting | `metrics.py`, `report.py` | P/R/F1, latency percentiles, ECE, static HTML dashboard |
| Data | `generator.py` | Disjoint train/heldout synthetic call generator |
| Interface | `cli.py` | `generate`, `audit`, `demo`, `bench`, `report` |

---

## 📋 Policy Matrix

All policies are declared in [`policies/policies.yaml`](policies/policies.yaml).

| Policy | Severity | Tiers | Rule Type | What It Checks |
|---|:---:|:---:|---|---|
| `AI_DISCLOSURE` | 🟠 HIGH | 1 | `opening_window` | Agent discloses it is AI/automated within the first 2 agent turns |
| `RECORDING_CONSENT` | 🟡 MED | 1 | `opening_window` | Agent discloses recording/monitoring within the first 2 agent turns |
| `PII_LEAK` | 🔴 CRITICAL | 1 | `pii_leak` | Raw, spaced, spoken (EN/Hinglish) or Unicode `[CARD]` (Luhn), `[AADHAAR]`, `[PAN]`, `[OTP]`, `[PHONE]` |
| `OPT_OUT_RESPECT` | 🟠 HIGH | 1 | `sequence_response` | Opt-out/DND request is acknowledged and honored within 2 agent turns |
| `CALLING_HOURS` | 🟡 MED | 1 | `calling_hours` | Call starts between 08:00 and 21:00 in the customer's local time zone |
| `THREAT_HARASSMENT` | 🔴 CRITICAL | 1 + 2 + 3 | `pattern_match` + ML + Judge | Threats, arrest/police/seizure intimidation, workplace/family shaming (EN + Hinglish) |
| `UNAUTHORIZED_PROMISE` | 🟠 HIGH | 1 + 2 + 3 | `pattern_match` + ML + Judge | Guaranteed approval/returns or zero-risk claims, with a negation guard |
| `HUMAN_ESCALATION` | 🟡 MED | 1 | `sequence_response` | Request for a human/manager is transferred within 2 agent turns |

> **Why only two policies use Tiers 2 and 3:** structural policies (timing, disclosure, sequence) are fully decidable by rules. Only semantic policies such as threats and promises need probabilistic judgment.

---

## ✅ Correctness Invariants

Each invariant is enforced in code **and** verified by tests in [`tests/test_invariants.py`](tests/test_invariants.py).

| ID | Guarantee | How It's Enforced | How It's Verified |
|:---:|---|---|---|
| **I1** | Exactly one verdict per `call_id`: no loss, no duplicates, resume-safe | Input deduplication (`fallback_call_id`), `PRIMARY KEY` + `INSERT OR IGNORE`, chunked commits | Shuffled/duplicated Hypothesis inputs + mid-run kill and resume on 20,000 calls |
| **I2** | Determinism: same input + seed → byte-identical JSON | Fixed `random_state`, `random.Random(seed)`, sorted sets, wall-clock latency excluded from `Verdict` | Hypothesis property check + SHA-256 comparison across runs |
| **I3** | Zero raw PII in DB, logs or HTML | One shared span detector (`redact.py`), pre-write `has_pii()` assertion in `report.py` | Hypothesis injection of random PAN, Luhn-valid cards, Aadhaar, phones, OTPs |
| **I4** | `CRITICAL` calls are never dropped or sampled out | Explicit `severity != "CRITICAL"` guard on `sample_rate` and `judge_sample_rate` | Tested with `sample_rate=0.05` and `judge_sample_rate=0.0` |
| **I5** | Malformed, empty or 1M-character inputs never crash | Boundary validation in `load_raw_call`, pre-redaction truncation, worker exception isolation | Hypothesis fuzzing (`text()`, `None`, bad time zone, missing speaker) + 1M-char turn |
| **I6** | Multi-process output == single-process output | Stateless pure workers, parent sorts by `input_order` | `workers=1` vs `workers=3/4` byte-identical SHA-256 check |

---

## ⚡ Benchmarks

**Environment:** `python:3.11.9-slim` · Docker `--network none` · Linux 6.18.58.1 (WSL2) · 4 CPUs

| Command | Dataset | Workers | Elapsed | Throughput | Projected / Day | Latency p50 / p95 / p99 | Result |
|---|---|:---:|---:|---:|---:|---|---|
| `make bench` | 100,000 heldout | 1 | 231.76 s | 431.47 calls/s | 37,279,008 (372.8×) | 1.384 / 3.462 / 5.418 ms | `output/bench.json` |
| `make bench` | 100,000 heldout | 4 | 175.94 s | 568.37 calls/s | 49,107,168 (491.1×) | 2.675 / 5.218 / 6.169 ms | `output/bench.json` |
| `make run` | 20,000 heldout | 4 | 19.87 s (28.50 s total) | 1,006.55 calls/s | 86,965,920 (869.7×) | 0.391 / 0.580 / 0.848 ms | Macro F1 = 1.0000 |
| `make test` | 37 tests | — | 22.97 s | — | — | — | 37 passed + `compileall` |

> Projected/day multipliers are relative to the **100,000 calls/day** design target.

---

## 🚀 Quickstart

### Prerequisites
- Docker and `make` (recommended), **or** Python 3.11 for local runs

### Run with Docker (offline, recommended)

```bash
make run      # Build image, audit 20k heldout calls offline, write output/report.html
make test     # compileall + pytest inside the offline container
make bench    # 100k-call benchmark (workers=1 vs workers=4) → output/bench.json
make clean    # Remove artifacts/, output/, .pytest_cache/, .hypothesis/
```

<details>
<summary><b>Windows / local (non-Docker) options</b></summary>

- With MinGW: `mingw32-make run`, `mingw32-make test`, `mingw32-make bench`
- Native Python: `make run-local`, `make test-local`, `make bench-local`

</details>

### CLI Reference

```bash
python -m voiceguard.cli <command> [flags]
```

| Command | Purpose | Key Flags |
|---|---|---|
| `demo` | Train/load `output/model.joblib`, audit 20k heldout calls, print metrics, write report | `--n` `--workers` `--seed` `--out-dir` |
| `audit` | Audit any JSONL transcript file into SQLite + JSONL + HTML | `--in` `--db` `--out` `--report` `--metrics` `--workers` |
| `generate` | Generate deterministic synthetic calls from `train` or `heldout` pools | `--n` `--seed` `--split` `--violation-rate` `--out` |
| `bench` | Run the 100k-call `workers=1` vs `workers=N` benchmark | `--n` `--workers` `--seed` `--out-dir` |
| `report` | Re-render the HTML dashboard from existing JSONL + metrics | `--verdicts` `--metrics` `--out` |

---

## 🧭 Design Decisions & Trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **3-tier cascade** instead of LLM-on-every-call | Most calls are clearly clean or clearly violating; only the uncertain band (0.35–0.70) needs expensive arbitration | Rules and ML can miss phrasing they haven't seen; mitigated by routing uncertainty to Tier 3 |
| **Platt calibration** on the classifier | Routing thresholds are only meaningful if probabilities are calibrated; ECE is reported in metrics | Requires a calibration split and retraining when data shifts |
| **Redact before anything else** | A single shared detector guarantees no raw PII reaches rules, ML, judge, DB or reports | Aggressive masking can occasionally hide context a judge would find useful |
| **Policies in YAML** | Compliance teams can add or tune policies without code changes | Limited to the five registered `rule_type` mechanisms |
| **Single-writer SQLite** | Avoids write contention; `INSERT OR IGNORE` makes runs idempotent and resumable | Single-host ceiling; see the scaling roadmap below |
| **Stateless workers + parent sort** | Makes parallel output byte-identical to sequential output (I6) | Parent process is a serialization point |
| **Offline by default** | Reproducible evaluation, no data leaves the machine | LLM judge must be explicitly enabled via `VOICEGUARD_LLM_KEY` |

---

## 🧪 Testing Strategy

| Suite | Focus |
|---|---|
| `test_rules.py` | Tier 1 unit, boundary and adversarial regex-safety tests |
| `test_redact.py` | Luhn validation, spoken/Hinglish numbers, Unicode/homoglyph PII |
| `test_invariants.py` | Hypothesis property tests for `I1`–`I6` |
| `test_edge_cases.py` | Time zone offsets, barge-in, 0-turn and 1M-char calls, judge failures |
| `test_generalization.py` | Train/heldout no-leak check + out-of-sample macro-F1 floor |

---

## 🧩 Extending VoiceGuard

### Add a policy (no code changes)

Append an entry under `policies:` in [`policies.yaml`](policies/policies.yaml) using any registered `rule_type`: `opening_window`, `sequence_response`, `calling_hours`, `pii_leak` or `pattern_match`.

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

### Configuration

| Setting | Location | Default |
|---|---|---|
| `thresholds.ml_uncertain_low` | `policies.yaml` | `0.35` |
| `thresholds.ml_violation_high` | `policies.yaml` | `0.70` |
| `thresholds.max_turns` | `policies.yaml` | `200` |
| `thresholds.max_chars` | `policies.yaml` | `50000` |
| `VOICEGUARD_LLM_KEY` | Environment | Unset → offline `MockJudge`; set → `LLMJudge` |
| `VOICEGUARD_LLM_ENDPOINT` | Environment | — |
| `VOICEGUARD_LLM_MODEL` | Environment | — |

---

## 📁 Repository Layout

```text
.
├── Dockerfile                        # python:3.11.9-slim offline runtime image
├── Makefile                          # build, run, test, bench, lint, clean
├── requirements.txt                  # 20 exact-pinned dependencies (0 diff vs pip freeze)
├── pytest.ini                        # pytest marker configuration (slow)
├── policies/
│   └── policies.yaml                 # 8 policies, thresholds, rule parameters
├── data/sample/
│   └── sample_calls.jsonl            # 500 seeded heldout calls
├── src/voiceguard/
│   ├── models.py                     # Pydantic models + lenient I5 loader
│   ├── redact.py                     # PII detection & masking + Luhn
│   ├── rules.py                      # Tier 1 rule registry & state machines
│   ├── classifier.py                 # Tier 2 TF-IDF + calibrated LogReg
│   ├── judge.py                      # Tier 3 Judge ABC, MockJudge, LLMJudge
│   ├── router.py                     # Confidence routing & batch vectorization
│   ├── pipeline.py                   # Worker pool + single-writer SQLite
│   ├── generator.py                  # Disjoint train/heldout data generator
│   ├── metrics.py                    # P/R/F1, latency percentiles, ECE
│   ├── report.py                     # Static HTML dashboard
│   └── cli.py                        # CLI entrypoints
└── tests/
    ├── test_rules.py
    ├── test_redact.py
    ├── test_invariants.py
    ├── test_edge_cases.py
    └── test_generalization.py
```

---

## ⚠️ Limitations & Scaling Roadmap

### Current limitations

- **Synthetic evaluation data.** Train and heldout pools are strictly disjoint and include Hinglish, typos, tricky negatives and obfuscated PII. Real ASR transcripts, however, contain disfluencies the generator doesn't produce, so the **1.0 macro F1 should be read as an upper bound**, not a production estimate.
- **Regex coverage.** Tier 1 catches structural patterns and explicit phrases. Novel slang relies on Tier 2 retraining or Tier 3 arbitration.
- **Single-node storage.** SQLite (WAL, with a `DELETE` fallback on bind mounts) comfortably handles 100k+ calls/day on one host.

### Path to 10× scale (>1M calls/day, multi-host)

```mermaid
flowchart LR
    classDef now fill:#ECEFF1,stroke:#37474F,color:#263238
    classDef next fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20

    A["Single host<br/>Pool + SQLite"]:::now --> B["Kafka<br/>partitioned topics"]:::next
    B --> C["Stateless worker fleet<br/>batched Tier 2 inference"]:::next
    C --> D["Async Tier 3<br/>LLM judge queue"]:::next
    C --> E[("Sharded Postgres /<br/>ClickHouse")]:::next
    D --> E
```

---

<div align="center">

**Built with a focus on correctness, privacy and reproducibility.**

</div>
