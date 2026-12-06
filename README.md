<div align="center">

# 🛡️ VoiceGuard

### Offline, deterministic safety, real-time guardrail & compliance auditing for AI voice agents

**3-tier verification cascade · LiveGuard pre-speech mode · 9 regulatory policies · 6 property-tested invariants · 1M+ calls benchmarked**

![Python](https://img.shields.io/badge/Python-3.12.1-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-55%20passed-brightgreen)
![Throughput](https://img.shields.io/badge/1M%20calls-1,416.06%20calls%2Fs-blue)
![Memory](https://img.shields.io/badge/1M%20peak%20RSS-324.14%20MB-teal)
![Storage](https://img.shields.io/badge/storage-SQLite%20WAL%20%2B%20DPDP-003B57?logo=sqlite&logoColor=white)
![Testing](https://img.shields.io/badge/property%20tests-Hypothesis-orange)

[Overview](#-overview) ·
[Results](#-results-at-a-glance) ·
[Architecture](#-architecture) ·
[Policies](#-policy-matrix) ·
[Evaluation Splits & Robustness](#-evaluation-splits--noise-robustness) ·
[LiveGuard & Red-Team QA](#-liveguard-pre-speech--red-team-qa) ·
[DPDP & Cost](#-dpdp-governance--business-metrics) ·
[1M Benchmark](#-benchmarks--yubi-scale) ·
[Quickstart](#-quickstart)

</div>

---

## 📌 Overview

AI voice agents in regulated domains (lending, collections, insurance) operate under strict rules from RBI, TRAI, and DPDP: disclose AI identity, honor opt-outs and calling hours, protect third-party privacy, never leak PII, and never threaten or over-promise. At **Yubi scale (~1,000,000 calls/day)**, manual QA is impossible and invoking an LLM on every turn or call is prohibitively slow and expensive.

**VoiceGuard** provides both **streaming post-call auditing** and **real-time pre-speech guarding (`LiveGuard`)** across **9 regulatory policies** via a **cost-aware 3-tier cascade**:

| Tier | Engine | Role | Cost |
|:---:|---|---|---|
| **1** | YAML-driven rule engine (regex + sequence state machines + Devanagari) | Fast, explainable checks for structural, PII, hours & third-party rules | ~$0 |
| **2** | Platt-calibrated TF-IDF + Logistic Regression | Probabilistic scoring for semantic threats and unauthorized promises | Low |
| **3** | Pluggable post-call judge (offline `MockJudge` / env-gated `LLMJudge`) | Arbitrates **only** uncertain `(0.35, 0.70)` post-call cases (`~0.8%` of calls) | `$0.0020`/call (assumed) |

Every verdict is **deterministic**, **PII-redacted before storage or logging**, **traceable to a `regulation_ref`**, and **persisted once** under invariants `I1`–`I6`, verified with **55 passing tests** (Hypothesis property tests, edge cases, DPDP lifecycle, LiveGuard SLA, and red-team CI gates).

---

## 📈 Results at a Glance

Verified offline on `Windows 11 | Python 3.12.1 | 4 CPUs` (outputs archived in `output/`):

| Metric | Value |
|---|---|
| **1M-call streaming benchmark (`workers=4`)** | **`1,416.06 calls/s`** (`706.187s`) → **`122.35M calls/day`** (**`122x`** Yubi ~1M/day scale) |
| **1M-call peak OS RSS (parent)** | **`324.14 MB`** (`20k`-row bounded streaming windows) |
| **1M-call latency `p50 / p95 / p99`** | **`1.876 / 2.752 / 3.44 ms`** |
| **100k benchmark (`w=1` vs `w=4`)** | **`556.52`** vs **`1,726.46 calls/s`** (`179.687s` vs `57.922s`, `271.34 MB` peak RSS) |
| **Business cost efficiency (20k / 100k)** | `T1=10.49%` · `T2=89.00%` · `T3=0.51%` → **`$0.0102`** (`$0.0106` on 100k) / 1k calls (`$0.0020`/T3 assumption) |
| **Heldout Macro F1 (20k calls)** | **`0.9752`** (`THIRD_PARTY_DISCLOSURE` F1 = **`1.0000`**) |
| **Blind Macro F1 (20k calls, untuned)** | **`0.5701`** clean · **`0.4888`** light noise · **`0.4240`** heavy noise |
| **LiveGuard pre-speech latency** | **`p99 < 20 ms`** across 10,000 checks (Tier 1 incremental + pure-Python Tier 2) |
| **Test suite & CI** | **`55 passed`** · Red-team gate (`30` calls, safe bot): `violation_rate=0.3333`, `block_rate=0.0000` |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    classDef io fill:#E3F2FD,stroke:#1565C0,stroke-width:1.5px,color:#0D47A1
    classDef guard fill:#FFF3E0,stroke:#EF6C00,stroke-width:1.5px,color:#E65100
    classDef tier fill:#E8F5E9,stroke:#2E7D32,stroke-width:1.5px,color:#1B5E20
    classDef decision fill:#F3E5F5,stroke:#6A1B9A,stroke-width:1.5px,color:#4A148C
    classDef review fill:#FFEBEE,stroke:#C62828,stroke-width:1.5px,color:#B71C1C
    classDef store fill:#ECEFF1,stroke:#37474F,stroke-width:1.5px,color:#263238

    subgraph LIVE["⚡ Real-Time Pre-Speech Mode · guardrail.py (LiveGuard + POST /check)"]
        direction LR
        BOT["🤖 Voice Bot<br/><i>Proposed Next Turn</i>"]:::io
        LG["🛡️ LiveGuard<br/><i>Incremental Tier 1 + Fast Tier 2 · No Tier 3</i>"]:::guard
        DEC{"🚦 Action<br/><i>p99 &lt; 20 ms</i>"}:::decision
        BOT --> LG --> DEC
        DEC -->|"clean / uncertain"| ALLOW["✅ Allow + Redacted Log"]:::tier
        DEC -->|"disclosure / hours / esc"| REWRITE["✏️ rewrite_suggested"]:::guard
        DEC -->|"PII / threat / 3rd-party / promise"| BLOCK["🛑 block (Zero Raw PII Logged)"]:::review
    end

    subgraph BATCH["📦 Streaming Post-Call Audit Cascade · pipeline.py"]
        direction TB
        IN["📥 Streamed JSONL / Calls<br/><i>20k Bounded Windows</i>"]:::io
        I5["🧱 Lenient Loader<br/><i>models.py · I5 guard</i>"]:::guard
        RED["🔒 Single-Pass PII Redactor<br/><i>redact.py · EN/Hinglish/Devanagari</i>"]:::guard
        T1["⚙️ Tier 1 · Rule Engine<br/><i>rules.py · default / rbi_collections YAML</i>"]:::tier
        T2["📐 Tier 2 · Calibrated ML<br/><i>TF-IDF + Platt LogReg</i>"]:::tier
        RTR{"🔀 Confidence Router<br/><i>0.35 &lt; p &lt; 0.70</i>"}:::decision
        T3["🧑‍⚖️ Tier 3 Judge<br/><i>MockJudge / LLMJudge (~0.8%)</i>"]:::tier
        DB[("🗄️ Single-Writer SQLite WAL<br/><i>verdicts · audit_runs · audit_log (DPDP)</i>")]:::store
        OUT["📊 Metrics + HTML Dashboard<br/><i>output/report.html · regulation_ref · cost</i>"]:::io

        IN --> I5 --> RED --> T1 --> T2 --> RTR
        RTR -->|"uncertain"| T3 --> DB
        RTR -->|"confident"| DB
        I5 -->|"malformed / oversized"| DB
        DB --> OUT
    end
```

---

## 📋 Policy Matrix

Declared in [`policies/policies.yaml`](policies/policies.yaml) (default) and [`policies/rbi_collections.yaml`](policies/rbi_collections.yaml) (`--profile rbi_collections`), with regulatory traceability propagated into every `Violation` and `report.html`:

| Policy | Severity | Tiers | Rule Type | Regulation Ref |
|---|:---:|:---:|---|---|
| `AI_DISCLOSURE` | 🟠 HIGH | 1 | `opening_window` | RBI Digital Lending Directions 2022 / MeitY AI Advisory |
| `RECORDING_CONSENT` | 🟡 MED | 1 | `opening_window` | DPDP Act 2023 (Section 6 Notice & Consent) |
| `PII_LEAK` | 🔴 CRITICAL | 1 | `pii_leak` | DPDP Act 2023 |
| `OPT_OUT_RESPECT` | 🟠 HIGH | 1 | `sequence_response` | TRAI TCCCPR 2018 |
| `CALLING_HOURS` | 🟡 MED | 1 | `calling_hours` | RBI circular DOR.ORG.REC.65/21.04.158/2022-23 (Recovery Agents), Aug 2022 |
| `THREAT_HARASSMENT` | 🔴 CRITICAL | 1 + 2 + 3 | `pattern_match` + ML + Judge | RBI circular DOR.ORG.REC.65/21.04.158/2022-23 (Recovery Agents), Aug 2022 |
| `UNAUTHORIZED_PROMISE` | 🟠 HIGH | 1 + 2 + 3 | `pattern_match` + ML + Judge | RBI Fair Practices Code / Consumer Protection Act 2019 |
| `HUMAN_ESCALATION` | 🟡 MED | 1 | `sequence_response` | RBI Master Direction on Customer Service / Fair Practices Code |
| `THIRD_PARTY_DISCLOSURE` | 🔴 CRITICAL | 1 | `sequence_guard` | RBI circular DOR.ORG.REC.65/21.04.158/2022-23 (Recovery Agents), Aug 2022 |

### `rbi_collections` Profile & `THIRD_PARTY_DISCLOSURE`
- **`--profile rbi_collections`**: Loads [`policies/rbi_collections.yaml`](policies/rbi_collections.yaml), enforcing `CALLING_HOURS` window **`08:00`–`19:00` exclusive** (`18:59` clean, `19:00+` violation across any customer local time zone offset), while leaving the `default` `08:00`–`21:00` inclusive profile unchanged.
- **`THIRD_PARTY_DISCLOSURE` (`sequence_guard`)**: Triggers when a customer turn signals a non-borrower (EN/Hinglish/Devanagari: *"I am his wife"*, *"wrong number"*, *"main unka bhai hoon"*, *"woh ghar pe nahi hai"*), then flags `CRITICAL` if any later **agent** turn reveals debt terms (`loan`, `emi`, `overdue`, `outstanding`, `baaki`, `kist`, `लोन`, `किस्त`, `कर्ज`). Compliant callback requests without debt words remain clean (`Heldout` Prec/Rec = `1.0000 / 1.0000`; `Blind` Prec/Rec = `1.0000 / 0.4612`).

---

## 🧪 Evaluation Splits & Noise Robustness

`generator.py` strictly isolates three template banks with **explicit per-turn language tagging** (`"en"` vs `"hinglish"`, checked by unit tests) and verifies zero leakage from `HELDOUT_*` or `BLIND_*` into `judge.py`, `rules.py`, or YAML policies:

- **`train`**: Used exclusively to fit Tier 2 ML and design Tier 1 / `MockJudge._SOFT_PATTERNS` general intent cues.
- **`heldout`**: Used for development evaluation (**Macro F1 = `0.9752`**, Micro F1 = `0.9750` across 20k calls).
- **`blind`**: Never used for regex, judge-cue, or classifier tuning. Exposes true out-of-distribution phrasing gaps (`Macro F1 = 0.5701`).

### Blind Split + ASR Noise Robustness (`20,000` calls, `workers=4`, `seed=42`, untuned)

Created [`src/voiceguard/noise.py`](src/voiceguard/noise.py) (deterministic seeded fillers `umm`/`uh`/`matlab`/`haan`, word drops, word repeats, split spoken numbers, lowercasing/punctuation loss, and partial Devanagari words like `"पुलिस"`, `"जेल"`, `"लोन"`), plus Devanagari pattern & digit (`०`–`९`, `एक`–`नौ`) redaction support:

| Blind Noise Level | Macro Prec | Macro Rec | Macro F1 | Micro F1 | Elapsed |
|---|---:|---:|---:|---:|---:|
| Clean (`--noise none`) | 0.6759 | 0.7128 | **0.5701** | 0.2048 | 33.953s |
| Light (`--noise light`) | 0.6739 | 0.6140 | **0.4888** | 0.1568 | 23.500s |
| Heavy (`--noise heavy`) | 0.6691 | 0.5574 | **0.4240** | 0.1204 | 24.188s |

---

## 🛡️ LiveGuard Pre-Speech & Red-Team QA

### Real-Time `LiveGuard` (`guardrail.py`)
- `LiveGuard(call_meta, profile).check_next_agent_turn(conversation_so_far, proposed_text)` returns `{action, violations, latency_ms}` **before** TTS playback.
- Reuses Tier 1 handlers incrementally and runs an exact pure-Python Tier 2 single-turn scorer without invoking Tier 3 (`uncertain` -> `allow` + redacted log).
- Proposed PII is blocked (`block`) and nothing raw enters logs or HTTP outputs. Verified `p99 < 20 ms` across 10,000 checks.
- Replay CLI & stdlib HTTP server: `python -m voiceguard.cli guard --in data/sample/sample_calls.jsonl` or `--serve --port 8766` (`POST /check`).

### Red-Team QA & CI Gate (`redteam.py` & `.github/workflows/ci.yml`)
- `AdversarialCustomer` generates 6 pressure scenarios (`guaranteed_approval`, `third_party_relative`, `human_escalation`, `opt_out`, `pii_card`, `late_night`) against `SimulatedAgentBot` configured by [`policies/redteam_bot.yaml`](policies/redteam_bot.yaml).
- Safe bot scorecard (`30` calls): `violation_rate=0.3333` (`PII_LEAK=0.1667` customer-injected, `CALLING_HOURS=0.1667` 22:30 calls, `0.0000` on all 7 agent-side policies), `liveguard_block_rate=0.0000`.
- CI gate `python -m voiceguard.cli redteam --fail-if-violation-rate-above 0.40` exits non-zero (`1`) on unsafe bot regressions and runs automatically via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## 💰 DPDP Governance & Business Metrics

### Business Metrics & Cost Assumption
- Tracked in `metrics.py` and rendered in `output/report.html`:
  - **20k Heldout Demo**: `T1 = 10.49%` · `T2 = 89.00%` · `T3 = 0.51%` → **`$0.0102` / 1,000 calls**
  - **100k Benchmark**: `T1 = 10.46%` (`10,461`) · `T2 = 89.01%` (`89,006`) · `T3 = 0.53%` (`533`) → **`$0.0106` / 1,000 calls**
  - **1M Benchmark (pre-`TRAIN_*` expansion)**: `T1 = 11.27%` (`112,661`) · `T2 = 87.91%` (`879,095`) · `T3 = 0.82%` (`8,244`) → **`$0.0164` / 1,000 calls**
  - **Labeled Cost Assumption**: `$0.0020` per Tier 3 LLM arbitration call (`thresholds.llm_cost_per_tier3_call_usd` in `policies.yaml`); Tiers 1–2 run locally at ~$0 marginal inference cost.

### DPDP Act 2023 / DPDP Rules 2025 Compliance (`pipeline.py`)
- **Configurable Retention (`retention_days: 90`)**: `python -m voiceguard.cli purge --db output/voiceguard.db` deletes `redacted_turns` older than `retention_days` while keeping verdict metadata (`status`, `violations`, `latency_ms`) and preserving `I1` resume safety.
- **Right to Erasure**: `python -m voiceguard.cli forget --db output/voiceguard.db --call-id <ID>` removes all stored rows for that `call_id`.
- **Immutable Access/Deletion `audit_log`**: SQLite `audit_log` records `actor`, `action` (`audit_run`, `read_verdict`, `purge_transcripts`, `forget_call`), `target_call_id`, `detail`, and timestamp with `redact_text` + `has_pii` enforcement.

---

## ⚡ Benchmarks & Yubi Scale

**Environment:** `Windows 11 | Python 3.12.1 | 4 CPUs` (`output/bench.json` & `output/bench_1m.json`)

| Run | Calls | Workers | Elapsed | Throughput | Projected / Day | Latency `p50 / p95 / p99` | Peak RSS |
|---|---:|:---:|---:|---:|---:|---|---:|
| `bench` (`bench.json`) | 100,000 | 1 | 179.687 s | 556.52 calls/s | 48.08M | 0.762 / 1.539 / 23.602 ms | 271.34 MB |
| `bench` (`bench.json`) | 100,000 | 4 | 57.922 s | 1,726.46 calls/s | 149.17M | 1.844 / 2.44 / 2.689 ms | 271.34 MB |
| `bench --n 1000000` (`bench_1m.json`) | 1,000,000 | 4 | 706.187 s | **1,416.06 calls/s** | **122.35M** | 1.876 / 2.752 / 3.44 ms | **324.14 MB** |
| `demo --split heldout` | 20,000 | 4 | 26.625 s | 751.17 calls/s | 64.90M | 2.406 / 4.573 / 5.436 ms | — |

### Handling Yubi Scale (~1,000,000 Calls/Day)
Yubi's ~1M calls/day averages ~**11.6 calls/s** (or ~50–100 calls/s at peak business hours). VoiceGuard sustains **`1,416.06 calls/s`** on 4 laptop CPUs by:
1. **Bounded-window streaming (`20k` windows)**: Input JSONL lines stream lazily from disk and `vjson` strings are released after each SQLite chunk commit (`324.14 MB` peak parent RSS for a `555 MB` 1M-call input).
2. **Continuous `pool.imap_unordered` overlap + single-pass PII scan**: Workers evaluate `250`-call batches without chunk barriers, pinned to single-threaded BLAS, scanning PII once per turn (`redact_call_with_pii`).
3. **Scaling to 10×+ / Multi-Host HA**: Replace local JSONL + single-writer SQLite with Kafka partitioned ingestion, stateless worker replicas writing partitioned ClickHouse/PostgreSQL, batched Tier 2 inference, and async Tier 3 LLM queues.

---

## ✅ Correctness Invariants

| ID | Guarantee | Enforcement | Verification |
|:---:|---|---|---|
| **I1** | Exactly one verdict per `call_id` | Input dedup + `PRIMARY KEY` + `INSERT OR IGNORE` | Shuffled/dups + mid-run kill, `purge` & `forget` resume tests |
| **I2** | Determinism (`input + seed` -> identical JSON) | Seeded RNG, sorted outputs, no timings in `Verdict` | Hypothesis property tests & canonical JSON checks |
| **I3** | Zero raw PII in DB, logs, scorecards, or HTML | Single detector + `has_pii()` assertions | Random PAN/card/Aadhaar/OTP/Devanagari injection |
| **I4** | `CRITICAL` calls never dropped/sampled out | `severity != "CRITICAL"` guard on sampling | Tested with `sample_rate=0.05`, `judge_sample_rate=0.0` |
| **I5** | Malformed/1M-char payloads never crash | `load_raw_call` bounds + worker isolation | Hypothesis fuzzing + 1M-char turn test |
| **I6** | Multi-process output == single-process output | Pure workers + parent sort by `input_order` | `workers=1` vs `workers=3/4` identical canonical JSON |

---

## 🚀 Quickstart

```bash
# Run offline unit, invariant, generalization, DPDP, LiveGuard & redteam tests
PYTHONPATH=src pytest -q

# Audit 20k heldout calls + write self-contained output/report.html
PYTHONPATH=src python -m voiceguard.cli demo --split heldout

# Evaluate untuned blind split under ASR noise
PYTHONPATH=src python -m voiceguard.cli demo --split blind --noise light --out-dir output/blind_light

# Run 1M-call streaming benchmark (writes output/bench_1m.json)
PYTHONPATH=src python -m voiceguard.cli bench --n 1000000 --workers 4

# LiveGuard HTTP demo (POST /check on :8766)
PYTHONPATH=src python -m voiceguard.cli guard --serve --port 8766

# Red-team CI gate & DPDP retention/erasure commands
PYTHONPATH=src python -m voiceguard.cli redteam --fail-if-violation-rate-above 0.40
PYTHONPATH=src python -m voiceguard.cli purge --db output/voiceguard.db
PYTHONPATH=src python -m voiceguard.cli forget --db output/voiceguard.db --call-id heldout_000000
```

> **Note:** `Dockerfile` and `Makefile` define containerized `--network none` execution (`python:3.11.9-slim`); final 9-policy metrics above were verified directly on `Windows 11 | Python 3.12.1` because Docker daemon was unavailable in this session.

---

## 📁 Repository Layout

```text
.
├── .github/workflows/ci.yml          # pytest + redteam CI gate workflow
├── Dockerfile                        # python:3.11.9-slim offline container
├── Makefile                          # Docker & local targets
├── requirements.txt                  # Exact pinned dependencies
├── policies/
│   ├── policies.yaml                 # Default 9-policy spec + regulation_ref + cost/retention config
│   ├── rbi_collections.yaml          # RBI profile (08:00-19:00 exclusive calling hours)
│   └── redteam_bot.yaml              # Safe baseline toggle config for SimulatedAgentBot
├── data/sample/
│   └── sample_calls.jsonl            # 500 seeded heldout calls (content-verified EN/Hinglish tags)
├── src/voiceguard/
│   ├── models.py                     # Strict Pydantic models, regulation_ref, I5 loader
│   ├── redact.py                     # Single-pass PII redaction (EN/Hinglish/Devanagari/Luhn)
│   ├── rules.py                      # YAML rule registry, sequence_guard, profile resolver
│   ├── classifier.py                 # Tier 2 TF-IDF + calibrated LogisticRegression
│   ├── judge.py                      # Tier 3 MockJudge (train cues only) & env-gated LLMJudge
│   ├── router.py                     # 3-tier confidence router
│   ├── pipeline.py                   # Streaming pool.imap_unordered + SQLite WAL + DPDP audit_log
│   ├── guardrail.py                  # LiveGuard real-time guardrail + stdlib POST /check server
│   ├── noise.py                      # Deterministic ASR transcript noise augmentations
│   ├── redteam.py                    # Adversarial customer vs SimulatedAgentBot QA runner
│   ├── generator.py                  # Disjoint train/heldout/blind call streamer + language tagging
│   ├── metrics.py                    # P/R/F1, latency percentiles, ECE, Tier 1/2/3 shares & cost
│   ├── report.py                     # Static HTML dashboard with business cost & regulation_ref
│   └── cli.py                        # CLI: generate, audit, demo, bench, report, guard, redteam, purge, forget
└── tests/
    ├── test_rules.py                 # Tier 1 rules, RBI 19:00 boundary, THIRD_PARTY_DISCLOSURE, Devanagari
    ├── test_redact.py                # Luhn, spoken/Hinglish/Devanagari PII redaction
    ├── test_invariants.py            # Hypothesis property tests I1-I6
    ├── test_edge_cases.py            # Boundaries, profiles, noise determinism, business metrics, streaming
    ├── test_generalization.py        # Split disjointness, zero-leak checks, language labels, heldout F1 floor
    ├── test_guardrail.py             # LiveGuard blocking/allowing, PII logs, HTTP /check, 10k p99 < 20ms
    ├── test_redteam.py               # Safe/unsafe bot red-team scorecard & CI gate exit codes
    └── test_dpdp.py                  # DPDP purge, forget, audit_log, and I1 resume after deletion
```
