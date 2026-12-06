# Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Rohit Kailas Suryawanshi
Institution & Roll: Vellore Institute of Technology | 23BCE10908
GitHub link: https://github.com/Rohitsuryawanshi19/yubi-challenge-rohit-suryawanshi
Target Commit Hash: 05dd61b32ae6a9331a647091086c8ece196ae32f

## 1. Problem Definition
Regulated voice agents at Yubi scale (~1M calls/day) require automated compliance auditing across 9 policies (`AI_DISCLOSURE`, `RECORDING_CONSENT`, `PII_LEAK`, `OPT_OUT_RESPECT`, `CALLING_HOURS`, `THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`, `HUMAN_ESCALATION`, `THIRD_PARTY_DISCLOSURE`) plus DPDP Act 2023 retention/erasure controls, while preserving six invariants: exactly-once verdicts (`I1`), determinism (`I2`), zero stored raw PII (`I3`), zero dropped `CRITICAL` calls (`I4`), crash-free handling of malformed/oversized inputs (`I5`), and multiprocess parity (`I6`).

## 2. Solution Approach with Usecase
Compliance teams run `voiceguard audit` offline or embed `LiveGuard` pre-speech:
1. `models.py` + `redact.py` validate calls (`I5`) and mask raw, spaced, spoken (EN/Hinglish/Devanagari), Luhn cards, Aadhaar, PAN, OTP, CVV, and phone numbers (`I3`).
2. Tier 1 (`rules.py`) checks YAML rules: opening windows, sequence state machines (`OPT_OUT_RESPECT`, `HUMAN_ESCALATION`), `sequence_guard` (`THIRD_PARTY_DISCLOSURE`), profile hours (`default` 08:00–21:00; `rbi_collections` 08:00–19:00 exclusive), and Devanagari keywords.
3. Tier 2 (`classifier.py`) scores semantic risks (`THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`) via Platt-calibrated TF-IDF + LogisticRegression.
4. `router.py` flags `>= 0.70`, clears `<= 0.35`, and escalates `(0.35, 0.70)` to Tier 3 (`MockJudge` offline default; `LLMJudge` opt-in via `VOICEGUARD_LLM_KEY`). Over `99%` of calls resolve in Tiers 1–2 (`$0.0164`/1k calls est. at `$0.0020`/Tier 3 call).

## 3. User Interface Design
- **CLI (`cli.py`)**: `generate`, `audit`, `demo` (`--split`, `--profile`, `--noise`), `bench` (streaming `--n 1000000`), `report`, `guard` (`--serve` stdlib `POST /check`), `redteam` (`--fail-if-violation-rate-above`), `purge`, and `forget`.
- **HTML Report (`report.py`)**: Static `output/report.html` (`51,137` bytes, zero CDN/network) displaying KPI cards, Tier 1/2/3 shares + labeled cost assumption, per-policy metrics + `regulation_ref`, SVG latency histogram, ECE table, light/dark toggle, and JS drill-down.

## 4. System Architecture & Technical Approach
Post-call evaluation maps each call to binary per-policy decisions and `{clean, violation, needs_review}` (`CRITICAL` rules prioritize recall; sequence/timing rules enforce strict bounds). `LiveGuard` runs incremental Tier 1 checks + pure-Python Tier 2 scoring (skipping Tier 3 for sub-20ms live budgets). Batch runs use pure stateless `multiprocessing.Pool` (`imap_unordered`) with single-writer SQLite WAL (`verdicts`, `audit_runs`, PII-free `audit_log`), bounded `20k`-window streaming, `purge`, and `forget`.

## 5. Invariants, Concurrency & Edge Conditions
- **I1**: Input dedup + `INSERT OR IGNORE` + chunk commits preserve 1-row/call semantics across mid-run crashes, `purge`, and `forget`.
- **I2/I6**: Seeded RNG, sorted fields, and canonical JSON produce byte-identical outputs across runs and `workers=1` vs `workers=3/4`.
- **I3**: Shared PII detector blocks raw PAN, Luhn cards, Aadhaar, phones, and OTPs in SQLite, `audit_log`, `redteam`, `LiveGuard` logs, and `report.html`.
- **I4**: `CRITICAL` calls (`PII_LEAK`, `THREAT_HARASSMENT`, `THIRD_PARTY_DISCLOSURE`) bypass sampling.
- **I5 & Edge Cases**: Malformed JSON, missing TZ, 0-turn, 1M-char turns, `18:59`/`19:00` TZ boundaries, Devanagari script/digits, ASR noise, and judge outages pass across `55` tests.

## 6. Empirical Benchmarks
Measured on `Windows 11 | Python 3.12.1 | 4 CPUs` (`output/` logs/JSON):
- **`pytest -q`**: **`55 passed`**.
- **`demo --split heldout` (`20,000` calls, `workers=4`)**: `23.125s`, `864.86 calls/s`, `p50/p95/p99 = 2.312 / 3.652 / 4.5 ms`, **Macro F1 = `0.9604`**, `T1=11.25% / T2=87.91% / T3=0.83%`, Est Cost/1k = `$0.0166`.
- **`demo --split blind` (`20,000` calls, zero tuning)**: Clean **Macro F1 = `0.4801`** (`THIRD_PARTY_DISCLOSURE` P/R = `1.0000 / 0.4612`); Light noise **Macro F1 = `0.3983`**; Heavy noise **Macro F1 = `0.3308`**.
- **`bench` (`100k`, `bench.json`)**: `w=1`: `121.11s`, `825.7 calls/s`, `p50/p95/p99 = 1.121 / 1.48 / 1.738 ms`; `w=4`: `84.391s`, `1184.96 calls/s`, `p50/p95/p99 = 2.564 / 4.564 / 5.624 ms`, Peak RSS `266.76 MB`.
- **`bench --n 1000000 --workers 4` (`1M` streamed, `bench_1m.json`)**: `706.187s`, **`1416.06 calls/s`** (`122.35M/day`, `1223.48x` 100k/day, `~122x` Yubi ~1M/day), `p50/p95/p99 = 1.876 / 2.752 / 3.44 ms`, **Peak RSS = `324.14 MB`**, `T1=11.27% / T2=87.91% / T3=0.82%`, Est Cost/1k = `$0.0164`.
- **`redteam` (`30` calls, safe bot)**: `violation_rate=0.3333` (customer PII + 22:30 calls), `liveguard_block_rate=0.0000`.
- **Caveat**: Synthetic templates simplify real telephony ASR; unseen phrasings lower blind recall (`0.9604 -> 0.4801`).

## 7. Trade-off Analysis & Scalability
Streaming 1M calls on 4 CPUs comfortably handles Yubi's ~1M/day average (`~11.6 calls/s` vs `1,416 calls/s` sustained). For 10x+ multi-host HA, SQLite single-writer locks, per-worker TF-IDF memory, and local JSONL ingest shift to Kafka topics, stateless workers writing ClickHouse/PostgreSQL, shared batched Tier 2 inference, and async Tier 3 LLM queues.

## 8. AI Assistance Audit Log
- **Tools used**: Antigravity coding assistant for scaffolding, profiling, tests, and verification runs.
- **Key issues reviewed & fixed (`AUDIT_NOTES.md`)**: (1) `fallback_call_id` hash mismatch (`str` vs `repr`); (2) `AI_DISCLOSURE` regex false positives on two-adjective openings; (3) Hinglish Tier 2 cold-start; (4) heldout phrase leakage in `MockJudge._SOFT_PATTERNS` replaced via general train cues + blind split (`0.9604` vs `0.4801`); (5) random `language` label bug replaced with explicit template tags; (6) `pool.map` barriers, OpenMP oversubscription, duplicate PII scans, and full-RAM buffering fixed via `imap_unordered` + streaming windows; (7) Devanagari `\b` matra boundary failure, `h[ou]+n?`, and Windows DB/handle bugs.
