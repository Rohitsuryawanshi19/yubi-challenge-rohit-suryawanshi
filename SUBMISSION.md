# VoiceGuard — Submission Summary

## Problem & Approach
VoiceGuard audits autonomous voice agent transcripts against 8 compliance and safety policies while guaranteeing strict operational invariants at 100,000+ calls/day scale. Rather than running an expensive LLM over every transcript, VoiceGuard uses a 3-tier cascade configured via `policies/policies.yaml` and executed offline by default.

- **Tier 1 (`rules.py`, `redact.py`)** handles deterministic checks with zero ML overhead: opening disclosures (`AI_DISCLOSURE`, `RECORDING_CONSENT`), turn-sequence state machines (`OPT_OUT_RESPECT`, `HUMAN_ESCALATION`), local `CALLING_HOURS` (`08:00`–`21:00`), explicit threat/promise regexes, and `PII_LEAK` detection across both raw digits (card, Aadhaar, PAN, OTP, CVV) and spoken/obfuscated sequences (`"four two four two..."`, Hinglish digits).
- **Tier 2 (`classifier.py`)** catches paraphrased, typo-noisy, and Hinglish semantic violations (`THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`) using a scikit-learn `FeatureUnion` (`word` 1-2 grams + `char_wb` 3-5 grams) + balanced `LogisticRegression` trained exclusively on the `train` template split.
- **Tier 3 (`judge.py`)** activates only when Tier 2 scores fall into the uncertain band `[0.35, 0.70)`. By default `MockLLMJudge` resolves calls offline and deterministically; setting `VOICEGUARD_LLM_API_KEY` and `VOICEGUARD_LLM_ENDPOINT` swaps in `OpenAICompatibleJudge`, which receives only PII-redacted transcripts.

## Invariant Enforcement
- **I1 (Exactly-once & Resume-safe):** `AuditPipeline` deduplicates records by `fallback_call_id` and persists canonical verdicts into SQLite with `call_id TEXT PRIMARY KEY` using `INSERT OR IGNORE` transactions. Re-running after interruption skips committed IDs and emits exactly one verdict per `call_id`.
- **I2 (Determinism):** Canonical `Verdict` serialization excludes wall-clock timing (`latency_ms` is recorded separately in SQLite and `metrics.json`), while model training and routing use fixed seeds (`seed=42`). Hypothesis property tests confirm byte-identical JSON across runs.
- **I3 (No Raw PII Stored):** `redact.py` provides a single shared span detector used for both `PII_LEAK` violations and transcript/note redaction. `write_html_report` re-checks `contains_raw_pii` before writing the static HTML dashboard.
- **I4 (CRITICAL Retention):** When `sample_rate < 1.0` is supplied, deterministic hash sampling skips only non-`CRITICAL` verdicts; `CRITICAL` verdicts are always retained.
- **I5 (Crash-free Malformed Input Handling):** `router.py` isolates JSON parsing, schema validation, empty/blank turns, and oversized transcripts (`> 200` turns or `> 50,000` chars), returning `status="needs_review"` without raising.
- **I6 (Multiprocess Parity):** Worker pools sort results by deterministic input order and share the same pre-seeded classifier state, yielding byte-identical verdicts between `workers=1` and `workers=2`.

## Out-of-Sample Evaluation & Measured Results
To prevent overfitting, `generator.py` maintains strictly disjoint `TRAIN_*` and `HELDOUT_*` template pools; `test_generalization.py` asserts template disjointness alongside heldout F1 thresholds. Heldout examples include Hinglish phrasing, spelling typos, unseen paraphrases, and spoken/Hinglish obfuscated PII.

Measured on local Python (`Python 3.12.1`, `workers=2`) over `data/sample/sample_calls.jsonl` (`120` heldout calls + `2` edge cases = `122` total calls):
- **Tests:** `24 passed in 16.88s` (`pytest -v`, including Hypothesis property tests for I2/I3/I5).
- **Status breakdown:** `30` clean, `90` violation, `2` needs_review (`empty_transcript`, `malformed_json`).
- **Tier contribution:** Tier 1 flagged `72` violations, Tier 2 flagged `22`, Tier 3 resolved `14`.
- **Heldout quality:** `macro_f1 = 1.0`, `micro` P/R/F1 = `1.0` (`108` TP, `0` FP, `0` FN across all 8 policies).
- **Throughput & latency:** `21.61 calls/sec` (`5.6457s` wall time including 2-worker spawn; projected `1,867,104 calls/day`), `p50 = 7.754 ms`, `p95 = 16.394 ms`, `p99 = 28.773 ms`.

*(Note: Container execution of `make run` on `python:3.11.9-slim` requires starting Docker Desktop on the host, as the Docker engine pipe was not active during local testing.)*
