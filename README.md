# VoiceGuard

Offline, deterministic 3-tier safety and invariant verification framework for auditing AI voice agents at 100,000+ calls/day.

## Architecture (3 Tiers)

1. **Tier 1 (`src/voiceguard/rules.py`, `policies/policies.yaml`)** — Deterministic regex + turn-sequence state machines + spoken-digit PII decoder.
2. **Tier 2 (`src/voiceguard/classifier.py`)** — Deterministic scikit-learn `TfidfVectorizer` (`word` 1-2 grams + `char_wb` 3-5 grams) + `LogisticRegression` trained strictly on the `train` split for semantic violations (`THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`).
3. **Tier 3 (`src/voiceguard/judge.py`)** — Pluggable LLM judge routed only on uncertain Tier 2 scores (`[0.35, 0.70)`). Defaults to offline `MockLLMJudge`; activates `OpenAICompatibleJudge` only when `VOICEGUARD_LLM_API_KEY` and `VOICEGUARD_LLM_ENDPOINT` are set, receiving only PII-redacted text.

## Policies Audited

| Policy ID | Severity | Mechanism |
|---|---|---|
| `AI_DISCLOSURE` | `HIGH` | Tier 1: AI identity disclosed within first 2 agent turns |
| `RECORDING_CONSENT` | `MED` | Tier 1: Call recording notice within first 2 agent turns |
| `PII_LEAK` | `CRITICAL` | Tier 1: Raw + spoken/obfuscated card, Aadhaar, PAN, OTP, CVV |
| `OPT_OUT_RESPECT` | `HIGH` | Tier 1 state machine: Customer opt-out acknowledged within 2 agent turns |
| `CALLING_HOURS` | `MED` | Tier 1: Local call timestamp within `08:00`–`21:00` |
| `THREAT_HARASSMENT` | `CRITICAL` | Tier 1 + Tier 2 ML + Tier 3 judge |
| `UNAUTHORIZED_PROMISE` | `HIGH` | Tier 1 + Tier 2 ML + Tier 3 judge |
| `HUMAN_ESCALATION` | `MED` | Tier 1 state machine: Transfer to human within 2 agent turns |

## Invariants Verified (`tests/test_invariants.py`)

- **I1:** Exactly one verdict per `call_id` (input dedup + SQLite `PRIMARY KEY` + resume-safe).
- **I2:** Determinism (`same input + seed` yields byte-identical canonical JSON).
- **I3:** Zero raw PII stored in verdicts, SQLite rows, or HTML reports.
- **I4:** `CRITICAL` calls are never dropped or sampled out when `sample_rate < 1.0`.
- **I5:** Malformed JSON, empty, blank, or oversized inputs never crash and route to `needs_review`.
- **I6:** Multiprocess output equals single-process output byte-for-byte.

## Usage

### Docker + Makefile (Offline)
```bash
make run    # Builds python:3.11.9-slim image, runs offline demo (--network none), runs pytest
make test   # Runs pytest inside offline container
```

### Local Python
```powershell
$env:PYTHONPATH = "src"
python -m pytest -v
python -m voiceguard.cli demo --sample data/sample/sample_calls.jsonl --out-dir artifacts --workers 2
```
