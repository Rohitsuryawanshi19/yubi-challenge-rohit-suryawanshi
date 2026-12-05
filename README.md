# VoiceGuard

VoiceGuard is an offline, deterministic 3-tier safety and invariant verification framework for auditing AI voice agents at 100,000+ calls/day.
It combines a YAML-driven deterministic rule engine, a Platt-calibrated TF-IDF + LogisticRegression classifier, and a pluggable Tier 3 judge backed by idempotent WAL-mode SQLite persistence.
All raw and obfuscated PII is redacted before storage or HTML reporting, with strict property-tested guarantees across concurrency and malformed inputs.

## Architecture

```text
  JSONL / Call stream (ingest)
             |
             v
  +-----------------------+
  | redact.py (PII guard) |  -> [CARD], [AADHAAR], [PAN], [OTP], [PHONE]
  +-----------------------+
             |
             v
  +-----------------------+     +-----------------------------------+
  | Tier 1: rules.py      | --> | Tier 2: classifier.py             |
  | (YAML regex + FSM)    |     | (TF-IDF word+char + Platt LogReg) |
  +-----------------------+     +-----------------------------------+
                                             |
                                             v
                                +-------------------------+
                                | router.py (lo..hi band) |
                                +-------------------------+
                                   |         |         |
                            <= lo  |   in    |  >= hi  |
                           (clean) | (lo,hi) | (viol.) |
                                   |         v         |
                                   |  +-------------+  |
                                   |  | Tier 3:     |  |
                                   |  | judge.py    |  |
                                   |  | (Mock/LLM)  |  |
                                   |  +-------------+  |
                                   |         |         |
                                   v         v         v
                         +----------------------------------+
                         | pipeline.py (SQLite WAL store)   |
                         +----------------------------------+
                                             |
                                             v
                         +----------------------------------+
                         | metrics.py + report.py (HTML)    |
                         +----------------------------------+
```

## Quickstart

Run end-to-end offline demo (`20,000` heldout calls, writes `output/report.html`):
```bash
make run
```

Run bytecode compile check + full test suite (`--network none`):
```bash
make test
```

Run `100,000`-call throughput & latency benchmark (`workers=1` and `workers=N`, writes `output/bench.json`):
```bash
make bench
```

*(On Windows with MinGW installed, replace `make` with `mingw32-make`, or use `make run-local` / `make test-local` / `make bench-local`.)*

## Repository Layout

```text
.
├── Dockerfile                  # python:3.11.9-slim offline runtime image
├── Makefile                    # build, run, test, bench, lint, clean targets
├── requirements.txt            # exact == pinned dependencies (20 packages)
├── pytest.ini                  # pytest marker configuration
├── policies/policies.yaml      # 8 policies, thresholds, and rule parameters
├── data/sample/sample_calls.jsonl  # 500 seeded heldout calls
├── src/voiceguard/
│   ├── models.py               # strict Pydantic models + lenient I5 loader
│   ├── redact.py               # raw, spaced, spoken (EN/Hinglish), Unicode PII + Luhn
│   ├── rules.py                # Tier 1 YAML-driven rule registry & state machines
│   ├── generator.py            # disjoint train/heldout synthetic call generator
│   ├── classifier.py           # Tier 2 TF-IDF + LogisticRegression + Platt calibration
│   ├── judge.py                # Tier 3 Judge ABC, MockJudge, env-gated LLMJudge
│   ├── router.py               # confidence routing & batch Tier 2 vectorization
│   ├── pipeline.py             # multiprocessing.Pool + SQLite WAL idempotent writer
│   ├── metrics.py              # P/R/F1/support, p50/p95/p99, ECE, env metadata
│   ├── report.py               # self-contained static HTML dashboard (inline SVG/JS)
│   └── cli.py                  # generate, audit, demo, bench, report commands
└── tests/
    ├── test_rules.py
    ├── test_redact.py
    ├── test_invariants.py      # Hypothesis property tests for I1-I6
    ├── test_edge_cases.py
    └── test_generalization.py  # train/heldout no-leak + macro F1 floor
```

## Adding a Policy via YAML

Add an entry under `policies:` in `policies/policies.yaml` using an existing `rule_type` (`opening_window`, `sequence_response`, `calling_hours`, `pii_leak`, `pattern_match`)—no Python code changes required:

```yaml
  - id: FEE_TRANSPARENCY
    severity: MED
    rule_type: opening_window
    enabled: true
    n_turns: 2
    description: Agent must state processing fees within first 2 agent turns.
    patterns:
      - '\bprocessing\s+fee\b'
```

## Configuration Knobs

- **`policies/policies.yaml`**: `thresholds.ml_uncertain_low` (`0.35`), `thresholds.ml_violation_high` (`0.70`), `thresholds.max_turns` (`200`), `thresholds.max_chars` (`50000`), and per-policy windows/hours/patterns.
- **Environment variables**: `VOICEGUARD_LLM_KEY` (only when set does `judge.py` instantiate `LLMJudge`; unset uses offline `MockJudge`), `VOICEGUARD_LLM_ENDPOINT`, `VOICEGUARD_LLM_MODEL`.
- **CLI flags**: `voiceguard generate --n --seed --split --violation-rate --out`; `voiceguard audit --in --db --workers --seed`; `voiceguard demo --n --workers --seed --out-dir`; `voiceguard bench --n --workers --seed --out-dir`.

## Limitations

- **Synthetic benchmark data**: Evaluation relies on seeded synthetic transcripts (`train` and `heldout` template pools are disjoint, but synthetic distributions do not capture every real ASR transcription noise pattern).
- **Regex coverage**: Tier 1 rules target well-defined structural patterns and explicit phrases; subtle slang or novel regional phrasing depends on Tier 2 retraining or Tier 3 LLM judgment.
- **Offline default judge**: `MockJudge` provides deterministic heuristic/probability arbitration when `VOICEGUARD_LLM_KEY` is unset; enabling a live LLM adds network latency and cost.
- **Single-node SQLite**: WAL single-writer persistence scales comfortably past 100k calls/day on one node, but multi-host 10x scale requires sharded storage.
