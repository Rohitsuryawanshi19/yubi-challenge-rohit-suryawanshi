# Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Rohit Kailas Suryawanshi ;
Institution & Roll: Vellore Institute of Technology | 23BCE10908 ;
GitHub link: https://github.com/Rohitsuryawanshi19/yubi-challenge-rohit-suryawanshi ;
Target Commit Hash: 7bdf59a231bf32de59dd4eec0f0d71b702e994b6

## 1. Problem Definition
Regulated voice agents at Yubi scale (~1M calls/day) need automated compliance auditing across 9 policies (`AI_DISCLOSURE`, `RECORDING_CONSENT`, `PII_LEAK`, `OPT_OUT_RESPECT`, `CALLING_HOURS`, `THREAT_HARASSMENT`, `UNAUTHORIZED_PROMISE`, `HUMAN_ESCALATION`, `THIRD_PARTY_DISCLOSURE`) plus DPDP Act retention/erasure controls. Six invariants must hold: exactly-once verdicts (`I1`), determinism (`I2`), zero stored raw PII (`I3`), no dropped `CRITICAL` calls (`I4`), crash-free malformed input (`I5`), multiprocess parity (`I6`).

## 2. Solution Approach with Usecase
A compliance team runs `voiceguard audit` on daily transcripts, or embeds `LiveGuard` to check a line before the bot speaks:
1. Calls are validated (`I5`) and PII is masked (raw, spaced, spoken EN/Hinglish/Devanagari, Luhn cards).
2. Tier 1 YAML rules check opening windows, turn-sequence state machines, calling hours (`default` 08:00-21:00, `rbi_collections` 08:00-19:00) and third-party disclosure.
3. Tier 2 (calibrated TF-IDF + LogisticRegression) scores threats and promises.
4. Probability `>=0.70` flags, `<=0.35` clears, and the band between goes to Tier 3 (offline `MockJudge`; `LLMJudge` only if `VOICEGUARD_LLM_KEY` is set).

**Trade-off:** cheap rules and ML run first so over 99% of calls skip the LLM (`$0.0164`/1k calls at an assumed `$0.002`/Tier 3 call). The cost is weaker recall on unseen phrasing, which Tier 3 only partly recovers.

## 3. User Interface Design
- **CLI:** `generate`, `audit`, `demo` (`--split`, `--profile`, `--noise`), `bench`, `report`, `guard`, `redteam` (CI gate), `purge`, `forget`.
- **HTML report:** one offline file (zero CDN) with KPI cards, tier shares, per-policy P/R/F1 with `regulation_ref`, latency histogram, calibration (ECE) table and a filterable violation drill-down showing redacted evidence only.

## 4. System Architecture & Technical Approach
**Formulation:** each call `c` maps to a binary decision per policy plus a status in `{clean, violation, needs_review}`. Severity sets the error bias: `CRITICAL` policies favour recall (any miss is costly), `MED`/`HIGH` timing and sequence rules favour exact boundaries to limit false positives.

**Choices:** precompiled regex and turn state machines give explainable, near-zero-cost Tier 1 checks. TF-IDF (word 1-2 + char 3-5) with Platt-calibrated LogisticRegression suits short, sparse, code-mixed text, is fast on CPU, and gives probabilities that make the routing thresholds meaningful. Batch runs use a stateless `multiprocessing.Pool` (`imap_unordered`) with one SQLite WAL writer, avoiding write-lock contention.

## 5. Invariants, Concurrency & Edge Conditions
- **I1:** dedup, `INSERT OR IGNORE` and chunked commits keep one row per call across crashes, `purge` and `forget`.
- **I2/I6:** seeded RNG and canonical JSON give byte-identical output across runs and `workers=1` vs `3/4`.
- **I3:** one shared PII detector keeps raw PII out of SQLite, logs, `LiveGuard` and `report.html`.
- **I4:** `CRITICAL` calls bypass sampling.
- **Edge cases (55 tests, Hypothesis fuzzing):** malformed JSON, 0-turn and 1M-char inputs, missing time zone, `18:59`/`19:00` boundaries, Devanagari script, ASR noise, barge-in, judge outages.

## 6. Empirical Benchmarks
**Environment:** Windows 11, Python 3.12.1, 4 CPUs, offline. **Data:** synthetic generator with disjoint `train`/`heldout`/`blind` templates, not real ASR.
- **Tests:** `55 passed`.
- **Heldout (20k, w=4):** Macro F1 `0.9752`, `751.17 calls/s`, p50/p95/p99 `2.406/4.573/5.436 ms`, Est Cost/1k `$0.0102`.
- **Blind (20k, never tuned on):** Macro F1 `0.5701`; light noise `0.4888`; heavy noise `0.4240`.
- **100k:** `w=1` `556.52 calls/s` (`179.687s`); `w=4` `1726.46 calls/s` (`57.922s`, peak RSS `271.34 MB`, tier split `10.46/89.01/0.53%`).
- **1M streamed (w=4):** `1416.06 calls/s` (`706.187s`, ~`122x` Yubi's ~1M/day), p99 `3.44 ms`, peak RSS `324.14 MB`, tier split `11.27/87.91/0.82%`.

The heldout-to-blind gap is the honest generalisation estimate.

## 7. Trade-off Analysis & Scalability
**Trade-offs:** single-writer SQLite trades peak write throughput for simplicity and determinism; regex precision trades against recall on unseen phrasing.

**10x bottlenecks (>10M calls/day):** SQLite single-writer lock, TF-IDF model copied per worker, and local JSONL ingest. Remediation: partitioned Kafka topics, stateless workers writing to ClickHouse/PostgreSQL, a shared batched Tier 2 inference service, and an async rate-limited Tier 3 queue.

## 8. AI Assistance Audit Log
**Tools:** Antigravity coding assistant for scaffolding, profiling, tests and verification runs.

**Flawed AI output found and fixed:**
1. **Test-set leakage.** The AI wrote `MockJudge` cues by copying phrases from heldout templates ("society gate", "sure-shot"), inflating heldout F1 to `1.0`. I spotted the exact strings in both files, rebuilt the cues from train data only, added an untouched `blind` split and a test that fails if heldout strings appear in detector files. Honest scores after expanding train paraphrases: `0.9752` / `0.5701`.
2. **Wrong language labels.** The generator drew `language` randomly (`rng.random() < 0.35`), so Hinglish calls were labelled `en`. I tagged each template and track the turns actually used.
3. **Parallel speedup only `1.3x`.** Profiling showed `pool.map` chunk barriers, BLAS thread oversubscription and duplicate PII scans. Fixed with `imap_unordered`, single-thread workers and one scan per call.
4. **Smaller bugs:** `str` vs `repr` call-ID hash mismatch, `AI_DISCLOSURE` regex false positives, Devanagari `\b` failures on matras.