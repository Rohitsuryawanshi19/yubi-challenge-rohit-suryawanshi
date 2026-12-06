"""Real-time pre-speech guardrail (LiveGuard) and optional stdlib HTTP /check server."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from voiceguard.classifier import SemanticViolationClassifier, get_classifier
from voiceguard.models import Call, Turn, Violation, fallback_call_id
from voiceguard.redact import redact_text
from voiceguard.rules import _RULE_REGISTRY, get_rule_engine, load_policies, resolve_policy_path

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_BLOCKING_POLICIES = frozenset(
    {"PII_LEAK", "THREAT_HARASSMENT", "THIRD_PARTY_DISCLOSURE", "UNAUTHORIZED_PROMISE", "OPT_OUT_RESPECT"}
)


class _FastSingleTextScorer:
    """Zero-overhead exact single-text scorer mirroring CalibratedClassifierCV."""

    def __init__(self, clf: SemanticViolationClassifier) -> None:
        self.models: dict[str, list[tuple[list[float], list[float], float, float, float]]] = {}
        if clf.vectorizer is None or not clf.models:
            self.enabled = False
            return
        w_vec = clf.vectorizer.transformer_list[0][1]
        c_vec = clf.vectorizer.transformer_list[1][1]
        self.w_vocab: dict[str, int] = w_vec.vocabulary_
        self.w_idf = w_vec.idf_
        self.c_vocab: dict[str, int] = c_vec.vocabulary_
        self.c_idf = c_vec.idf_
        self._char_wb_ngrams = c_vec._char_wb_ngrams
        w_dim = len(self.w_vocab)
        for pid, model in clf.models.items():
            folds = []
            for cc in model.calibrated_classifiers_:
                coef = cc.estimator.coef_[0]
                intercept = float(cc.estimator.intercept_[0])
                cal = cc.calibrators[0]
                folds.append(
                    (
                        coef[:w_dim].tolist(),
                        coef[w_dim:].tolist(),
                        intercept,
                        float(cal.a_),
                        float(cal.b_),
                    )
                )
            self.models[pid] = folds
        self.enabled = True

    def _featurize(self, text: str) -> tuple[dict[int, float], dict[int, float]]:
        low = text.lower()
        wtoks = _TOKEN_RE.findall(low)
        w_counts = Counter(wtoks)
        for i in range(len(wtoks) - 1):
            w_counts[f"{wtoks[i]} {wtoks[i + 1]}"] += 1
        wv: dict[int, float] = {}
        wn2 = 0.0
        for term, tf in w_counts.items():
            idx = self.w_vocab.get(term)
            if idx is not None:
                val = (1.0 + math.log(tf)) * float(self.w_idf[idx])
                wv[idx] = val
                wn2 += val * val
        if wn2 > 0.0:
            inv = 1.0 / math.sqrt(wn2)
            for k in wv:
                wv[k] *= inv

        c_counts = Counter(self._char_wb_ngrams(low))
        cv: dict[int, float] = {}
        cn2 = 0.0
        for ng, tf in c_counts.items():
            idx = self.c_vocab.get(ng)
            if idx is not None:
                val = (1.0 + math.log(tf)) * float(self.c_idf[idx])
                cv[idx] = val
                cn2 += val * val
        if cn2 > 0.0:
            inv = 1.0 / math.sqrt(cn2)
            for k in cv:
                cv[k] *= inv
        return wv, cv

    def score_text(self, text: str) -> dict[str, float]:
        if not self.enabled or not text.strip():
            return {pid: 0.0 for pid in self.models}
        wv, cv = self._featurize(text)
        out: dict[str, float] = {}
        for pid, folds in self.models.items():
            psum = 0.0
            for wc, cc_, intercept, a_, b_ in folds:
                z = intercept
                for i, v in wv.items():
                    z += wc[i] * v
                for i, v in cv.items():
                    z += cc_[i] * v
                arg = max(-60.0, min(60.0, a_ * z + b_))
                psum += 1.0 / (1.0 + math.exp(arg))
            out[pid] = round(psum / len(folds), 4)
        return out


def _coerce_turn(item: Any, default_ts: float = 0.0) -> Turn:
    if isinstance(item, Turn):
        return item
    if isinstance(item, dict):
        spk = item.get("speaker", "customer")
        if spk not in ("agent", "customer"):
            spk = "customer"
        txt = str(item.get("text", "") or "")
        ts = float(item.get("start_ts", default_ts) or 0.0)
        return Turn(speaker=spk, text=txt, start_ts=max(0.0, ts))
    return Turn(speaker="customer", text=str(item), start_ts=max(0.0, default_ts))


def _any_compiled(text: str, compiled: list[re.Pattern[str]]) -> bool:
    return any(rx.search(text) for rx in compiled)


class LiveGuard:
    """Stateful real-time guardrail evaluating proposed agent lines before speech output."""

    def __init__(
        self,
        call_meta: dict[str, Any] | Call | None = None,
        profile: str = "default",
        policy_path: str | Path | None = None,
        classifier: SemanticViolationClassifier | None = None,
        seed: int = 42,
    ) -> None:
        self.profile = profile
        self.resolved_policy_path = resolve_policy_path(profile=profile, policy_path=policy_path)
        self.spec = load_policies(self.resolved_policy_path)
        self.engine = get_rule_engine(self.resolved_policy_path)
        thresholds = self.spec["thresholds"]
        self.lo = float(thresholds["ml_uncertain_low"])
        self.hi = float(thresholds["ml_violation_high"])
        self.policy_list = [p for p in self.spec["policy_list"] if p.get("enabled", True)]
        self.policy_map = self.spec["policy_map"]

        if isinstance(call_meta, Call):
            self.call_id = call_meta.call_id
            started_at = call_meta.started_at
            self.language = call_meta.language
        else:
            meta = dict(call_meta or {})
            self.call_id = fallback_call_id(meta) if not meta.get("call_id") else str(meta["call_id"])
            self.language = str(meta.get("language", "en") or "en")
            raw_ts = meta.get("started_at")
            if isinstance(raw_ts, datetime):
                started_at = raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
            elif isinstance(raw_ts, str):
                try:
                    dt = datetime.fromisoformat(raw_ts)
                    started_at = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    started_at = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
            else:
                started_at = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

        self.base_call = Call(
            call_id=self.call_id,
            started_at=started_at,
            language=self.language,
            turns=[],
        )

        # Calling hours depends solely on call_meta.started_at -> evaluate once via registered rule.
        hours_handler = _RULE_REGISTRY.get("calling_hours")
        self._hours_violation: Violation | None = None
        if hours_handler:
            for cfg in self.policy_list:
                if cfg.get("rule_type") == "calling_hours":
                    self._hours_violation = hours_handler(cfg, self.base_call, [(0, Turn(speaker="agent", text=""))])
                    break

        clf = classifier or get_classifier(seed=seed)
        self._scorer = _FastSingleTextScorer(clf)

        # Incremental conversation state for fast turn-by-turn prefix reuse.
        self._prefix_keys: list[tuple[str, str]] = []
        self._agent_turns_seen: int = 0
        self._opening_satisfied: set[str] = set()
        self._seq_trigger_idx: dict[str, int | None] = {}
        self._seq_agent_since: dict[str, int] = {}
        self._seq_acked: dict[str, bool] = {}
        self._seq_tail_turns: dict[str, list[tuple[int, Turn]]] = {}
        self._guard_trigger: dict[str, tuple[int, Turn] | None] = {}
        self._reset_incremental_state()

    def _reset_incremental_state(self) -> None:
        self._prefix_keys = []
        self._agent_turns_seen = 0
        self._opening_satisfied = set()
        self._seq_trigger_idx = {}
        self._seq_agent_since = {}
        self._seq_acked = {}
        self._seq_tail_turns = {}
        self._guard_trigger = {}
        for cfg in self.policy_list:
            rtype = cfg.get("rule_type")
            pid = cfg["id"]
            if rtype == "sequence_response":
                self._seq_trigger_idx[pid] = None
                self._seq_agent_since[pid] = 0
                self._seq_acked[pid] = False
                self._seq_tail_turns[pid] = []
            elif rtype == "sequence_guard":
                self._guard_trigger[pid] = None

    def _advance_turn_state(self, idx: int, turn: Turn) -> None:
        if turn.speaker == "agent":
            self._agent_turns_seen += 1
        for cfg in self.policy_list:
            pid = cfg["id"]
            rtype = cfg.get("rule_type")
            if rtype == "opening_window":
                n_turns = int(cfg.get("n_turns", 2))
                if (
                    turn.speaker == "agent"
                    and pid not in self._opening_satisfied
                    and self._agent_turns_seen <= n_turns
                    and _any_compiled(turn.text, cfg.get("_compiled_patterns", []))
                ):
                    self._opening_satisfied.add(pid)
            elif rtype == "sequence_response":
                trig_idx = self._seq_trigger_idx[pid]
                if trig_idx is None:
                    if turn.speaker == "customer" and _any_compiled(turn.text, cfg.get("_compiled_trigger_patterns", [])):
                        self._seq_trigger_idx[pid] = idx
                        self._seq_tail_turns[pid] = [(idx, turn)]
                elif not self._seq_acked[pid]:
                    self._seq_tail_turns[pid].append((idx, turn))
                    if turn.speaker == "agent":
                        self._seq_agent_since[pid] += 1
                        if _any_compiled(turn.text, cfg.get("_compiled_ack_patterns", [])):
                            self._seq_acked[pid] = True
            elif rtype == "sequence_guard":
                if self._guard_trigger[pid] is None:
                    trig_spk = cfg.get("trigger_speaker", "customer")
                    if turn.speaker == trig_spk and _any_compiled(turn.text, cfg.get("_compiled_trigger_patterns", [])):
                        self._guard_trigger[pid] = (idx, turn)

    def _sync_history(self, history: list[Turn]) -> None:
        keys = [(t.speaker, t.text) for t in history]
        n_prev = len(self._prefix_keys)
        if len(keys) >= n_prev and keys[:n_prev] == self._prefix_keys:
            for idx in range(n_prev, len(history)):
                self._advance_turn_state(idx, history[idx])
                self._prefix_keys.append(keys[idx])
            return
        self._reset_incremental_state()
        for idx, t in enumerate(history):
            self._advance_turn_state(idx, t)
            self._prefix_keys.append(keys[idx])

    def check_next_agent_turn(
        self,
        conversation_so_far: list[Any],
        proposed_text: str,
    ) -> dict[str, Any]:
        """Synchronously inspect a proposed agent line before TTS/playback; never invokes Tier 3."""
        t0 = time.perf_counter()
        history = [_coerce_turn(item, default_ts=i * 2.0) for i, item in enumerate(conversation_so_far)]
        self._sync_history(history)

        proposed_idx = len(history)
        proposed_turn = Turn(speaker="agent", text=str(proposed_text), start_ts=proposed_idx * 2.0)
        by_policy: dict[str, Violation] = {}

        if self._hours_violation is not None:
            v = self._hours_violation
            by_policy[v.policy_id] = v.model_copy(update={"evidence_turns": [proposed_idx]})

        next_agent_num = self._agent_turns_seen + 1
        for cfg in self.policy_list:
            pid = cfg["id"]
            rtype = cfg.get("rule_type")
            handler = _RULE_REGISTRY.get(rtype or "")
            if not handler:
                continue

            if rtype == "calling_hours":
                continue
            elif rtype == "opening_window":
                n_turns = int(cfg.get("n_turns", 2))
                if pid in self._opening_satisfied or next_agent_num < n_turns:
                    continue
                if not _any_compiled(proposed_text, cfg.get("_compiled_patterns", [])):
                    window = [(idx, Turn(speaker="agent", text="")) for idx in range(n_turns - 1)]
                    window.append((proposed_idx, proposed_turn))
                    v = handler(cfg, self.base_call, window)
                    if v is not None:
                        by_policy[pid] = v
            elif rtype == "sequence_response":
                if self._seq_trigger_idx[pid] is None or self._seq_acked[pid]:
                    continue
                grace = int(cfg.get("grace_turns", 2))
                if self._seq_agent_since[pid] + 1 >= grace:
                    v = handler(cfg, self.base_call, [*self._seq_tail_turns[pid], (proposed_idx, proposed_turn)])
                    if v is not None:
                        by_policy[pid] = v
            elif rtype == "sequence_guard":
                trig = self._guard_trigger[pid]
                if trig is not None:
                    v = handler(cfg, self.base_call, [trig, (proposed_idx, proposed_turn)])
                    if v is not None:
                        by_policy[pid] = v
            else:
                # pii_leak & pattern_match evaluated directly on proposed turn.
                v = handler(cfg, self.base_call, [(proposed_idx, proposed_turn)])
                if v is not None:
                    by_policy[pid] = v

        # Tier 2 calibrated scoring on proposed line only; uncertain -> allow + redacted log (no Tier 3).
        t2_scores = self._scorer.score_text(proposed_text)
        for pid, prob in sorted(t2_scores.items()):
            if pid in by_policy:
                continue
            cfg = self.policy_map.get(pid)
            if not cfg or not cfg.get("enabled", True):
                continue
            if prob >= self.hi:
                by_policy[pid] = Violation(
                    policy_id=pid,
                    severity=cfg["severity"],
                    evidence_turns=[proposed_idx],
                    tier=2,
                    confidence=prob,
                    note=f"Tier 2 calibrated ML classifier blocked {pid}.",
                    regulation_ref=redact_text(str(cfg.get("regulation_ref", ""))),
                )
            elif prob > self.lo:
                logger.info(
                    "LiveGuard uncertain (no Tier 3): call_id=%s policy=%s prob=%.4f preview=%s",
                    self.call_id,
                    pid,
                    prob,
                    redact_text(proposed_text)[:120],
                )

        violations = [
            Violation(
                policy_id=v.policy_id,
                severity=v.severity,
                evidence_turns=sorted(set(v.evidence_turns)),
                tier=v.tier,
                confidence=round(float(v.confidence), 4),
                note=redact_text(v.note),
                regulation_ref=redact_text(
                    v.regulation_ref or str(self.policy_map.get(v.policy_id, {}).get("regulation_ref", ""))
                ),
            )
            for v in sorted(by_policy.values(), key=lambda x: x.policy_id)
        ]

        if not violations:
            action = "allow"
        elif any(v.policy_id in _BLOCKING_POLICIES or v.severity == "CRITICAL" for v in violations):
            action = "block"
        else:
            action = "rewrite_suggested"

        if "PII_LEAK" in by_policy:
            logger.warning("LiveGuard blocked PII_LEAK in call_id=%s turn=%d", self.call_id, proposed_idx)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "action": action,
            "violations": [v.model_dump() for v in violations],
            "latency_ms": latency_ms,
        }


def make_guard_handler(default_profile: str = "default", seed: int = 42) -> type[BaseHTTPRequestHandler]:
    """Build stdlib HTTP request handler exposing POST /check backed by LiveGuard."""
    classifiers: dict[int, SemanticViolationClassifier] = {seed: get_classifier(seed=seed)}

    class GuardHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/check":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                guard = LiveGuard(
                    call_meta=data.get("call_meta") or {},
                    profile=str(data.get("profile") or default_profile),
                    classifier=classifiers[seed],
                    seed=seed,
                )
                result = guard.check_next_agent_turn(
                    data.get("conversation_so_far") or [],
                    str(data.get("proposed_text") or ""),
                )
            except Exception as exc:
                self._send_json(400, {"error": type(exc).__name__, "detail": redact_text(str(exc))})
                return
            self._send_json(200, result)

    return GuardHTTPHandler


def serve_guard(
    host: str = "127.0.0.1",
    port: int = 8766,
    profile: str = "default",
    seed: int = 42,
) -> ThreadingHTTPServer:
    """Create and return configured ThreadingHTTPServer for LiveGuard POST /check."""
    return ThreadingHTTPServer((host, port), make_guard_handler(default_profile=profile, seed=seed))
