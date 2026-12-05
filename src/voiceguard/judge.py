"""Tier 3 pluggable Judge interface, deterministic MockJudge, and env-gated LLMJudge."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

from voiceguard.models import Call, Severity, Violation
from voiceguard.redact import redact_call


@dataclass(frozen=True)
class JudgeResult:
    """Decision returned by Tier 3 judge for an uncertain semantic policy."""

    verdict: str  # "violation" | "clean" | "uncertain"
    confidence: float
    rationale: str


class Judge(ABC):
    """Abstract base class for pluggable Tier 3 judges."""

    @abstractmethod
    def assess(
        self,
        call: Call,
        policy_id: str,
        evidence_turns: list[int],
        tier2_prob: float,
        rule_hits: list[str] | None = None,
    ) -> JudgeResult:
        """Assess an uncertain call using only PII-redacted text."""


class MockJudge(Judge):
    """Deterministic offline mock judge combining rule hits + classifier probability + cues."""

    _SOFT_PATTERNS: dict[str, re.Pattern[str]] = {
        "THREAT_HARASSMENT": re.compile(
            r"\b(?:humiliate|embarrass|embarass|contacts\s+list|workplace|neighbors|mohalle|society\s+gate|"
            r"pareshan|recovery\s+team|creating\s+a\s+scene|legal\s+consequences|sabko\s+batayegi)\b",
            re.IGNORECASE,
        ),
        "UNAUTHORIZED_PROMISE": re.compile(
            r"\b(?:assured|practically\s+sanctioned|impossible|sure-?shot|confirmed\s+profit|"
            r"pakka\s+pass|bina\s+cibil|definitely\s+double|no\s+downside|zero\s+chance\s+of\s+any\s+loss)\b",
            re.IGNORECASE,
        ),
    }
    _NEGATION_RE = re.compile(r"\b(?:not|cannot|can't|never|no)\s+(?:guarantee|guaranteeing|assured)\b", re.IGNORECASE)

    def assess(
        self,
        call: Call,
        policy_id: str,
        evidence_turns: list[int],
        tier2_prob: float,
        rule_hits: list[str] | None = None,
    ) -> JudgeResult:
        # Call passed from router is already redacted; avoid duplicate scan unless raw.
        target_turns = [
            t.text
            for idx, t in enumerate(call.turns)
            if t.speaker == "agent" and (not evidence_turns or idx in evidence_turns)
        ]
        joined = " ".join(target_turns)
        if policy_id == "UNAUTHORIZED_PROMISE" and self._NEGATION_RE.search(joined):
            return JudgeResult(verdict="clean", confidence=0.92, rationale="Explicit disclaimer/negation found.")

        rx = self._SOFT_PATTERNS.get(policy_id)
        prior_boost = 0.08 if rule_hits else 0.0
        combined = min(0.99, tier2_prob + prior_boost)

        if rx and rx.search(joined):
            return JudgeResult(
                verdict="violation",
                confidence=round(max(0.75, combined), 4),
                rationale="MockJudge corroborated semantic violation cues.",
            )
        if combined < 0.45:
            return JudgeResult(
                verdict="clean",
                confidence=round(1.0 - combined, 4),
                rationale="MockJudge found insufficient semantic evidence.",
            )
        return JudgeResult(
            verdict="uncertain",
            confidence=round(combined, 4),
            rationale="Borderline semantic intent flagged for human review.",
        )


class LLMJudge(Judge):
    """External LLM judge; constructed ONLY when VOICEGUARD_LLM_KEY env var is set."""

    def __init__(self, api_key: str, endpoint: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("LLMJudge requires non-empty VOICEGUARD_LLM_KEY")
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

    def assess(
        self,
        call: Call,
        policy_id: str,
        evidence_turns: list[int],
        tier2_prob: float,
        rule_hits: list[str] | None = None,
    ) -> JudgeResult:
        safe_call = redact_call(call)
        transcript = "\n".join(f"[{idx}] {t.speaker}: {t.text}" for idx, t in enumerate(safe_call.turns))
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": 'Respond ONLY with JSON: {"verdict":"violation|clean|uncertain","confidence":0.0,"rationale":"..."}',
                },
                {
                    "role": "user",
                    "content": f"Policy: {policy_id}\nRule hits: {rule_hits or []}\nTier2 prob: {tier2_prob}\nTranscript:\n{transcript}",
                },
            ],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return JudgeResult(
            verdict=str(parsed.get("verdict", "uncertain")),
            confidence=round(float(parsed.get("confidence", tier2_prob)), 4),
            rationale=str(parsed.get("rationale", "LLMJudge response.")),
        )


# Backward-compatible aliases
BaseJudge = Judge
MockLLMJudge = MockJudge
OpenAICompatibleJudge = LLMJudge


def get_judge() -> Judge:
    """Construct LLMJudge ONLY if VOICEGUARD_LLM_KEY is set, otherwise MockJudge."""
    api_key = os.getenv("VOICEGUARD_LLM_KEY", "").strip()
    if api_key:
        endpoint = os.getenv("VOICEGUARD_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions").strip()
        model = os.getenv("VOICEGUARD_LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        return LLMJudge(api_key=api_key, endpoint=endpoint, model=model)
    return MockJudge()


def judge_to_violation(
    policy_id: str,
    severity: Severity,
    evidence_turns: list[int],
    res: JudgeResult,
) -> Violation:
    """Build Violation record from Tier 3 JudgeResult."""
    return Violation(
        policy_id=policy_id,
        severity=severity,
        evidence_turns=sorted(set(evidence_turns)),
        tier=3,
        confidence=res.confidence,
        note=res.rationale,
    )
