"""Pydantic data models (strict) and lenient loader path for I5 safety."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Severity = Literal["LOW", "MED", "HIGH", "CRITICAL"]
Status = Literal["clean", "violation", "needs_review"]
Speaker = Literal["agent", "customer"]

SEVERITY_RANK: dict[Severity, int] = {
    "LOW": 1,
    "MED": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class Turn(BaseModel):
    """Strict conversational turn in a voice call transcript."""

    model_config = ConfigDict(extra="forbid", strict=False)

    speaker: Speaker
    text: str
    start_ts: float = Field(default=0.0, ge=0.0)


class Call(BaseModel):
    """Strict voice call record requiring ISO timestamp with timezone offset."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    started_at: datetime
    language: str = Field(default="en", min_length=2)
    turns: list[Turn]
    ground_truth: list[str] = Field(default_factory=list)

    @field_validator("started_at")
    @classmethod
    def _require_tz_offset(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("started_at must include an explicit timezone offset")
        return value


class Violation(BaseModel):
    """Single policy violation detected by Tier 1, 2, or 3."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    severity: Severity
    evidence_turns: list[int] = Field(default_factory=list)
    tier: int
    confidence: float
    note: str = ""
    regulation_ref: str = ""


class Verdict(BaseModel):
    """Deterministic audit verdict for a single call_id (I1-I3 compliant)."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    violations: list[Violation] = Field(default_factory=list)
    status: Status
    tiers_run: list[int] = Field(default_factory=list)
    redacted_turns: list[Turn] = Field(default_factory=list)
    review_reason: str = ""

    def max_severity(self) -> Severity | None:
        """Return highest severity across violations, or None if clean."""
        if not self.violations:
            return None
        return max(self.violations, key=lambda v: SEVERITY_RANK[v.severity]).severity

    def to_canonical_json(self) -> str:
        """Serialize verdict deterministically for byte-identical comparisons (I2)."""
        return self.model_dump_json()


def fallback_call_id(raw: Any) -> str:
    """Compute a deterministic call_id for valid or malformed raw records."""
    if isinstance(raw, Call):
        return raw.call_id
    parsed = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
    if isinstance(parsed, dict) and isinstance(parsed.get("call_id"), str) and parsed["call_id"].strip():
        return parsed["call_id"].strip()
    payload = raw if isinstance(raw, str) else repr(raw)
    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"malformed_{digest}"


def load_raw_call(
    raw: Any,
    max_turns: int = 200,
    max_chars: int = 50000,
) -> tuple[Call | None, str]:
    """Lenient loader wrapping strict Call validation; never raises (I5)."""
    if isinstance(raw, Call):
        call = raw
    else:
        data = raw
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")

        if isinstance(raw, str):
            if len(raw) > max_chars * 2:
                return None, "oversized_raw_payload"
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                return None, "malformed_json"

        if not isinstance(data, dict):
            return None, "non_object_record"

        if not isinstance(data.get("call_id"), str) or not data["call_id"].strip():
            return None, "missing_call_id"

        try:
            call = Call.model_validate(data)
        except ValidationError:
            return None, "schema_validation_error"

    if not call.turns:
        return call, "empty_transcript"
    if len(call.turns) > max_turns:
        return call, "oversized_turn_count"
    if sum(len(t.text) for t in call.turns) > max_chars:
        return call, "oversized_transcript_chars"
    if all(not t.text.strip() for t in call.turns):
        return call, "blank_turns"
    return call, ""
