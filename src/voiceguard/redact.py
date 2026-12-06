"""PII detection and redaction with Luhn check, spoken English/Hinglish, and Unicode digits."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from voiceguard.models import Call, Turn

WORD_TO_DIGIT: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ek": "1",
    "do": "2",
    "teen": "3",
    "char": "4",
    "paanch": "5",
    "panch": "5",
    "chhe": "6",
    "che": "6",
    "saat": "7",
    "sat": "7",
    "aath": "8",
    "ath": "8",
    "nau": "9",
    "शून्य": "0",
    "जीरो": "0",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पांच": "5",
    "पाँच": "5",
    "छह": "6",
    "छे": "6",
    "सात": "7",
    "आठ": "8",
    "नौ": "9",
}
_HINGLISH_DIGITS = {
    "ek", "do", "teen", "char", "paanch", "panch", "chhe", "che", "saat", "sat", "aath", "ath", "nau",
    "शून्य", "जीरो", "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छे", "सात", "आठ", "नौ",
}

SENSITIVE_PII_KINDS = {"card", "aadhaar", "pan", "otp", "phone", "cvv"}

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F]+")
_PAN_RE = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
# Linear-time non-nested pattern: single separator max between digits.
_DIGIT_SEQ_RE = re.compile(r"(?<!\d)\d(?:[ \t\-]?\d){7,18}(?!\d)")
_OTP_CONTEXT_RE = re.compile(
    r"(?:\b(?:otp|one[\s-]*time[\s-]*(?:password|passcode|pin)|verification\s+code|security\s+code|cvv|pin)\b"
    r"|(?<![\w\u0900-\u097F])(?:ओटीपी|सीवीवी|पिन|वेरिफिकेशन\s+कोड)(?![\w\u0900-\u097F]))",
    re.IGNORECASE,
)
_TOLLFREE_CONTEXT_RE = re.compile(r"\b(?:toll[\s-]*free|helpline|support\s+number|call\s+us)\b", re.IGNORECASE)
_SHORT_NUM_RE = re.compile(r"(?<!\d)\d(?:[ \t\-]?\d){2,5}(?!\d)")
_REDACTED_TAG_RE = re.compile(r"\[(?:CARD|AADHAAR|PAN|OTP|PHONE|CVV|REDACTED_[A-Z]+)\]")


@dataclass(frozen=True)
class PiiMatch:
    """Detected PII span inside text."""

    start: int
    end: int
    kind: str
    replacement: str


def is_luhn_valid(digits: str) -> bool:
    """Return True if a 13-19 digit sequence passes the Luhn check."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = ord(ch) - 48
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _normalize_unicode_digits(text: str) -> str:
    """Map Unicode decimal digits (Devanagari, fullwidth, Arabic-Indic, etc.) 1-to-1 to ASCII."""
    chars: list[str] = []
    for ch in text:
        if "0" <= ch <= "9":
            chars.append(ch)
        else:
            dec = unicodedata.decimal(ch, -1)
            chars.append(str(dec) if dec >= 0 else ch)
    return "".join(chars)


def _classify_digits(digits: str, context_text: str, span_start: int) -> tuple[str, str]:
    """Classify a normalized digit sequence into a PII kind and redaction token."""
    n = len(digits)
    window = context_text[max(0, span_start - 48) : min(len(context_text), span_start + 48)]
    if (digits.startswith("1800") and n in (10, 11)) or _TOLLFREE_CONTEXT_RE.search(window):
        return "helpline", ""
    if 13 <= n <= 19 and is_luhn_valid(digits):
        return "card", "[CARD]"
    if n == 12:
        return "aadhaar", "[AADHAAR]"
    if n == 10 and digits[0] in "6789":
        return "phone", "[PHONE]"
    if 3 <= n <= 6 and _OTP_CONTEXT_RE.search(window):
        w_lower = window.lower()
        kind = "cvv" if ("cvv" in w_lower or "सीवीवी" in w_lower) else "otp"
        return kind, f"[{kind.upper()}]"
    return "digits", ""


def _find_spoken_digit_matches(norm_text: str) -> list[PiiMatch]:
    """Find contiguous runs of >=4 spoken English/Hinglish digit words."""
    tokens = list(_WORD_TOKEN_RE.finditer(norm_text))
    matches: list[PiiMatch] = []
    i = 0
    while i < len(tokens):
        run: list[re.Match[str]] = []
        digits: list[str] = []
        j = i
        while j < len(tokens):
            tok = tokens[j]
            word = tok.group(0).lower()
            if run and len(norm_text[run[-1].end() : tok.start()].strip()) > 2:
                break
            if word in ("do", "दो"):
                # Disambiguate English verb "do" / Hindi "दो" (give) from "two" via neighboring digits.
                prev_hinglish = bool(run and run[-1].group(0).lower() in _HINGLISH_DIGITS)
                next_hinglish = (j + 1 < len(tokens)) and (tokens[j + 1].group(0).lower() in _HINGLISH_DIGITS)
                if not (prev_hinglish or next_hinglish):
                    break
            if word in WORD_TO_DIGIT:
                run.append(tok)
                digits.append(WORD_TO_DIGIT[word])
                j += 1
            elif word.isdigit() and len(word) <= 4:
                run.append(tok)
                digits.append(word)
                j += 1
            else:
                break

        joined = "".join(digits)
        has_word = any(m.group(0).lower() in WORD_TO_DIGIT for m in run)
        if has_word and len(joined) >= 4:
            kind, repl = _classify_digits(joined, norm_text, run[0].start())
            if repl and kind in SENSITIVE_PII_KINDS:
                matches.append(PiiMatch(run[0].start(), run[-1].end(), kind, repl))
        i = j if j > i else i + 1
    return matches


def find_pii_matches(text: str) -> list[PiiMatch]:
    """Return non-overlapping sorted PII matches for raw, spaced, spoken, and Unicode PII."""
    if not text:
        return []
    norm = _normalize_unicode_digits(text)
    candidates: list[PiiMatch] = []

    for m in _PAN_RE.finditer(norm):
        candidates.append(PiiMatch(m.start(), m.end(), "pan", "[PAN]"))

    for m in _DIGIT_SEQ_RE.finditer(norm):
        digits = "".join(ch for ch in m.group(0) if ch.isdigit())
        kind, repl = _classify_digits(digits, norm, m.start())
        if repl:
            candidates.append(PiiMatch(m.start(), m.end(), kind, repl))

    for ctx in _OTP_CONTEXT_RE.finditer(norm):
        w_start = ctx.end()
        w_end = min(len(norm), ctx.end() + 36)
        num = _SHORT_NUM_RE.search(norm[w_start:w_end])
        if num:
            digits = "".join(ch for ch in num.group(0) if ch.isdigit())
            if 3 <= len(digits) <= 6:
                ctx_lower = ctx.group(0).lower()
                kind = "cvv" if ("cvv" in ctx_lower or "सीवीवी" in ctx_lower) else "otp"
                candidates.append(
                    PiiMatch(w_start + num.start(), w_start + num.end(), kind, f"[{kind.upper()}]")
                )

    candidates.extend(_find_spoken_digit_matches(norm))

    candidates.sort(key=lambda c: (c.start, -(c.end - c.start)))
    merged: list[PiiMatch] = []
    for cand in candidates:
        if merged and cand.start < merged[-1].end:
            continue
        merged.append(cand)
    return merged


def redact_text(text: str) -> str:
    """Replace detected raw/obfuscated PII with [CARD], [AADHAAR], [PAN], [OTP], [PHONE], [CVV]."""
    matches = find_pii_matches(text)
    if not matches:
        return text
    out: list[str] = []
    cursor = 0
    for m in matches:
        out.append(text[cursor : m.start])
        out.append(m.replacement)
        cursor = m.end
    out.append(text[cursor:])
    return "".join(out)


def has_pii(text: str) -> bool:
    """Return True if text contains unredacted sensitive PII."""
    cleaned = _REDACTED_TAG_RE.sub("", text)
    return bool(find_pii_matches(cleaned))


def contains_raw_pii(text: str) -> bool:
    """Alias for has_pii used by invariant and report checks."""
    return has_pii(text)


def redact_call_with_pii(call: Call) -> tuple[Call, list[int], list[str]]:
    """Redact all turns once and return (redacted_call, hit_turn_indices, hit_tokens)."""
    red_turns: list[Turn] = []
    hits: list[int] = []
    kinds: list[str] = []
    for idx, t in enumerate(call.turns):
        matches = find_pii_matches(t.text)
        if not matches:
            red_turns.append(t)
            continue
        hits.append(idx)
        out: list[str] = []
        cursor = 0
        for m in matches:
            out.append(t.text[cursor : m.start])
            out.append(m.replacement)
            kinds.append(m.replacement)
            cursor = m.end
        out.append(t.text[cursor:])
        red_turns.append(Turn(speaker=t.speaker, text="".join(out), start_ts=t.start_ts))
    red_call = Call(
        call_id=call.call_id,
        started_at=call.started_at,
        language=call.language,
        turns=red_turns,
        ground_truth=list(call.ground_truth),
    )
    return red_call, hits, kinds


def redact_call(call: Call) -> Call:
    """Return a copy of Call with all turn texts PII-redacted."""
    return redact_call_with_pii(call)[0]
