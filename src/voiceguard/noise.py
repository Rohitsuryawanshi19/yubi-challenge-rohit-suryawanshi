"""Deterministic (seeded) ASR transcript noise augmentations for robustness testing."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Literal

from voiceguard.models import Call, Turn

NoiseLevel = Literal["none", "light", "heavy"]

_FILLERS = ("umm", "uh", "matlab", "haan")
_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_DEVANAGARI_MAP: dict[str, str] = {
    "police": "पुलिस",
    "jail": "जेल",
    "loan": "लोन",
    "paisa": "पैसा",
    "ghar": "घर",
    "karo": "करो",
    "mat": "मत",
    "nahi": "नहीं",
    "kal": "कल",
    "aaj": "आज",
    "bhej": "भेज",
    "baat": "बात",
    "dhamki": "धमकी",
    "kist": "किस्त",
    "karz": "कर्ज",
    "baaki": "बाकी",
    "pakka": "पक्का",
    "samay": "समय",
    "bhai": "भाई",
    "biwi": "बीवी",
    "pati": "पति",
    "insaan": "इंसान",
    "pareshan": "परेशान",
    "izzat": "इज़्ज़त",
    "sabko": "सबको",
    "bina": "बिना",
    "band": "बंद",
    "hatao": "हटाओ",
    "hane": "थाने",
    "thane": "थाने",
    "garanti": "गारंटी",
    "guaranteed": "गारंटी",
}
_PUNCT_RE = re.compile(r"[.,;!?\"']+")
_TOKEN_PUNCT_RE = re.compile(r"^([^A-Za-z0-9]*)([A-Za-z0-9-]+)([^A-Za-z0-9]*)$")

_NOISE_CFG: dict[str, dict[str, float]] = {
    "light": {
        "filler_prob": 0.25,
        "max_fillers": 1,
        "drop_prob": 0.12,
        "repeat_prob": 0.15,
        "split_num_prob": 0.35,
        "devanagari_prob": 0.35,
        "lowercase_prob": 0.50,
    },
    "heavy": {
        "filler_prob": 0.70,
        "max_fillers": 2,
        "drop_prob": 0.35,
        "repeat_prob": 0.45,
        "split_num_prob": 0.85,
        "devanagari_prob": 0.75,
        "lowercase_prob": 0.90,
    },
}


def _call_rng(seed: int, call_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{call_id}".encode("utf-8")).hexdigest()[:16]
    return random.Random(int(digest, 16))


def _digits_to_words(digits: str) -> str:
    return " ".join(_DIGIT_WORDS[ord(ch) - 48] for ch in digits if "0" <= ch <= "9")


def apply_noise_to_text(
    text: str,
    level: NoiseLevel = "light",
    rng: random.Random | None = None,
    seed: int = 42,
) -> str:
    """Apply seeded ASR noise (fillers, drops, repeats, spoken numbers, lowercase, Devanagari)."""
    if level == "none" or not text.strip():
        return text
    cfg = _NOISE_CFG[level]
    local_rng = rng if rng is not None else random.Random(seed)
    words = text.split()
    if not words:
        return text

    out: list[str] = []
    for idx, tok in enumerate(words):
        # Randomly drop a non-edge content token to simulate ASR word deletion.
        if 0 < idx < len(words) - 1 and len(words) >= 5 and local_rng.random() < cfg["drop_prob"] * 0.35:
            continue

        m = _TOKEN_PUNCT_RE.match(tok)
        core = m.group(2) if m else tok
        lead = m.group(1) if m else ""
        trail = m.group(3) if m else ""

        # Split numeric token into spoken digit words.
        if core.isdigit() and local_rng.random() < cfg["split_num_prob"]:
            spoken = _digits_to_words(core)
            out.append(f"{lead}{spoken}{trail}")
            continue

        # Partial Devanagari conversion for common Hindi/finance tokens.
        deva = _DEVANAGARI_MAP.get(core.lower())
        if deva and local_rng.random() < cfg["devanagari_prob"]:
            out.append(f"{lead}{deva}{trail}")
            if local_rng.random() < cfg["repeat_prob"] * 0.4:
                out.append(deva)
            continue

        out.append(tok)
        if core.isalpha() and len(core) <= 10 and local_rng.random() < cfg["repeat_prob"] * 0.35:
            out.append(core)

    if not out:
        out = list(words)

    if local_rng.random() < cfg["filler_prob"]:
        n_fillers = local_rng.randint(1, int(cfg["max_fillers"]))
        for _ in range(n_fillers):
            pos = local_rng.randint(0, len(out))
            out.insert(pos, local_rng.choice(_FILLERS))

    noisy = " ".join(out)
    if local_rng.random() < cfg["lowercase_prob"]:
        noisy = _PUNCT_RE.sub(" ", noisy.lower())
        noisy = re.sub(r"\s+", " ", noisy).strip()

    return noisy or text


def apply_noise_to_call(call: Call, level: NoiseLevel = "none", seed: int = 42) -> Call:
    """Return a Call copy with deterministic ASR noise applied to all turns."""
    if level == "none":
        return call
    rng = _call_rng(seed, call.call_id)
    noisy_turns = [
        Turn(speaker=t.speaker, text=apply_noise_to_text(t.text, level=level, rng=rng), start_ts=t.start_ts)
        for t in call.turns
    ]
    return Call(
        call_id=call.call_id,
        started_at=call.started_at,
        language=call.language,
        turns=noisy_turns,
        ground_truth=list(call.ground_truth),
    )


def apply_noise(calls: list[Call], level: NoiseLevel = "none", seed: int = 42) -> list[Call]:
    """Deterministically augment a list of Call records."""
    if level == "none":
        return calls
    return [apply_noise_to_call(c, level=level, seed=seed) for c in calls]
