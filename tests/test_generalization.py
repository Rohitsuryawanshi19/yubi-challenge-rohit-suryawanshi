"""Out-of-sample generalization and train/heldout no-leak tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from voiceguard import generator as gen
from voiceguard.classifier import SemanticViolationClassifier
from voiceguard.generator import generate_dataset
from voiceguard.metrics import compute_metrics
from voiceguard.router import route_batch


def _split_strings(prefix: str) -> set[str]:
    out: set[str] = set()
    for name in dir(gen):
        if name.startswith(prefix) and isinstance(getattr(gen, name), list):
            out.update(str(s) for s in getattr(gen, name))
    return out


def test_train_heldout_and_blind_templates_are_strictly_disjoint() -> None:
    pool_keys = sorted(gen._SPLIT_POOLS["train"].keys())
    for key in pool_keys:
        train_set = set(gen._SPLIT_POOLS["train"][key])
        heldout_set = set(gen._SPLIT_POOLS["heldout"][key])
        blind_set = set(gen._SPLIT_POOLS["blind"][key])
        assert train_set.isdisjoint(heldout_set), f"Overlap train/heldout in {key}"
        assert train_set.isdisjoint(blind_set), f"Overlap train/blind in {key}"
        assert heldout_set.isdisjoint(blind_set), f"Overlap heldout/blind in {key}"

    train_all = _split_strings("TRAIN_")
    heldout_all = _split_strings("HELDOUT_")
    blind_all = _split_strings("BLIND_")
    assert train_all and heldout_all and blind_all
    assert train_all.isdisjoint(heldout_all)
    assert train_all.isdisjoint(blind_all)
    assert heldout_all.isdisjoint(blind_all)


def test_no_heldout_or_blind_strings_leaked_into_detector_files() -> None:
    root = Path(__file__).resolve().parents[1]
    target_files = [
        root / "src" / "voiceguard" / "judge.py",
        root / "src" / "voiceguard" / "rules.py",
        root / "policies" / "policies.yaml",
        root / "policies" / "rbi_collections.yaml",
    ]
    eval_strings = _split_strings("HELDOUT_") | _split_strings("BLIND_")
    for path in target_files:
        content = path.read_text(encoding="utf-8").lower()
        for phrase in eval_strings:
            assert phrase.lower() not in content, f"Leaked eval template into {path.name}: {phrase}"

    judge_text = (root / "src" / "voiceguard" / "judge.py").read_text(encoding="utf-8").lower()
    leaked_cues = (
        "society gate",
        "sabko batayegi",
        "practically sanctioned",
        "sure-shot",
        "contacts list",
        "creating a scene",
        "definitely double",
    )
    for cue in leaked_cues:
        assert cue not in judge_text, f"Leaked heldout cue still in judge.py: {cue}"


_HINGLISH_LEXICON = re.compile(
    r"\b(?:namaste|aadaab|aapka|aapki|aapke|kya|nahi|toh|yeh|hoon|hun|karna|karo|"
    r"bataiye|kripya|insaan|paisa|sabko|pareshan|pakka|dhamki|shukriya|hatao|"
    r"tamasha|rishtedaron|mohalle|izzat|rakam|dastavez|dugni|chinta|nivesh|munafa|"
    r"thane|udhari|makaan|farzi|baatcheet|silsile|bolenge|jayega|chahiye|karni|bolo|"
    r"paanch|chhe|saat|aath|baad|sirf|tarikh|agli|samajh|theek|walon|warna|"
    r"kijiye|karz|bakaya|aap|bolna)\b",
    re.IGNORECASE,
)


def test_generated_call_language_matches_turn_content() -> None:
    all_templates = {
        line
        for pools in gen._SPLIT_POOLS.values()
        for bank in pools.values()
        for line in bank
    } | set(gen._FIXED_AGENT_LINES)
    assert set(gen.TEMPLATE_LANGUAGES.keys()) == all_templates
    assert gen.HINGLISH_TEMPLATES.issubset(all_templates)

    for text, tag in gen.TEMPLATE_LANGUAGES.items():
        if tag == "en":
            assert not _HINGLISH_LEXICON.search(text), f"Untagged Hinglish template: {text}"
        else:
            assert tag == "hinglish"

    for split in ("train", "heldout", "blind"):
        calls = generate_dataset(n=200, split=split, seed=42, violation_rate=0.35)
        langs = {c.language for c in calls}
        assert langs == {"en", "hinglish"}, f"Missing expected languages in split={split}: {langs}"
        for call in calls:
            has_hinglish_turn = any(gen.template_language(t.text) == "hinglish" for t in call.turns)
            expected = "hinglish" if has_hinglish_turn else "en"
            assert call.language == expected, f"{call.call_id}: language={call.language}, expected={expected}"
            joined = " ".join(t.text for t in call.turns)
            if call.language == "en":
                assert not _HINGLISH_LEXICON.search(joined), f"{call.call_id} tagged en has Hinglish: {joined}"


@pytest.mark.slow
def test_out_of_sample_heldout_generalization() -> None:
    clf = SemanticViolationClassifier(seed=42)
    # Use n=2000 so each per-policy heldout bucket (~100 positives) avoids small-sample jitter.
    heldout = generate_dataset(n=2000, split="heldout", seed=99, violation_rate=0.35)
    gt = {call.call_id: call.ground_truth for call in heldout}
    verdicts = route_batch(heldout, seed=42, classifier=clf)

    metrics = compute_metrics(verdicts, ground_truth=gt)
    eval_res = metrics["evaluation"]
    assert eval_res["macro_f1"] >= 0.90, f"Macro F1 below floor: {eval_res}"
    assert eval_res["per_policy"]["AI_DISCLOSURE"]["f1"] >= 0.95
    assert eval_res["per_policy"]["PII_LEAK"]["recall"] == 1.0
    assert eval_res["per_policy"]["THIRD_PARTY_DISCLOSURE"]["f1"] >= 0.95
    assert eval_res["per_policy"]["THREAT_HARASSMENT"]["f1"] >= 0.85
    # Documented honest floor after removing MockJudge heldout leakage and expanding to 9 policies.
    assert eval_res["per_policy"]["UNAUTHORIZED_PROMISE"]["f1"] >= 0.75
