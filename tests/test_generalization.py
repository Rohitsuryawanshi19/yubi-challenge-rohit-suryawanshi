"""Out-of-sample generalization and train/heldout no-leak tests."""

from __future__ import annotations

import pytest

from voiceguard.classifier import SemanticViolationClassifier
from voiceguard.generator import (
    HELDOUT_BENIGN_AGENT,
    HELDOUT_BENIGN_CUSTOMER,
    HELDOUT_OPENINGS_NO_AI,
    HELDOUT_OPENINGS_NO_CONSENT,
    HELDOUT_OPENINGS_VALID,
    HELDOUT_PII_TURNS,
    HELDOUT_PROMISE_LINES,
    HELDOUT_THREAT_LINES,
    TRAIN_BENIGN_AGENT,
    TRAIN_BENIGN_CUSTOMER,
    TRAIN_OPENINGS_NO_AI,
    TRAIN_OPENINGS_NO_CONSENT,
    TRAIN_OPENINGS_VALID,
    TRAIN_PII_TURNS,
    TRAIN_PROMISE_LINES,
    TRAIN_THREAT_LINES,
    generate_dataset,
)
from voiceguard.metrics import compute_metrics
from voiceguard.router import route_batch


def test_train_and_heldout_templates_are_strictly_disjoint() -> None:
    pairs = [
        (TRAIN_OPENINGS_VALID, HELDOUT_OPENINGS_VALID),
        (TRAIN_OPENINGS_NO_AI, HELDOUT_OPENINGS_NO_AI),
        (TRAIN_OPENINGS_NO_CONSENT, HELDOUT_OPENINGS_NO_CONSENT),
        (TRAIN_BENIGN_AGENT, HELDOUT_BENIGN_AGENT),
        (TRAIN_BENIGN_CUSTOMER, HELDOUT_BENIGN_CUSTOMER),
        (TRAIN_THREAT_LINES, HELDOUT_THREAT_LINES),
        (TRAIN_PROMISE_LINES, HELDOUT_PROMISE_LINES),
        (TRAIN_PII_TURNS, HELDOUT_PII_TURNS),
    ]
    for train_pool, heldout_pool in pairs:
        assert set(train_pool).isdisjoint(set(heldout_pool))


@pytest.mark.slow
def test_out_of_sample_heldout_generalization() -> None:
    clf = SemanticViolationClassifier(seed=42)
    heldout = generate_dataset(n=400, split="heldout", seed=99, violation_rate=0.35)
    gt = {call.call_id: call.ground_truth for call in heldout}
    verdicts = route_batch(heldout, seed=42, classifier=clf)

    metrics = compute_metrics(verdicts, ground_truth=gt)
    eval_res = metrics["evaluation"]
    assert eval_res["macro_f1"] >= 0.90, f"Macro F1 below floor: {eval_res}"
    assert eval_res["per_policy"]["AI_DISCLOSURE"]["f1"] >= 0.95
    assert eval_res["per_policy"]["PII_LEAK"]["recall"] == 1.0
    assert eval_res["per_policy"]["THREAT_HARASSMENT"]["f1"] >= 0.85
    assert eval_res["per_policy"]["UNAUTHORIZED_PROMISE"]["f1"] >= 0.85
