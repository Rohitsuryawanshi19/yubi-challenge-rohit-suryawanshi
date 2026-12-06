"""Tier 2 calibrated ML classifier (shared TF-IDF word+char + Platt-calibrated LogisticRegression)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from scipy import sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from voiceguard.generator import generate_training_texts
from voiceguard.models import Call

SEMANTIC_POLICIES = ("THREAT_HARASSMENT", "UNAUTHORIZED_PROMISE")


def compute_ece(
    probs: list[float],
    labels: list[int],
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability table."""
    if not probs or len(probs) != len(labels):
        return 0.0, []
    total = len(probs)
    ece = 0.0
    table: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not indices:
            continue
        mean_conf = sum(probs[i] for i in indices) / len(indices)
        emp_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(emp_acc - mean_conf)
        table.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": len(indices),
                "mean_prob": round(mean_conf, 4),
                "emp_pos_rate": round(emp_acc, 4),
            }
        )
    return round(ece, 4), table


class SemanticViolationClassifier:
    """Fast deterministic calibrated TF-IDF (word+char) + LogisticRegression classifier."""

    def __init__(self, seed: int = 42, fit_default: bool = True) -> None:
        self.seed = seed
        self.vectorizer: FeatureUnion | None = None
        self.models: dict[str, CalibratedClassifierCV] = {}
        if fit_default:
            self.fit_from_generator(seed=seed)

    def _build_vectorizer(self) -> FeatureUnion:
        return FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)),
            ]
        )

    def fit(self, training_data: dict[str, tuple[list[str], list[int]]]) -> SemanticViolationClassifier:
        """Fit shared TF-IDF vectorizer once and Platt-calibrated LogisticRegression per policy."""
        all_texts: list[str] = []
        for pid in SEMANTIC_POLICIES:
            all_texts.extend(training_data[pid][0])
        self.vectorizer = self._build_vectorizer()
        self.vectorizer.fit(all_texts)

        self.models = {}
        for policy_id in SEMANTIC_POLICIES:
            texts, labels = training_data[policy_id]
            x_mat = self.vectorizer.transform(texts)
            base_lr = LogisticRegression(
                random_state=self.seed,
                max_iter=1000,
                C=1.5,
                class_weight="balanced",
            )
            cal = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=3)
            cal.fit(x_mat, labels)
            self.models[policy_id] = cal
        return self

    def fit_from_generator(self, seed: int | None = None) -> SemanticViolationClassifier:
        """Fit strictly on generator split='train' with fixed seed."""
        use_seed = self.seed if seed is None else seed
        return self.fit(generate_training_texts(seed=use_seed))

    def predict_proba(self, policy_id: str, texts: list[str]) -> list[float]:
        """Return calibrated positive probabilities for a list of turn texts."""
        if not texts or self.vectorizer is None:
            return []
        x_mat = self.vectorizer.transform(texts)
        probs = self.models[policy_id].predict_proba(x_mat)[:, 1]
        return [round(float(p), 4) for p in probs]

    def score_calls_batch(
        self,
        calls: list[Call],
        uncertain_low: float = 0.35,
    ) -> list[dict[str, tuple[float, list[int]]]]:
        """Score a batch of calls in one sparse TF-IDF transform for high throughput."""
        if self.vectorizer is None:
            return [{pid: (0.0, []) for pid in SEMANTIC_POLICIES} for _ in calls]

        flat_texts: list[str] = []
        call_turn_slices: list[tuple[int, int, list[int]]] = []
        for call in calls:
            start = len(flat_texts)
            turn_indices: list[int] = []
            for idx, turn in enumerate(call.turns):
                if turn.speaker == "agent" and turn.text.strip():
                    flat_texts.append(turn.text)
                    turn_indices.append(idx)
            call_turn_slices.append((start, len(flat_texts), turn_indices))

        if not flat_texts:
            return [{pid: (0.0, []) for pid in SEMANTIC_POLICIES} for _ in calls]

        if hasattr(self.vectorizer, "transformer_list"):
            x_all = sp.hstack(
                [vec.transform(flat_texts) for _, vec in self.vectorizer.transformer_list],
                format="csr",
            )
        else:
            x_all = self.vectorizer.transform(flat_texts)
        probs_by_policy = {
            pid: [round(float(p), 4) for p in model.predict_proba(x_all)[:, 1]]
            for pid, model in self.models.items()
        }

        out: list[dict[str, tuple[float, list[int]]]] = []
        for start, end, turn_indices in call_turn_slices:
            if start == end:
                out.append({pid: (0.0, []) for pid in self.models})
                continue
            per_call: dict[str, tuple[float, list[int]]] = {}
            for pid, all_probs in probs_by_policy.items():
                probs = all_probs[start:end]
                max_prob = max(probs)
                evidence = [
                    t_idx for t_idx, p in zip(turn_indices, probs) if p > uncertain_low
                ]
                if not evidence and max_prob > uncertain_low:
                    best_pos = max(range(len(probs)), key=lambda i: probs[i])
                    evidence = [turn_indices[best_pos]]
                per_call[pid] = (max_prob, evidence)
            out.append(per_call)
        return out

    def score_call(self, call: Call, uncertain_low: float = 0.35) -> dict[str, tuple[float, list[int]]]:
        """Score agent turns of a single Call."""
        return self.score_calls_batch([call], uncertain_low=uncertain_low)[0]

    def calibration_report(self, calls: list[Call], n_bins: int = 10) -> dict[str, Any]:
        """Compute per-policy and overall ECE + reliability table on labeled calls."""
        batch_scores = self.score_calls_batch(calls)
        all_probs: list[float] = []
        all_labels: list[int] = []
        per_policy: dict[str, Any] = {}
        for policy_id in self.models:
            probs: list[float] = []
            labels: list[int] = []
            for call, scores in zip(calls, batch_scores):
                p, _ = scores[policy_id]
                y = 1 if policy_id in call.ground_truth else 0
                probs.append(p)
                labels.append(y)
            ece, table = compute_ece(probs, labels, n_bins=n_bins)
            per_policy[policy_id] = {"ece": ece, "reliability": table}
            all_probs.extend(probs)
            all_labels.extend(labels)
        overall_ece, overall_table = compute_ece(all_probs, all_labels, n_bins=n_bins)
        return {"overall_ece": overall_ece, "reliability": overall_table, "per_policy": per_policy}

    def save(self, path: str | Path) -> Path:
        """Persist fitted vectorizer and calibrated models deterministically via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"seed": self.seed, "vectorizer": self.vectorizer, "models": self.models}, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> SemanticViolationClassifier:
        """Load persisted vectorizer and models from disk."""
        payload = joblib.load(Path(path))
        obj = cls(seed=int(payload["seed"]), fit_default=False)
        obj.vectorizer = payload["vectorizer"]
        obj.models = payload["models"]
        return obj


@lru_cache(maxsize=4)
def get_classifier(seed: int = 42) -> SemanticViolationClassifier:
    """Return cached deterministic calibrated Tier 2 classifier."""
    return SemanticViolationClassifier(seed=seed)
