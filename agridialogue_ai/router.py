"""Detect the crop and the type of farm decision behind a question."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .slots import find_crops


class Router:
    def __init__(self) -> None:
        self.model = make_pipeline(
            make_union(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            ),
            LogisticRegression(C=10, class_weight="balanced", max_iter=3000),
        )

    def fit(self, texts: list[str], decision_types: list[str]) -> "Router":
        self.model.fit(texts, decision_types)
        return self

    def route(self, text: str) -> dict:
        crops = find_crops(text)
        scores = self.model.predict_proba([text])[0]
        best = scores.argmax()
        # The decision-type model is trained on English only.
        english = sum(c.isascii() for c in text) >= 0.8 * max(len(text), 1)
        return {
            "crop": crops[0] if len(crops) == 1 else None,
            "crops_named": crops,
            "decision_type": str(self.model.classes_[best]) if english else None,
            "confidence": round(float(scores[best]), 3) if english else None,
        }
