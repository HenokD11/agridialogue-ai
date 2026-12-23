"""Parts that beat the simple versions on the cross-validation folds. They need local E5 embeddings."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from .safety import HOMOPHONES
from .slots import PATTERNS, find_crops

SLOTS = list(PATTERNS)
# On the folds, answers above this confidence were right 78% of the time and covered 75% of questions.
SURE = 0.5
# Share given to embeddings when joined with word search, chosen on the folds.
WEIGHT = {"en": 0.6, "am": 0.3}


# Details that can matter for each kind of decision. Written from general agronomy; an agronomist should check it.
CHECKLIST = {
    "diagnosis": {"symptom", "crop_stage", "soil", "rainfall", "fertilizer", "management", "variety", "field_history"},
    "input_investment": {"fertilizer", "variety", "soil", "resources", "crop_stage", "field_history", "area", "location", "rainfall"},
    "timing": {"crop_stage", "rainfall", "soil", "variety", "fertilizer", "location", "management"},
    "risk_management": {"rainfall", "crop_stage", "symptom", "variety", "soil", "resources", "management", "location"},
    "market": {"market", "resources"},
    "crop_livestock_tradeoff": {"resources", "management", "area", "market", "rainfall"},
}


def language(text: str) -> str:
    return "am" if len(re.findall(r"[\u1200-\u137f]", text or "")) >= 3 else "en"


class EmbeddingRouter:
    def fit(self, vectors: np.ndarray, labels: list[str]) -> "EmbeddingRouter":
        self.model = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(vectors, labels)
        return self

    def route(self, text: str, vector: np.ndarray) -> dict:
        crops = find_crops(text)
        p = self.model.predict_proba(vector[None])[0]
        best = int(p.argmax())
        # On Amharic text the folds gave 35% against 30% for always guessing the most common type, so it is never "sure".
        sure = bool(p[best] >= SURE) and language(text) == "en"
        return {"crop": crops[0] if len(crops) == 1 else None, "crops_named": crops, "confidence": round(float(p[best]), 3),
                "decision_type": str(self.model.classes_[best]) if sure else None,
                "best_guess": str(self.model.classes_[best]), "unsure": not sure}


class LearnedPlanner:
    """Which detail does an expert ask about first, given the problem, the crop and what the farmer has mentioned?"""

    def _x(self, kinds, crops, mentioned, vectors) -> np.ndarray:
        one = lambda values, names: np.array([[v == n for n in names] for v in values], float)
        return np.hstack([one(kinds, self.kinds), one(crops, self.crops),
                          np.array([[s in k for s in SLOTS] for k in mentioned], float), 3 * np.asarray(vectors)])

    def fit(self, kinds, crops, mentioned, vectors, asked) -> "LearnedPlanner":
        self.kinds, self.crops = sorted(set(kinds)), sorted(set(crops))
        X, self.models = self._x(kinds, crops, mentioned, vectors), {}
        for s in SLOTS:
            y = np.array([s in a for a in asked])
            if y.sum() > 4:
                self.models[s] = LogisticRegression(C=0.3, max_iter=1000).fit(X, y)
        return self

    def rank(self, kind: str | None, crop: str | None, mentioned: set[str], skip: set[str], vector: np.ndarray) -> list[str]:
        """skip: details already answered or asked. A detail that was only mentioned stays in the list: experts often ask more about it."""
        X = self._x([kind], [crop], [mentioned], [vector])
        score = {s: float(self.models[s].predict_proba(X)[0, 1]) if s in self.models else 0.0 for s in SLOTS}
        allowed = CHECKLIST.get(kind, SLOTS)
        return sorted((s for s in SLOTS if s not in skip and s in allowed), key=lambda s: -score[s])


class BM25:
    def __init__(self, texts: list[str], lang: str) -> None:
        kind = {"analyzer": "char_wb", "ngram_range": (3, 4)} if lang == "am" else {"token_pattern": r"(?u)\b\w+\b"}
        self.vec = CountVectorizer(**kind)
        D = self.vec.fit_transform([t.translate(HOMOPHONES) for t in texts]).tocsr().astype(float)
        n, df = np.asarray(D.sum(1)).ravel(), np.asarray((D > 0).sum(0)).ravel()
        idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(D.shape[0]), np.diff(D.indptr))
        D.data = D.data * 2.2 / (D.data + 1.2 * (0.25 + 0.75 * n[rows] / n.mean())) * idf[D.indices]
        self.matrix = D

    def scores(self, query: str) -> np.ndarray:
        q = (self.vec.transform([query.translate(HOMOPHONES)]) > 0).astype(float)
        return (self.matrix @ q.T).toarray().ravel()


class HybridSearch:
    """Word search and embeddings joined, one index per language. Searching across languages is too weak to rely on."""

    def __init__(self, documents: list[dict], vectors: np.ndarray) -> None:
        self.index = {}
        for lang in ("en", "am"):
            pick = [i for i, d in enumerate(documents) if d.get("language", "en") == lang]
            if pick:
                docs = [documents[i] for i in pick]
                self.index[lang] = (docs, vectors[pick], BM25([d["text"] for d in docs], lang))

    def search(self, text: str, vector: np.ndarray, crop: str | None = None, trusted: set[str] | None = None, k: int = 5) -> list[dict]:
        lang = language(text)
        if lang not in self.index:
            return []
        docs, vectors, words = self.index[lang]
        near, lexical = vectors @ vector, words.scores(text)
        z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
        score = WEIGHT[lang] * z(near) + (1 - WEIGHT[lang]) * z(lexical)
        ok = [i for i in np.argsort(-score, kind="stable") if (not trusted or docs[i]["trust"] in trusted)
              and (not crop or not docs[i].get("crops") or crop in docs[i]["crops"])]
        return [{**docs[i], "similarity": round(float(near[i]), 3)} for i in ok[:k]]
