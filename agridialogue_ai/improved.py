"""Parts that beat the simple versions on the cross-validation folds. They need local E5 embeddings."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from .safety import HOMOPHONES
from .slots import PATTERNS, find_crops

SLOTS = list(PATTERNS)
# Above this confidence the type was right for 77% of written questions but only 52% of farmers' own words, so it is a hint for the
# expert and never decides what a farmer is told.
SURE = 0.5
# Share given to embeddings when joined with word search, chosen on the folds.
WEIGHT = {"en": 0.6, "am": 0.3}


# Used only by the earlier LearnedPlanner. Written from general agronomy, not checked by an agronomist.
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
    amharic = None

    def fit(self, vectors: np.ndarray, labels: list[str], amharic: tuple[np.ndarray, list[str]] | None = None) -> "EmbeddingRouter":
        """amharic: vectors and types of Amharic interview texts. They train a second model, used for Amharic messages only:
        on the folds it raised Amharic accuracy, but the same rows did not help English."""
        self.model = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(vectors, labels)
        if amharic:
            self.amharic = LogisticRegression(C=3, class_weight="balanced", max_iter=2000).fit(np.vstack([vectors, amharic[0]]), [*labels, *amharic[1]])
        return self

    def route(self, text: str, vector: np.ndarray) -> dict:
        crops = find_crops(text)
        lang = language(text)
        model = self.amharic if lang == "am" and self.amharic is not None else self.model
        p = model.predict_proba(vector[None])[0]
        best = int(p.argmax())
        # On Amharic text the folds gave 45% against 27% for always guessing the commonest type, and no cut-off made it reliable,
        # so it is never "sure".
        sure = bool(p[best] >= SURE) and lang == "en"
        return {"crop": crops[0] if len(crops) == 1 else None, "crops_named": crops, "confidence": round(float(p[best]), 3),
                "decision_type": str(model.classes_[best]) if sure else None,
                "best_guess": str(model.classes_[best]), "unsure": not sure}


class LearnedPlanner:
    """The earlier planner, kept to compare against: first questions only, with a fixed checklist. See NextDetailPlanner."""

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


class NextDetailPlanner:
    """Which new detail does an expert ask about next, given what the farmer has said and what was asked already?

    One small model per detail, trained on every new detail experts asked about after the farmer had spoken
    (experiments/train_planner_all.py). It has no fixed checklist: on the folds a checklist made it worse.
    """
    C, VECTOR, MENTION = 0.3, 3, 1.0  # chosen on the folds. MENTION favours a detail the farmer named but did not explain

    def _x(self, kinds, crops, mentioned, last, asked, count, vectors) -> np.ndarray:
        one = lambda values, names: np.array([[v == n for n in names] for v in values], float)
        sets = lambda values: np.array([[s in v for s in SLOTS] for v in values], float)
        return np.hstack([one(kinds, self.kinds), one(crops, self.crops), sets(mentioned), sets(last), sets(asked),
                          np.minimum(count, 5)[:, None] / 5, self.VECTOR * np.asarray(vectors)]).astype(np.float32)

    def fit(self, kinds, crops, mentioned, last, asked, count, vectors, target) -> "NextDetailPlanner":
        """One row per question. kinds: the router's guess, made without that row's fold. crops: the one crop the farmer's words name,
        else "". mentioned, last (the farmer's last message) and asked: sets of details. count: new details asked since the farmer
        first spoke. target: the detail asked next."""
        self.kinds, self.crops, self.models = sorted(set(kinds)), sorted({c for c in crops if c}), {}
        X = self._x(kinds, crops, mentioned, last, asked, np.asarray(count), vectors)
        for s in SLOTS:
            y = np.array([t == s for t in target])
            if y.sum() > 4:
                self.models[s] = LogisticRegression(C=self.C, max_iter=1000).fit(X, y)
        return self

    def rank(self, kind: str | None, crop: str | None, mentioned: set[str], last: set[str], asked: set[str], skip: set[str], vector: np.ndarray) -> list[str]:
        """skip: details already answered or asked. A detail that was only mentioned stays in the list, and is favoured."""
        asked = asked & set(SLOTS)
        X = self._x([kind], [crop], [mentioned], [last], [asked], np.array([len(asked)]), [vector])
        chance = {s: float(self.models[s].predict_proba(X)[0, 1]) if s in self.models else 0.0 for s in SLOTS}
        score = {s: np.log(p + 1e-9) + self.MENTION * (s in mentioned) for s, p in chance.items()}
        return sorted((s for s in SLOTS if s not in skip), key=lambda s: -score[s])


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
