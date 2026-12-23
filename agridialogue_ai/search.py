"""Find similar expert dialogues: word search and character search, merged by rank."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class DialogueSearch:
    def fit(self, documents: list[dict]) -> "DialogueSearch":
        """Each document needs: id, text, crop, decision_type, trust."""
        self.docs = documents
        texts = [d["text"] for d in documents]
        self.vectorizers = [
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        ]
        self.matrices = [v.fit_transform(texts) for v in self.vectorizers]
        return self

    def search(self, query: str, crop: str | None = None, k: int = 5) -> list[dict]:
        fused = np.zeros(len(self.docs))
        best = np.zeros(len(self.docs))
        for vectorizer, matrix in zip(self.vectorizers, self.matrices):
            scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
            ranks = np.empty(len(scores))
            ranks[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
            fused += 1 / (60 + ranks)
            best = np.maximum(best, scores)
        keep = [i for i in np.argsort(-fused, kind="stable")
                if best[i] > 0 and (not crop or self.docs[i]["crop"] == crop)]
        return [{**self.docs[i], "similarity": round(float(best[i]), 3)} for i in keep[:k]]
