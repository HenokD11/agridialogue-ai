"""Approved passages. A document enters only with a recorded licence that allows it."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .safety import has_rate_or_dose, mentions_chemical, fold

ALLOWED_LICENCES = {"CC BY 4.0", "CC BY-SA 4.0", "CC0", "expert-agreed project content", "written permission"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    publisher: str
    year: int
    licence: str
    url: str
    crops: tuple[str, ...]
    agroecology: str | None = None


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    page: int
    document: Document

    def citation(self) -> dict:
        d = self.document
        return {"id": self.id, "title": d.title, "publisher": d.publisher, "year": d.year, "page": self.page,
                "licence": d.licence, "url": d.url, "trust": "licensed_document"}


def split_passages(document: Document, pages: list[str], words: int = 110) -> tuple[list[Passage], dict]:
    """Cut pages into passages and leave out any that hold a fertilizer amount or chemical advice."""
    if document.licence not in ALLOWED_LICENCES:
        raise ValueError(f"licence not approved for the index: {document.licence}")
    kept, dropped = [], {"rate_or_chemical": 0, "not_prose": 0}
    for number, page in enumerate(pages, 1):
        text = re.sub(r"-\s*\n\s*", "", page or "")
        sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z])", " ".join(text.split()))
        chunk: list[str] = []
        for i, sentence in enumerate(sentences):
            chunk.append(sentence)
            if sum(len(s.split()) for s in chunk) >= words or i == len(sentences) - 1:
                body, chunk = " ".join(chunk), []
                letters = sum(c.isalpha() or c.isspace() for c in body) / max(len(body), 1)
                if len(body.split()) < 25 or letters < 0.85:
                    dropped["not_prose"] += 1
                elif has_rate_or_dose(body) or mentions_chemical(fold(body)):
                    dropped["rate_or_chemical"] += 1
                else:
                    kept.append(Passage(f"{document.id}-p{number}-{len(kept)}", body, number, document))
    return kept, dropped
