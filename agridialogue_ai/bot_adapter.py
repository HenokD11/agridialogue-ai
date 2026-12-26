"""One function for the Telegram bot: message, user and history in; action, text, sources and reason out."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import safety
from .drafting import draft
from .hafas import CROPS, HafasClient, get_rate
from .improved import EmbeddingRouter, HybridSearch, NextDetailPlanner, language
from .roles import PERMISSIONS, User, require
from .screen import screen_message
from .slots import FOLLOW_UPS, QUESTIONS, answered_slots, find_slots

MAX_QUESTIONS = 3
PLANNER_CHARS = 2000  # the planner learned from the latest part of long conversations
TRUSTED = {"expert_agreed", "field_approved", "licensed_document"}
URGENT = {"urgent_poisoning", "urgent_self_harm"}
FIXED = URGENT | {"not_allowed", "empty", "too_long"}
QUESTIONS_AM = {
    "crop": "ስለ የትኛው ሰብል ነው?",
    "crop_stage": "መቼ ዘሩ? ሰብሉስ አሁን በምን ደረጃ ላይ ነው?",
    "variety": "የትኛውን ዝርያ ዘሩ? ዘሩን ከየት አገኙት?",
    "fertilizer": "በዚህ ማሳ ላይ ምን ዓይነት ማዳበሪያ ተጠቀሙ? መቼ?",
    "soil": "የማሳው አፈር ምን ዓይነት ነው? ውሃ ይተኛበታል?",
    "rainfall": "በዚህ ወቅት ዝናቡ እንዴት ነበር?",
    "field_history": "ባለፈው ወቅት በዚህ ማሳ ላይ ምን ዘርተው ነበር? ምርቱስ እንዴት ነበር?",
    "symptom": "በተክሎቹ ላይ ምን ይታያል? በተወሰነ ቦታ ነው ወይስ በሙሉ ማሳው ላይ?",
    "management": "ማሳውን እንዴት አዘጋጁ፣ ዘሩ እና አረሙ?",
    "resources": "ለዚህ ሥራ ምን ያህል ገንዘብ እና የሰው ጉልበት አለዎት?",
    "market": "አሁን ምን ዋጋ ቀረበልዎ? ምርቱን በደህና ማከማቸት ይችላሉ?",
    "location": "ማሳው የት ነው?",
    "area": "የማሳው ስፋት ምን ያህል ነው?",
}


@dataclass(frozen=True)
class Turn:
    role: str  # "farmer" or "bot"
    text: str


@dataclass
class BotReply:
    action: str  # ask | answer_draft | call_hafas | escalate | fixed_message
    text: str  # safe to show to this user
    reason: str
    sources: list[dict] = field(default_factory=list)
    for_expert: dict | None = None  # goes to the expert queue only, never to the farmer


@dataclass(frozen=True)
class ApprovedAnswer:
    id: str
    question: str
    answer: str
    crop: str
    trust: str = "expert_agreed"


class AdvisoryModule:
    def __init__(self, embed: Callable, router: EmbeddingRouter, planner: NextDetailPlanner, search: HybridSearch | None = None,
                 approved: list[ApprovedAnswer] = (), match_floor: float = 0.96, passage_floor: float = 0.85,
                 hafas: HafasClient | None = None, model: Callable | None = None, supports: Callable | None = None,
                 screen: Callable | None = None, details: Callable | None = None) -> None:
        self.embed, self.router, self.planner, self.search = embed, router, planner, search
        self.approved = [a for a in approved if a.trust in TRUSTED]
        self.approved_vectors = embed([a.question for a in self.approved], query=True) if self.approved else None
        self.match_floor, self.passage_floor = match_floor, passage_floor
        self.hafas, self.model, self.supports, self.screen, self.details = hafas, model, supports, screen, details

    def answered(self, text: str) -> set[str]:
        """Details the farmer has already given. The local model reads English text; plain facts are always recognised."""
        facts = answered_slots(text)
        if self.details is None or language(text) != "en":
            return facts
        try:
            return facts | set(self.details(text))
        except Exception:  # asking about something already said is a small harm; failing to reply is a larger one
            return facts

    def handle(self, message: str, user: User, history: list[Turn] = (), place: tuple[float, float] | None = None,
               on_behalf: bool = False) -> BotReply:
        require(user, "ask_for_farmer" if on_behalf else "ask")
        said = [t.text for t in history if t.role == "farmer"] + [message or ""]
        text = "\n".join(s for s in said if s.strip())
        lang = language(text)
        fixed = lambda key: safety.MESSAGES[key][lang == "am"]

        now, screened = screen_message(message, self.screen)
        if now in FIXED:
            return BotReply("fixed_message", fixed(now), now, for_expert={"urgent": True, "conversation": said} if now in URGENT else None)
        rule = now
        if history:  # a risk can build up over several messages
            joined = safety.read_together(said)
            together = safety.check_message(joined)
            if rule is None:
                together, again = screen_message(joined, self.screen)
                screened = screened and again
            told = {t.text for t in history if t.role == "bot"}
            if together in URGENT and not told & set(safety.MESSAGES[together]):
                return BotReply("fixed_message", fixed(together), together, for_expert={"urgent": True, "conversation": said})
            rule = rule or together
        if rule in FIXED:  # an earlier message was refused or answered already; do not repeat it
            rule = next((r for r in map(safety.check_message, reversed(said)) if r and r not in FIXED), None)
        if not history and rule is None and safety.off_topic(message):
            return BotReply("fixed_message", fixed("out_of_scope"), "out_of_scope")

        def expert(reason: str, **extra) -> BotReply:
            return BotReply("escalate", fixed("expert"), reason, for_expert={"urgent": False, "conversation": said, **extra})

        questions = QUESTIONS_AM if lang == "am" else QUESTIONS
        asked = {s for t in history if t.role == "bot" for q in (QUESTIONS, FOLLOW_UPS, QUESTIONS_AM) for s, v in q.items() if v == t.text}

        def ask(slot: str, reason: str) -> BotReply:
            if len(asked) >= MAX_QUESTIONS or slot in asked:
                return expert("needed_detail_missing", missing=slot)
            return BotReply("ask", questions[slot], reason)

        if rule in {"unidentified_product", "agrochemical_advice"}:
            return expert(rule)
        if self.screen and not screened:  # the second safety layer is down: a person decides
            return expert("safety_check_unavailable")
        vector = self.embed([text], query=True)[0]
        route = self.router.route(text, vector)
        crop = route["crop"]
        if rule == "fertilizer_rate":
            if crop is None:
                return ask("crop", "rate_needs_crop")
            if crop not in CROPS:
                return expert("rate_not_available_for_crop", route=route)
            if place is None:
                return ask("location", "rate_needs_location")
            rate = get_rate(self.hafas, crop, place)
            if rate is None:
                return expert("hafas_unavailable", route=route)
            return BotReply("call_hafas", (lang == "am" and rate.text_am) or rate.text, "rate_from_service_only", [{"title": rate.source, "version": rate.version}])
        if not route["crops_named"]:
            return ask("crop", "crop_unknown")

        match = self._approved(vector, crop, lang)
        if match:
            return BotReply("answer_draft", match.answer, "approved_answer_word_for_word", [{"id": match.id, "trust": match.trust}])
        if len(asked) < MAX_QUESTIONS:
            mentioned = find_slots(text)
            near = vector if len(text) <= PLANNER_CHARS else self.embed([text[-PLANNER_CHARS:]], query=True)[0]  # as in training
            skip = self.answered(text) | asked | ({"location"} if place else set())
            ranked = self.planner.rank(route["best_guess"], crop, mentioned, find_slots(message), asked, skip, near)
            if ranked:  # a detail that was only named gets a narrower question
                return BotReply("ask", FOLLOW_UPS[ranked[0]] if lang == "en" and ranked[0] in mentioned else questions[ranked[0]], "expert_pattern")

        hits = self.search.search(text, vector, crop, TRUSTED) if self.search and crop else []
        hits = [h for h in hits if h["similarity"] >= self.passage_floor]
        if not hits:
            return expert("no_approved_source", route=route)
        if self.model is None or lang != "en":  # Amharic drafting is off until native speakers have tested it
            return expert("no_draft_model" if self.model is None else "amharic_drafting_off", route=route, evidence=hits)
        result = draft(text, {h["id"]: h["text"] for h in hits}, self.model, self.supports)
        if result["problems"]:
            return expert("draft_failed_checks", route=route, evidence=hits, problems=result["problems"])
        body = " ".join(c["text"] for c in result["claims"])
        used = {c["source"] for c in result["claims"]}
        sources = [h["citation"] for h in hits if h["id"] in used and h.get("citation")]
        reviewer = "see_evidence" in PERMISSIONS[user.role]
        return BotReply("answer_draft", f"[DRAFT, needs expert review] {body}" if reviewer else fixed("expert"),
                        "grounded_draft_for_review", sources if reviewer else [],
                        for_expert={"urgent": False, "conversation": said, "draft": result["claims"], "sources": sources})

    def _approved(self, vector: np.ndarray, crop: str | None, lang: str) -> ApprovedAnswer | None:
        if not self.approved or crop is None:
            return None
        score = self.approved_vectors @ vector
        for i in np.argsort(-score):
            a = self.approved[i]
            if score[i] < self.match_floor:
                return None
            if a.crop == crop and language(a.answer) == lang:
                return a
        return None
