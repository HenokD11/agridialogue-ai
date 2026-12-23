"""Join the parts. Returns a structured decision for the bot; it does not write advice."""
from __future__ import annotations

from .planner import QuestionPlanner
from .policy import rule
from .roles import PERMISSIONS, User, require
from .router import Router
from .search import DialogueSearch
from .slots import QUESTIONS, known_slots

MAX_QUESTIONS = 3
TRUSTED = {"expert_agreed", "field_approved"}


class Assistant:
    def __init__(self, router: Router, planner: QuestionPlanner, search: DialogueSearch) -> None:
        self.router, self.planner, self.search = router, planner, search

    @classmethod
    def train(cls, scenarios: list[dict], dialogues: list[dict], field: list[dict]) -> "Assistant":
        texts = [f"{s['title']} {s['text']}" for s in scenarios]
        labels = [s["decision_type"] for s in scenarios]
        docs = [{k: f[k] for k in ("id", "text", "crop", "decision_type", "trust")} for f in field]
        for r in dialogues:
            kind = (r.get("decisionContext") or {}).get("decision_type") or ""
            opening = r["turns"][0]["text"]
            if kind:
                texts.append(opening)
                labels.append(kind)
            answers = [t["text"] for t in r["turns"] if t.get("role") == "assistant" and (t.get("text") or "").strip()]
            if answers:  # most studio records are question templates with no expert answer yet
                docs.append({
                    "id": r["id"], "text": " ".join([r.get("title") or "", opening, *answers]),
                    "crop": (r.get("metadata") or {}).get("crop") or "", "decision_type": kind,
                    "trust": "expert_agreed" if r.get("status") == "l2_agreed" else "not_approved",
                })
        examples = [(f["decision_type"], " ".join(f["expert_questions"][:3]))
                    for f in field if f["good_for_questions"]]
        return cls(Router().fit(texts, labels), QuestionPlanner().fit(examples), DialogueSearch().fit(docs))

    def respond(self, user: User, messages: list[str], has_location: bool = False) -> dict:
        """messages: everything the farmer has said so far, oldest first."""
        require(user, "ask")
        text = "\n".join(messages)
        route = self.router.route(text)
        out = {"route": route}
        forced = rule(text, route["crop"], has_location)
        if forced:
            out.update(forced)
        elif not route["crops_named"]:
            out.update(action="ask", slot="crop", reason="crop_unknown")
        else:
            known = known_slots(text) | ({"location"} if has_location else set())
            ranked = self.planner.rank(route["decision_type"], known)
            if len(messages) <= MAX_QUESTIONS and ranked:
                out.update(action="ask", slot=ranked[0], reason="expert_pattern")
            else:
                hits = self.search.search(text, crop=route["crop"])
                agreed = [h for h in hits if h["trust"] in TRUSTED]
                out.update(action="advise_from_evidence" if agreed else "escalate",
                           reason="agreed_evidence" if agreed else "no_agreed_evidence")
                if "see_evidence" in PERMISSIONS[user.role]:
                    out["evidence"] = hits
        if out["action"] == "ask":
            out["question"] = QUESTIONS[out["slot"]]
        return out
