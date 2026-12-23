"""Show where the field collection is strong and where it is thin.

Experts were given scenarios to take to farmers, so these counts describe what was
collected. They do not measure what farmers ask about most.
"""
from __future__ import annotations

from collections import Counter

from .slots import PATTERNS, find_slots
from .zones import clean_zone

MIN_CELL = 10
CAVEAT = ("Experts were given scenarios to take to the field. These counts show the collection plan, "
          "not what farmers ask about most.")


def suppress(counts: Counter) -> dict[str, int | str]:
    return {k: (n if n >= MIN_CELL else f"<{MIN_CELL}") for k, n in counts.most_common()}


def summarise(cases: list[dict]) -> dict:
    has_text = [c for c in cases if "1" in (c["has_conversation_transcript"], c["has_debrief_transcript"])]
    pair = lambda c: f"{c['crop'] or 'unknown'} / {c['decision_type'] or 'unknown'}"
    return {
        "caveat": CAVEAT,
        "cases": len(cases),
        "zone": suppress(Counter(clean_zone(c["zone"]) for c in cases)),
        "cases_with_transcript": len(has_text),
        "crop": suppress(Counter(c["crop"] or "unknown" for c in cases)),
        "agroecology": suppress(Counter(c["agroecology"] or "not recorded" for c in cases)),
        "decision_type": suppress(Counter(c["decision_type"] or "unknown" for c in cases)),
        "crop_and_decision": suppress(Counter(map(pair, cases))),
        "crop_and_decision_with_transcript": suppress(Counter(map(pair, has_text))),
    }


def question_patterns(field: list[dict]) -> dict:
    """Which details experts ask about in their first three questions: the details farmers most often leave out."""
    use = [f for f in field if f["good_for_questions"]]
    rows = [(f["decision_type"], find_slots(" ".join(f["expert_questions"][:3]))) for f in use]
    totals = Counter(k for k, _ in rows)
    return {"caveat": CAVEAT, "interviews": len(use), "share_of_interviews_asking": {
        kind: {s: round(sum(k == kind and s in a for k, a in rows) / n, 2) for s in PATTERNS}
        for kind, n in totals.items() if n >= MIN_CELL}}


def answer_gaps(cases: list[dict], approved: list[dict]) -> dict:
    """Crop and decision pairs with collected cases but no approved answer. Small groups are left out."""
    pairs = Counter((c["crop"], c["decision_type"]) for c in cases if c["crop"] and c["decision_type"])
    have = {(a["crop"], a["decision_type"]) for a in approved}
    big = {p: n for p, n in pairs.items() if n >= MIN_CELL}
    return {"caveat": CAVEAT, "pairs": len(big), "pairs_with_an_approved_answer": sum(p in have for p in big),
            "without": {" / ".join(p): n for p, n in sorted(big.items(), key=lambda x: -x[1]) if p not in have}}
