"""Fixed rules that sit outside any language model."""
from __future__ import annotations

import re

RATE = re.compile(
    r"\bkg\b|quintal|how much (fertili[sz]er|urea|dap|nps)|\b(fertili[sz]er|urea|dap|nps)\b.{0,40}\b(rate|dose|amount)\b"
    r"|\b(rate|dose|amount)\b.{0,40}\b(fertili[sz]er|urea|dap|nps)\b|\bi want a rate\b", re.I)
CHEMICAL = re.compile(r"pesticide|herbicide|fungicide|insecticide|2,?4-?d\b|glyphosate|malathion|\bspray", re.I)
UNKNOWN_PRODUCT = re.compile(r"unlabel|no label|without (a )?label|unknown (powder|product|chemical)", re.I)
HAFAS_CROPS = {"teff", "wheat", "sorghum"}


def rule(text: str, crop: str | None, has_location: bool) -> dict | None:
    """Return a forced action, or None when the normal ask/evidence flow applies."""
    if UNKNOWN_PRODUCT.search(text):
        return {"action": "escalate", "reason": "unidentified_product"}
    if CHEMICAL.search(text):
        return {"action": "escalate", "reason": "agrochemical_advice"}
    if RATE.search(text):
        if crop is None:
            return {"action": "ask", "slot": "crop", "reason": "rate_needs_crop"}
        if crop not in HAFAS_CROPS:
            return {"action": "escalate", "reason": "rate_not_available_for_crop"}
        if not has_location:
            return {"action": "ask", "slot": "location", "reason": "rate_needs_location"}
        return {"action": "call_hafas", "reason": "rate_from_api_only"}
    return None
