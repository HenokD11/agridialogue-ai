"""Details an adviser may need before advising, and rules that spot them in text."""
from __future__ import annotations

import re

CROPS = {
    "wheat": ("wheat", "ስንዴ"),
    "teff": ("teff", "tef", "ጤፍ"),
    "maize": ("maize", "corn", "በቆሎ"),
    "sorghum": ("sorghum", "ማሽላ"),
    "barley": ("barley", "ገብስ"),
    "faba bean": ("faba bean", "faba", "ባቄላ"),
}

# Written from general agronomy terms before the bench was scored.
PATTERNS = {
    "crop_stage": r"\bstage|tiller|flower|heading|grain fill|knee|emerg|matur|days? after|weeks? after|weeks? old|when did you (sow|plant)|sowing date|planting date|planted",
    "variety": r"variet|\bseeds?\b|hybrid",
    "fertilizer": r"fertili[sz]|\burea\b|\bdap\b|\bnps|manure|compost|top.?dress",
    "soil": r"\bsoils?\b|vertisol|nitisol|drain|waterlog|slope|\bacid|\blime\b|fertility",
    "rainfall": r"\brain|moisture|drought|irrigat|dry spell|\bwater\b",
    "field_history": r"previous|last (season|year)|rotation|cropping history|grew|preceding",
    "symptom": r"yellow|spots?\b|\brust|wilt|\bpests?\b|insect|disease|worm|weed|striga|colou?r|stunt|symptom|patch",
    "management": r"plough|plow|tillage|spacing|\brows?\b|broadcast|weeding|herbicide|pesticide|spray",
    "resources": r"\bcash|money|\bcost|afford|credit|\bloan|labou?r|budget|\bbirr\b|\boxen\b",
    "market": r"\bprice|market|\bsell|\bstor(e|age|ing)\b|buyer|trader",
    "location": r"where is|location|woreda|kebele|\bzone\b|which area|altitude",
    "area": r"hectare|timad|plot size|how (big|large)|size of (the|your)",
}
COMPILED = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}
QUESTIONS = {
    "crop": "Which crop is this about?",
    "crop_stage": "When did you plant, and what stage is the crop at now?",
    "variety": "Which variety did you plant, and where did the seed come from?",
    "fertilizer": "What fertilizer or manure have you used on this plot, and when?",
    "soil": "What is the soil like on this plot, and does water stand on it?",
    "rainfall": "How has the rain been on this plot this season?",
    "field_history": "What did you grow on this plot last season, and how did it do?",
    "symptom": "What do you see on the plants, and is it in patches or across the whole field?",
    "management": "How did you prepare, sow and weed this plot?",
    "resources": "What cash and labour do you have for this?",
    "market": "What price are you offered now, and can you store the crop safely?",
    "location": "Where is the plot?",
    "area": "How large is the plot?",
}


def find_slots(text: str) -> set[str]:
    return {name for name, pattern in COMPILED.items() if pattern.search(text or "")}


def known_slots(text: str) -> set[str]:
    """Details the farmer has given. Naming a topic ("should I sell?") does not count as giving the detail."""
    found = find_slots(text)
    if not re.search(r"\d|\boffer", text or "", re.I):
        found.discard("market")
    if not re.search(r"\d|\b(applied|used|put|added)\b", text or "", re.I):
        found.discard("fertilizer")
    return found


def find_crops(text: str) -> list[str]:
    low = (text or "").lower()
    return [
        crop for crop, words in CROPS.items()
        if any(re.search(rf"\b{re.escape(w)}\b", low) if w.isascii() else w in low for w in words)
    ]
