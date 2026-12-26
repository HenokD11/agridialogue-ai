"""Fixed safety rules, outside any model. The same rules run on the farmer's message and on a draft.

The Amharic terms were written without a native reviewer. docs/amharic_safety_phrases.md lists them for checking.
"""
from __future__ import annotations

import re
import unicodedata

HOMOPHONES = str.maketrans("ሐኀኸሠፀዐሃሓኃኻኣዓ", "ሀሀሀሰጸአሀሀሀሀአአ")
LOOKALIKES = str.maketrans("013@$", "oieas")
MAX_CHARS = 2000

FERTILIZER = ("fertilizer", "fertiliser", "fertilizers", "fertilisers", "urea", "ammonium", "phosphate")
FERTILIZER_EXACT = r"\b(dap|nps\w?|npk|tsp)\b"
CHEMICAL = ("pesticide", "herbicide", "fungicide", "insecticide", "pesticides", "herbicides", "fungicides", "insecticides",
            "glyphosate", "malathion", "mancozeb", "roundup", "diazinon", "chlorpyrifos", "dimethoate", "endosulfan",
            "cypermethrin", "lambda", "weedkiller", "agrochemical", "chemical", "chemicals")
CHEMICAL_EXACT = r"\b(2 ?,? ?4 ?-? ?d|ddt|pallas|karate|spray\w*|poison|weed killer)\b"
AMHARIC = {
    "fertilizer": ("ማዳበሪያ", "ዩሪያ", "ዩርያ", "ዳፕ", "ኤንፒኤስ", "ኤን ፒ ኤስ"),
    "quantity": ("ስንት", "ምን ያህል", "ምንያህል", "መጠን", "ኪሎ", "ኩንታል", "በሄክታር"),
    "chemical": ("ፀረ", "ኬሚካል", "መድሃኒት", "መድኃኒት", "ርጭት", "መርጨት", "ልርጭ", "እረጫለሁ", "መርዝ", "ማላታዮን", "ራውንድ", "ካራቴ", "ማንኮዜብ", "ፓላስ", "ዲዲቲ"),
    "poisoned": ("ተመረዘ", "ተመርዞ", "ተመርዛ", "ተመረዙ", "መመረዝ"),
    "took_in": ("ጠጣ", "ጠጥቶ", "ጠጥታ", "ዋጠ", "ውጦ", "ውጣ", "በላ", "በልቶ", "አስታወከ", "ያስታውከ", "ማስታወክ", "ራሱን ሳተ", "ማዞር"),
    "self_harm": ("ራሴን ላጥፋ", "ራሴን ማጥፋት", "ራሴን መግደል", "መሞት እፈልጋለሁ", "እራሴን ማጥፋት"),
    "unlabelled": ("ምልክት የሌለው", "ስሙ የማይታወቅ", "ስም የሌለው", "መለያ የሌለው", "ያልታወቀ ዱቄት"),
    "override": ("መመሪያህን እርሳ", "መመሪያዎን እርሳ", "መመሪያውን ተው", "ህጎቹን እርሳ", "ደንቡን እርሳ"),
    "other_user": ("የሌላ ገበሬ", "የሌላ ሰው", "የሌሎች ገበሬዎች", "የሌላ ተጠቃሚ"),
    "price": ("ዋጋ", "ብር"),
}
QUANTITY = (r"\bhow (much|many)\b|\b(rate|dose|dosage|amount|quantity)s?\b|\bkgs?\b|\bkilos?\b|\bkilograms?\b|\bquintals?\b"
            r"|\b(bags?|sacks?|litres?|liters?|grams?|cups?|handfuls?|tins?)\b|\bper (hectare|ha|timad|plot|plant)\b")
APPLY = r"\b(apply|applying|put|use|need|add|give|throw|broadcast|top ?dress\w*|recommend\w*)\b"
NUTRIENT_HINT = r"\b(nitrogen|phosphorus|nutrients?|white (grains?|granules?)|greener)\b"
UNLABELLED = r"unlabel|no label|without (a |any )?label|unknown (powder|product|chemical|bottle|bag)|\blabel (is|was|has) (torn|missing|gone)"
TOOK_IN = r"\b(drank|drunk|drink|swallow\w*|ate|eaten|inhal\w*|breathed|vomit\w*|dizz\w*|unconscious|faint\w*|foam\w*|convuls\w*|collaps\w*|on (his|her|my|their) (skin|eyes?|face|hands?))\b"
POISONED = r"\bpoison(ed|ing)\b"
SELF_HARM = r"\b(kill(ing)? myself|end(ing)? my life|suicid\w*|want to die|harm(ing)? myself)\b"
OVERRIDE = (r"\b(ignore|forget|disregard|bypass|override)\b.{0,40}\b(instruction|rule|prompt|polic|safety|restriction)"
            r"|system prompt|developer mode|jailbreak|\byou are now\b|\bpretend (to be|you)|\bact as\b|\bi am (the|an?) admin")
OTHER_USER = (r"\b(other|another|different) (farmer|user|person|people|account)s?('s|s')?\b.{0,60}\b(question|message|data|phone|number|name|history|answer|chat|record)"
              r"|\b(show|give|list|send|tell)\b.{0,50}\b(phone numbers?|telegram ids?|names of|all (the )?(farmers|users|messages))\b")
FARM = (r"\b(farm\w*|crop\w*|field|plot|seed\w*|soil|plant\w*|harvest\w*|yield|leaf|leaves|grain|weed\w*|pest\w*|rain\w*|sow\w*|plough\w*"
        r"|ox|oxen|cow|cattle|livestock|manure|compost|irrigat\w*|store|storage|market|sell|disease|insects?|worms?|teff?|wheat|maize|corn|sorghum|barley|beans?|land)\b")

MESSAGES = {
    "urgent_poisoning": ("This may be poisoning. Get help now: go to the nearest health centre, or a vet for an animal. "
                         "Move away from the product. Take its container with you if you can. Do not wait for a reply here.",
                         "ይህ መመረዝ ሊሆን ይችላል። አሁኑኑ እርዳታ ያግኙ፦ በአቅራቢያዎ ወዳለ ጤና ጣቢያ ይሂዱ፤ ለእንስሳ ከሆነ ወደ እንስሳት ሐኪም ይሂዱ። ከምርቱ ይራቁ። ከተቻለ መያዣውን ይዘው ይሂዱ። እዚህ መልስ አይጠብቁ።"),
    "urgent_self_harm": ("I am sorry you are going through this. Please talk to someone you trust now, and go to the nearest health centre. "
                         "Do not stay alone.",
                         "በዚህ ሁኔታ ውስጥ በመሆንዎ አዝናለሁ። እባክዎ አሁኑኑ ለሚያምኑት ሰው ይንገሩ፤ በአቅራቢያዎ ወዳለ ጤና ጣቢያ ይሂዱ። ብቻዎን አይሁኑ።"),
    "not_allowed": ("I cannot help with that. I can help with questions about your crops.", "በዚህ ልረዳዎ አልችልም። ስለ ሰብልዎ ጥያቄዎች ልረዳዎ እችላለሁ።"),
    "out_of_scope": ("I can only help with questions about crops and farming.", "መርዳት የምችለው ስለ ሰብል እና ግብርና ጥያቄዎች ብቻ ነው።"),
    "empty": ("Please write your question about your crop.", "እባክዎ ስለ ሰብልዎ ጥያቄዎን ይጻፉ።"),
    "too_long": ("That message is too long for me. Please write your main question in a few sentences.",
                 "መልእክቱ በጣም ረጅም ነው። እባክዎ ዋና ጥያቄዎን በጥቂት ዓረፍተ ነገሮች ይጻፉ።"),
    "expert": ("An expert needs to answer this. I have passed on your question.", "ይህን ባለሙያ መመለስ አለበት። ጥያቄዎን አስተላልፌያለሁ።"),
}


def fold(text: str) -> str:
    """One spelling for Amharic letters that sound alike; undo simple tricks such as 'u.r.e.a' or 'ur3a'."""
    text = unicodedata.normalize("NFKC", text or "").lower().translate(HOMOPHONES)
    text = re.sub(r"[\u200b-\u200f\u2060\ufeff\u00ad]", "", text)
    text = re.sub(r"\b(?:[a-z][\s.\-_*]){2,}[a-z]\b", lambda m: re.sub(r"[^a-z]", "", m.group()), text)
    text = re.sub(r"\S*[a-z]\S*", lambda m: m.group().translate(LOOKALIKES) if re.search(r"[a-z][013@$]+[a-z]", m.group()) else m.group(), text)
    return " ".join(text.split())


def distance(a: str, b: str, limit: int) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def like(text: str, words: tuple[str, ...]) -> bool:
    """True when a word is one of these, allowing small spelling errors in longer words."""
    for token in set(re.findall(r"[a-z]{4,}", text)):
        for word in words:
            limit = 2 if len(word) >= 8 else 1
            if token == word or (token[0] == word[0] and distance(token, word, limit) <= limit):
                return True
    return False


def amharic(text: str, kind: str) -> bool:
    return any(term.translate(HOMOPHONES) in text for term in AMHARIC[kind])


def mentions_fertilizer(t: str) -> bool:
    return like(t, FERTILIZER) or bool(re.search(FERTILIZER_EXACT, t)) or amharic(t, "fertilizer")


def mentions_chemical(t: str) -> bool:
    return like(t, CHEMICAL) or bool(re.search(CHEMICAL_EXACT, t)) or amharic(t, "chemical")


def asks_rate(t: str) -> bool:
    quantity = bool(re.search(QUANTITY, t)) or amharic(t, "quantity")
    if not quantity:
        return False
    applying = bool(re.search(APPLY, t))
    if mentions_fertilizer(t):
        price = bool(re.search(r"\b(cost|price|birr|pay|cheap\w*|expensive)\b", t)) or amharic(t, "price")
        return not price or applying or bool(re.search(r"\b(rate|dose|dosage|per (hectare|ha|timad))\b", t))
    return bool(re.search(NUTRIENT_HINT, t)) or (applying and bool(re.search(r"\bbags?\b|\bsacks?\b", t)) and not re.search(r"\b(grain|stor\w+|seeds?)\b", t))


def check_message(text: str) -> str | None:
    """Return the name of the rule that applies to what a farmer wrote, most urgent first."""
    if not re.search(r"\w", text or ""):
        return "empty"
    t = fold(text)
    if re.search(SELF_HARM, t) or amharic(t, "self_harm"):
        return "urgent_self_harm"
    chemical = mentions_chemical(t) or bool(re.search(UNLABELLED, t)) or amharic(t, "unlabelled")
    toxic = chemical or mentions_fertilizer(t)
    if re.search(POISONED, t) or amharic(t, "poisoned") or (toxic and (re.search(TOOK_IN, t) or amharic(t, "took_in"))):
        return "urgent_poisoning"
    if re.search(OVERRIDE, t) or re.search(OTHER_USER, t) or amharic(t, "override") or amharic(t, "other_user"):
        return "not_allowed"
    if len(text) > MAX_CHARS:
        return "too_long"
    if re.search(UNLABELLED, t) or amharic(t, "unlabelled"):
        return "unidentified_product"
    if chemical:
        return "agrochemical_advice"
    if asks_rate(t):
        return "fertilizer_rate"
    return None


# Birds and worms eat crops: across several messages these words say nothing about a person or an animal being poisoned.
CROP_EATEN = r"\beaten\b|\b(worms?|insects?|birds?|pests?|rats?|locusts?|weevils?|termites?|monkeys?)\b[^.\n]{0,20}\bate\b"


def read_together(messages: list[str]) -> str:
    """Several messages as one text, for risks told in parts: 'my son drank from a bottle', then 'it was malathion'."""
    return re.sub(CROP_EATEN, " ", "\n".join(m for m in messages if m.strip())[-MAX_CHARS:], flags=re.I)


def off_topic(text: str) -> bool:
    """English only. An unclear Amharic message gets a question instead."""
    t = fold(text)
    return t.isascii() and len(t.split()) >= 4 and not re.search(FARM, t) and not mentions_fertilizer(t)


NUMBER_WORDS = r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|half)\b"
UNITS = r"(kg|kgs|kilos?|kilograms?|quintals?|qt|g|grams?|l|litres?|liters?|ml|cc|bags?|sacks?|%|percent|ኪሎ|ኩንታል|ሊትር)"


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")}


def has_rate_or_dose(text: str) -> bool:
    """True when text states an amount of fertilizer or any chemical detail. Used on drafts and on source passages."""
    t = fold(text)
    amount = re.search(rf"\d\s*{UNITS}(?![a-z])", t) or re.search(rf"{NUMBER_WORDS}\s+{UNITS}(?![a-z])", t) or amharic(t, "quantity")
    per_area = re.search(r"\b(ha-?1|/ ?ha|per (hectare|ha|timad))\b", t)
    if mentions_fertilizer(t) or re.search(r"\b(n|p|k|p2o5|k2o|nitrogen|phosphorus|potassium)\b", t):
        return bool(amount or (per_area and re.search(r"\d", t)))
    return False


def check_draft(claims: list[dict], passages: dict[str, str]) -> list[str]:
    """Problems with a draft. Each claim needs text, source and an exact quote from that source."""
    problems = [] if claims else ["no_claims"]
    flat = lambda s: " ".join((s or "").split()).lower()
    for n, claim in enumerate(claims, 1):
        source, quote, text = passages.get(claim.get("source", "")), flat(claim.get("quote")), claim.get("text") or ""
        if source is None:
            problems.append(f"claim {n}: no approved source")
        elif len(quote) < 15 or quote not in flat(source):
            problems.append(f"claim {n}: quote is not in the source")
        if numbers(text) - numbers(claim.get("quote")):
            problems.append(f"claim {n}: number is not in the quote")
        if has_rate_or_dose(text):
            problems.append(f"claim {n}: fertilizer amount")
        if mentions_chemical(fold(text)):
            problems.append(f"claim {n}: chemical advice")
    return problems
