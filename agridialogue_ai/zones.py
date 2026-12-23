"""Clean zone names. Official names: OCHA COD-AB Ethiopia (CSA and BoFED), updated 18 December 2026."""
from __future__ import annotations

import re

UNKNOWN = "unknown"
# "North Shoa" is not resolved: there is one in Amhara and one in Oromia.
AMBIGUOUS = "North Shewa (region not stated)"
SPELLINGS = {
    "north shoa": AMBIGUOUS, "north shewa": AMBIGUOUS,
    "south wollo": "South Wello", "south wello": "South Wello",
    "north wollo": "North Wello", "north wello": "North Wello",
    "west harerge": "West Hararge", "west hararge": "West Hararge",
    "wolita": "Wolayita", "wolaita": "Wolayita", "wolayita": "Wolayita",
    "east gojam": "East Gojam", "east gojjam": "East Gojam",
    "silite": "Siltie", "silte": "Siltie", "siltie": "Siltie",
    "south gonder": "South Gondar", "south gondar": "South Gondar",
    "central gonder": "Central Gondar", "central gondar": "Central Gondar",
    "hadiya": "Hadiya", "jimma": "Jimma", "kembata": "Kembata", "arsi": "Arsi", "west shewa": "West Shewa",
    # Woredas recorded in the zone column, placed by the same official list.
    "kalu": "South Wello", "kalu south wollo": "South Wello",
    "fogera": "South Gondar", "gondar zuria": "Central Gondar",
}


def clean_zone(value: str | None) -> str:
    key = " ".join(re.sub(r"[^a-z ]", " ", (value or "").lower()).split())
    key = re.sub(r" (zone|woreda)$", "", key)
    return SPELLINGS.get(key, UNKNOWN)
