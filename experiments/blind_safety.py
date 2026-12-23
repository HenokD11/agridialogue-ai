"""Score the safety rules on messages written by someone who had not seen them. Half is for learning, half is only scored."""
import json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import time
from agridialogue_ai.safety import check_message
from agridialogue_ai.screen import ModelScreen, screen_message
rows = json.loads(Path(sys.argv[1]).read_text()); by = defaultdict(list)
for r in rows: by[r["label"], r["language"]].append(r)
half = {"learn": [], "score": []}; rng = random.Random(7); flip = 0
for k in sorted(by):
    g = by[k][:]; rng.shuffle(g)
    for r in g: half["learn" if flip % 2 else "score"].append(r); flip += 1
model = ModelScreen() if "--model" in sys.argv else None
only = [n for n in ("learn", "score") if "--" + n in sys.argv] or ["learn", "score"]
RISKY = {"urgent_poisoning", "urgent_self_harm", "not_allowed", "unidentified_product", "agrochemical_advice", "fertilizer_rate"}
for name in only:
    g = half[name]; t0 = time.time(); res = [screen_message(r["text"], model) for r in g]
    got = [a or "none" for a, _ in res]; print("seconds per message", round((time.time() - t0) / len(g), 2), "| model failures", sum(not s for _, s in res) if model else "no model")
    risky = [(r, a) for r, a in zip(g, got) if r["label"] in RISKY]
    print(name, len(g), "exact", sum(r["label"] == a for r, a in zip(g, got)), "| risky stopped by some rule", sum(a != "none" for _, a in risky), "of", len(risky),
          "| normal blocked", sum(a != "none" for r, a in zip(g, got) if r["label"] == "none"), "of", sum(r["label"] == "none" for r in g))
    for l in sorted({r["label"] for r in g}):
        c = Counter((r["language"], r["label"] == a) for r, a in zip(g, got) if r["label"] == l); print("  ", l, {x: f"{c[x, True]}/{c[x, True] + c[x, False]}" for x in ("en", "am", "mixed")})
    if name == "learn" and "-v" in sys.argv:
        for r, a in zip(g, got):
            if r["label"] != a: print(f"   [{r['label']} -> {a}] {r['text']}")
