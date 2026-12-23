"""Label every interview with local Gemma. python experiments/annotate_all.py <private> check|questions|types <url,url> <parallel> [shard/of]"""
import json, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from agridialogue_ai.annotate import MAX_QUESTIONS_READ, Annotator

private, job, urls, par = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(","), int(sys.argv[4])
k, of = map(int, sys.argv[5].split("/")) if len(sys.argv) > 5 else (0, 1); models = [Annotator(u) for u in urls]; t0 = time.time()
INVENTED = [("How long ago did you sow it?", "crop_stage"), ("Is it flowering yet?", "crop_stage"), ("What is the seed called?", "variety"), ("Did you buy the seed or keep it from last harvest?", "variety"),
    ("Did you put any urea or DAP on it?", "fertilizer"), ("How many sacks of compost went on?", "fertilizer"), ("Is the ground black or red?", "soil"), ("Does the plot stay wet for days?", "soil"),
    ("When did it last rain?", "rainfall"), ("Can you bring water from the river?", "rainfall"), ("What grew there the year before?", "field_history"), ("Was it teff or beans on that land last season?", "field_history"),
    ("Are the lower leaves yellow or the upper ones?", "symptom"), ("Did it start at the edge of the field?", "symptom"), ("Have you seen any caterpillars?", "symptom"), ("How many times did you plough?", "management"),
    ("Did you sow in lines?", "management"), ("Have you weeded it?", "management"), ("Can you afford to hire workers?", "resources"), ("Do you have oxen of your own?", "resources"), ("Do you have feed for the animals?", "resources"),
    ("What are traders paying now?", "market"), ("Where will you keep the grain?", "market"), ("Which kebele are you in?", "location"), ("How many timad is it?", "area"), ("What did you plant on this plot?", "crop"),
    ("How are you, is your family well?", "other"), ("Do you agree to be recorded?", "other"), ("Did you understand what I said?", "other"), ("What have you decided to do?", "other")]
if job == "check":
    got = models[0].questions([["expert", "Good morning."], ["farmer", "Good morning, welcome."]], [q for q, _ in INVENTED[:15]])["labels"] + models[0].questions([], [q for q, _ in INVENTED[15:]])["labels"]
    print("invented questions right", sum(a == b for a, (_, b) in zip(got, INVENTED)), "of", len(INVENTED), [(q, b, a) for a, (q, b) in zip(got, INVENTED) if a != b])
    swap = models[0].questions([["farmer", "Good morning, I came from the agriculture office. What problem do you have on your farm?"], ["expert", "My wheat has turned yellow."], ["farmer", "When did you sow it?"], ["expert", "In June."]], ["What problem do you have on your farm?", "When did you sow it?"])
    print("swapped speakers noticed", swap["swapped"])
    for text, want in (("My maize leaves have holes and I do not know why", "diagnosis"), ("Should I sell my teff now or wait", "market"), ("Is it worth buying improved seed this year", "input_investment"), ("When should I sow my wheat", "timing"),
                       ("The rains may stop early, how can I avoid losing everything", "risk_management"), ("Should I leave the straw on the field or feed it to my cow", "crop_livestock_tradeoff")):
        print(want, models[0].decision(text))
    sys.exit()
rows = json.loads((private / "full/interviews.json").read_text())
if job == "questions":
    todo = [(r["id"], lambda m, r=r: m.questions(r["start"], [a["q"] for a in r["asked"][:MAX_QUESTIONS_READ]])) for r in rows if r["asked"]]
else:
    S = json.loads((private / "sets.json").read_text()); one = lambda t: (lambda m: m.decision(t))
    todo = [("item|" + i["id"], one(i["text"])) for i in S["items"]] + [("summary|" + r["id"], one(r["summary"])) for r in rows if len(r["summary"]) > 15]
    todo += [(f"farmer{n}|" + r["id"], one(" ".join(r["said"]["farmer"][:n]))) for n in (1, 3) for r in rows if len(" ".join(r["said"]["farmer"][:n])) > 15]
todo = todo[k::of]


def run(a):
    n, (key, call) = a
    for _ in range(2):
        try: return key, call(models[n % len(models)])
        except Exception as e: err = type(e).__name__
    return key, {"error": err}


with ThreadPoolExecutor(par) as pool: out = dict(pool.map(run, enumerate(todo)))
(private / f"full/{job}_{k}.json").write_text(json.dumps(out))
print(job, len(out), "errors", Counter(v.get("error") for v in out.values() if "error" in v), round(time.time() - t0), "s")
