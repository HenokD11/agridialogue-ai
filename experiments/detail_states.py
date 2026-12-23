"""Local Gemma marks each detail in the interview problems as missing, mentioned or answered. Prints counts only.

python experiments/detail_states.py <private> <model url> [more urls]. planner_rule.py reads the result.
"""
import json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from agridialogue_ai.details import STATES, DetailReader
from agridialogue_ai.slots import PATTERNS, find_slots

private, readers = Path(sys.argv[1]), [DetailReader(u, 180) for u in sys.argv[2:]]
S = json.loads((private / "sets.json").read_text()); brief = {q["id"]: q["text"] for q in S["queries"]}
texts = sorted({brief[x["scenario"]] + "\n" + x["before"] for x in S["field"] if x["good"] and find_slots(x["first"])})
with ThreadPoolExecutor(3 * len(readers)) as run:
    states = list(run.map(lambda a: readers[a[0] % len(readers)].states(a[1]), enumerate(texts)))
(private / "gemma_state.json").write_text(json.dumps(dict(zip(texts, states)), ensure_ascii=False))
for name in PATTERNS:
    seen = Counter(s[name] for s in states); print(name, {k: seen[k] for k in STATES})
