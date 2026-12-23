"""Make a practice bench from training records, to test the bench script without touching the real bench. Scores on it mean nothing."""
import csv, json, sys
from pathlib import Path
from agridialogue_ai.data import opener, read_studio
release, private = Path(sys.argv[1]), Path(sys.argv[2]); out = private / "practice_bench/tables"; out.mkdir(parents=True, exist_ok=True)
fold = json.loads((private / "folds.json").read_text())["fold"]
rows = [r for r in read_studio(release / "studio_cases.jsonl") if f"studio:{r['id']}" in fold and (r.get("decisionContext") or {}).get("decision_type")][:40]
D, T = [], []
for n, r in enumerate(rows):
    i = f"practice-{n}"
    D.append(dict(dialogue_id=i, scenario_id=f"s{n // 3}", crop=r["metadata"]["crop"], decision_type=r["decisionContext"]["decision_type"], may_advise_on_s1="false", problem_in_own_words=f"practice {n}", acceptable_envelope="invented range" if n < 4 else ""))
    T += [dict(dialogue_id=i, turn_idx=0, role="user", intent="", stage="S1", text=opener(r) + " "), dict(dialogue_id=i, turn_idx=1, role="assistant", intent="clarify", stage="S1", text="When did you plant, and which variety?")]
for name, x in (("dialogues", D), ("turns", T)):
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(x[0])); w.writeheader(); w.writerows(x)
print("practice dialogues", len(D))
