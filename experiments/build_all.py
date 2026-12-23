"""Collect every reviewed interview with English text into one private file. Prints counts only.

python experiments/build_all.py <release> <private>. Scenarios that touch the bench stay out, because they have no fold.
"""
import json, sys
from pathlib import Path
from agridialogue_ai.data import questions, read_csv, speaker_turns

release, private = Path(sys.argv[1]), Path(sys.argv[2]); fold = json.loads((private / "folds.json").read_text())["fold"]
case = {c["release_id"]: c for c in read_csv(release / "cases.csv")}; rows, left = [], {"no conversation text": 0, "scenario kept out of training": 0}
for r in read_csv(release / "reviews.csv"):
    if not r["english_conversation"].strip():
        left["no conversation text"] += 1; continue
    key = f"scenario:{r['scenario_id']}"
    if key not in fold or not case[r["release_id"]]["decision_type"]:
        left["scenario kept out of training"] += 1; continue
    turns, asked, said = speaker_turns(r["english_conversation"]), [], {"farmer": [], "expert": []}
    for who, text in turns:
        for q in questions(text):
            asked.append({"who": who, "q": q[-300:], "farmer_before": len(said["farmer"]), "expert_before": len(said["expert"])})
        if who in said:
            said[who].append(text)
    c = case[r["release_id"]]
    rows.append({"id": r["release_id"], "scenario": r["scenario_id"], "fold": fold[key], "label": c["decision_type"], "crop": c["crop"],
                 "rules": r["failed_rules"].split("|"), "summary": r["english_debrief"], "start": [[w, t[:160]] for w, t in turns[:8]], "said": said, "asked": asked})
(private / "full").mkdir(exist_ok=True)
(private / "full/interviews.json").write_text(json.dumps(rows, ensure_ascii=False))
print({"interviews": len(rows), **left, "scenarios": len({r["scenario"] for r in rows}), "questions, either speaker": sum(len(r["asked"]) for r in rows),
       "with a question": sum(bool(r["asked"]) for r in rows), "over 24 questions": sum(len(r["asked"]) > 24 for r in rows)})
