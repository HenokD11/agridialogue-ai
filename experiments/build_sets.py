"""Collect the restricted text used in the comparisons into one private file. Prints counts only."""
import argparse, json
from pathlib import Path
from agridialogue_ai.data import field_conversations, opener, questions, read_csv, read_studio, speaker_turns

p = argparse.ArgumentParser(); p.add_argument("--data", type=Path, required=True); p.add_argument("--private", type=Path, required=True)
a = p.parse_args(); rel = a.data / "release-deidentified"
fold = json.loads((a.private / "folds.json").read_text())["fold"]
scen = {s["scenario_id"]: s for s in read_csv(rel / "scenarios.csv")}
cases, reviews = read_csv(rel / "cases.csv"), read_csv(rel / "reviews.csv")
case = {c["release_id"]: c for c in cases}
items = [{"id": k, "text": f"{scen[k[9:]]['title']} {scen[k[9:]]['text']}", "label": scen[k[9:]]["decision_type"], "fold": f}
         for k, f in fold.items() if k.startswith("scenario:")]
for r in read_studio(rel / "studio_cases.jsonl"):
    kind = (r.get("decisionContext") or {}).get("decision_type")
    if f"studio:{r['id']}" in fold and kind:
        items.append({"id": f"studio:{r['id']}", "text": opener(r), "label": kind, "fold": fold[f"studio:{r['id']}"]})
field = []
for f in field_conversations(reviews, cases):
    sid = case[f["id"]]["scenario_id"]
    if f"scenario:{sid}" not in fold:
        continue
    before, first = [], ""
    for who, said in speaker_turns(f["text"]):
        if who == "expert" and questions(said):
            first = questions(said)[0]; break
        if who == "farmer":
            before.append(said)
    opening = next((s for w, s in speaker_turns(f["text"]) if w == "farmer"), "")
    field.append({"id": f["id"], "scenario": sid, "fold": fold[f"scenario:{sid}"], "crop": f["crop"], "label": f["decision_type"],
                  "text": f["text"], "opening": opening, "before": " ".join(before), "first": first,
                  "asked": f["expert_questions"][:3], "good": f["good_for_questions"]})
pairs = [{"id": r["release_id"], "scenario": r["scenario_id"], "fold": fold[f"scenario:{r['scenario_id']}"],
          "am_q": r["amharic_debrief"], "am_d": r["amharic_conversation"], "en_q": r["english_debrief"], "en_d": r["english_conversation"]}
         for r in reviews if f"scenario:{r['scenario_id']}" in fold and "debrief_repeats_conversation" not in r["failed_rules"]
         and all(r[k].strip() for k in ("amharic_debrief", "amharic_conversation", "english_debrief", "english_conversation"))]
queries = [{"id": s, "text": scen[s]["text"], "crop": scen[s]["crop"], "label": scen[s]["decision_type"], "fold": fold[f"scenario:{s}"]}
           for s in sorted({f["scenario"] for f in field})]
(a.private / "sets.json").write_text(json.dumps({"items": items, "field": field, "pairs": pairs, "queries": queries}, ensure_ascii=False))
print({"items": len(items), "field": len(field), "good_for_questions": sum(f["good"] for f in field), "pairs": len(pairs), "queries": len(queries)})
