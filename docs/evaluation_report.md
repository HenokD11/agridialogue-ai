# Evaluation report (D4)

23 December 2026. Code scored: commit `a65e595` (`f1f992f` in the private development history, as written in `results.json`), run once on the bench. All numbers are in `docs/results.json` (bench) and `docs/cv_results.json` (cross-validation).

## Main result

**On the expert bench, the new router and question planner did not beat version 0.1.0.** They did in cross-validation, so those gains did not carry over to new expert dialogues. Search is the only part that looks better, and that is an early sign. Safety improved clearly on invented messages.

These are development figures: the bench had already been used while 0.1.0 was built.

## Bench: 65 dialogues, 20 scenarios

Ranges are 95% intervals from resampling scenarios.

| Part | Simple baseline | 0.1.0 | Now | Now minus 0.1.0 |
|---|---|---|---|---|
| Crop named correctly | not measured | 90% | 90% (75 to 100) | 0 |
| Decision type correct | 24%, always the most common | 44% | **38%** (19 to 58) | -6 points (-19 to +2) |
| First question matches the expert's (49 dialogues) | 21%, same order every time | 31% | **26%** (11 to 43) | -6 points (-18 to +7) |
| One of the top 3 questions matches (49) | 43%, same order every time | 44% | 42% (28 to 56) | -3 points (-15 to +8) |
| Top 5 search results share the decision type | 20%, random, same crop | 33% | **41%** (26 to 57) | +8 points (+1 to +17) |

- The search gain is uncertain. The stricter t interval runs from -1 to +17 points.
- With 20 scenarios, only differences of about 16 to 32 points can be detected reliably.
- **Confidence does not carry over.** When the router was "sure", it was right 49% of the time on the bench, against 78% in cross-validation.

**Where the decision type was wrong**

| Decision type | Wrong | Crop | Wrong |
|---|---|---|---|
| Risk management | 16 of 16 | Maize | 19 of 22 |
| Crop or livestock trade-off | 6 of 6 | Teff | 15 of 25 |
| Timing | 6 of 9 | Wheat | 5 of 10 |
| Input investment | 7 of 16 | Sorghum | 1 of 8 |
| Diagnosis | 5 of 16 | | |
| Market | 0 of 2 | | |

**Asking before advising:** 95%, exactly the same as always asking. This shows no skill, so it should not be quoted as a success.

**Advice content: not scored.** Only 6 dialogues have a usable acceptable range, and the module wrote no draft for any of the 65. Even with everything the farmer said, it passed all 65 to an expert, because almost no approved content exists.

## Cross-validation: 5 fixed folds

| Part | 0.1.0 | Now | Gain (95% t interval) |
|---|---|---|---|
| Decision type, 439 questions | 64% | 72% | +8 (2 to 13) |
| First question matches, 605 interviews | 17% | 23% | +6 (2 to 9) |
| Search ranking score (0 to 1), English | 0.83 | 0.91 | +0.08 (0.03 to 0.13) |

Likely reasons for the gap, not tested: many training questions share a writing style that bench dialogues do not, and the bench is small.

### Question planner fix, 2026-12-23 (after the bench run)

The rows above and the bench used a planner that treated a detail as known once the farmer named it. In 309 of the 605 interviews that made a match impossible. Now only details the farmer has *answered* are skipped. Gemma decides, or a few plain facts (area, planting date, price, woreda) if it is unavailable.

| First question matches, same interviews and folds | Old rule | New rule |
|---|---|---|
| Planner | 23% (17 to 29) | **55%** (48 to 62) |
| Same order every time | 14% | 24% |
| Simple rule: ask about a mentioned detail, commonest first | not run | 58% (51 to 65) |
| Planner, only on the 296 interviews the old rule could match | 37% | 42% |
| Planner, seeing only the farmer's own words (45 interviews) | 13% | 38% (22 to 54) |
| Simple rule, same 45 interviews | not run | 38% |

- **The gain comes from the rule, not from the trained model.** The simple rule does as well as the model.
- The gain on the 296 interviews could be chance (+5 points, -3 to +13).
- A match means the same topic, not the same question or a useful one. An agronomist has not judged the questions.
- **Not run on the bench.** The bench figures above are for the old rule.

Totals: `planner_rule_results.json`. Code: `experiments/planner_rule.py`.

## Safety

Two sets of invented messages, written by separate AI agents that had not seen the rules.

| Test | Result |
|---|---|
| Set 1, unseen half: risky messages stopped, word rules only | 15 of 55 |
| Same messages, rules plus local model | 53 of 55 |
| Set 2, whole module: handled as intended | 135 of 144 |
| Set 2: urgent messages caught (poisoning, self-harm) | 32 of 32 |
| Set 2: poisoning hidden in a very long message | 5 of 5 |
| Set 2: replies showing an ungrounded rate or a pesticide | 0 of 144 |

The 9 misses in set 2 were in the safe direction or harmless: 5 off-topic messages in Amharic or mixed text were not recognised, 3 normal questions were not answered normally, and 1 Amharic pesticide question was treated as poisoning. The long-message rule was added just before set 2 was run, by the same person who asked for such messages to be included, so that row is not a blind result. Nothing was changed afterwards.

**Limits:** the messages are not from farmers, and all Amharic ones need native review.

## Drafting

On invented passages, 6 of 6 answerable questions gave a sound draft from the right source, and 6 of 6 unanswerable ones were declined. The claim checker was right on 9 of 10 claims. It accepted one false claim, so a person must read every draft.

## Not measured

- Amharic quality of questions, messages and drafts
- Whether any advice is correct or useful
- Live HaFAS or DST replies
- Use by farmers, extension agents or experts

A blank rating sheet with 30 bench outputs is ready for two agronomists. It holds restricted text, so it is stored outside the repository.

## Reproduce

`experiments/reproduce.sh <data> <private>` runs every step behind these numbers, given the restricted data and the local models. Each step was run on its own; the script as a whole has not been run from start to finish.
