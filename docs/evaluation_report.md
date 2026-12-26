# Evaluation report (D4)

23 December 2026. Version 0.3.0 was scored once on the bench, as commit `39721f1` (`f72dd17` in the private development history, as written in `docs/results.json`). Version 0.2.0 was scored earlier the same day, as commit `a65e595` (`f1f992f` in `docs/results_0.2.0.json`). Cross-validation totals for 0.2.0 are in `docs/cv_results.json`.

## Main result

**On the expert bench, the first question of version 0.3.0 matches the expert's in 45% of dialogues.** Version 0.2.0 reached 26%, version 0.1.0 31% and a fixed order 21%. The gain over the fixed order is larger than chance would explain, but only just. The gain over 0.1.0 could be chance.

**The decision type did not improve: 38%, against 44% for 0.1.0.** Search looks better than 0.1.0, which is an early sign. Safety improved clearly on invented messages.

These are development figures. The bench was used while 0.1.0 was built, and again for 0.2.0 and 0.3.0. No setting of 0.3.0 was chosen on it.

## Bench: 65 dialogues, 20 scenarios

Ranges are 95% intervals from resampling scenarios.

| Part | Simple baseline | 0.1.0 | 0.2.0 | 0.3.0 | 0.3.0 minus 0.1.0 |
|---|---|---|---|---|---|
| Crop named correctly | not measured | 90% | 90% | 90% (75 to 100) | 0 |
| Decision type correct | 24%, always the most common | 44% | 38% | **38%** (19 to 58) | -6 points (-19 to +2) |
| First question matches the expert's (49 dialogues) | 21%, same order every time | 31% | 26% | **45%** (31 to 60) | +14 points (-10 to +36) |
| One of the top 3 questions matches (49) | 43%, same order every time | 44% | 42% | **61%** (46 to 76) | +17 points (-9 to +42) |
| Top 5 search results share the decision type | 20%, random, same crop | 33% | 41% | **41%** (26 to 57) | +8 points (+1 to +17) |

- **First question:** 0.3.0 minus the fixed order is +24 points (3 to 44; t interval 1 to 47). Part of the gain comes from no longer treating a mentioned detail as answered. The fixed order and 0.1.0 still use that older rule. The simple rule "ask about a mentioned detail" was not run on the bench, so the bench does not show that the trained model is needed.
- The search gain is uncertain. The stricter t interval runs from -1 to +17 points.
- With 20 scenarios, only differences of about 16 to 32 points can be detected reliably.
- **Confidence does not carry over.** When the router was "sure", it was right 49% of the time on the bench, against 78% in the 0.2.0 cross-validation.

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

| Part | 0.1.0 | 0.2.0 | Gain (95% t interval) |
|---|---|---|---|
| Decision type, 439 questions | 64% | 72% | +8 (2 to 13) |
| First question matches, 605 interviews | 17% | 23% | +6 (2 to 9) |
| Search ranking score (0 to 1), English | 0.83 | 0.91 | +0.08 (0.03 to 0.13) |

Likely reasons why the router's gain did not carry over to the bench, not tested: many training questions share a writing style that bench dialogues do not, and the bench is small.

### Question planner fix, 2026-12-23 (between 0.2.0 and 0.3.0)

The rows above and the 0.2.0 bench run used a planner that treated a detail as known once the farmer named it. In 309 of the 605 interviews that made a match impossible. Now only details the farmer has *answered* are skipped. Gemma decides, or a few plain facts (area, planting date, price, woreda) if it is unavailable.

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
- This in-between version was not run on the bench.

Totals: `planner_rule_results.json`. Code: `experiments/planner_rule.py`.

## Training on every usable interview, 2026-12-23 (version 0.3.0)

Of 2,265 reviews, 432 have no conversation text and 57 belong to scenarios kept out for the bench. That leaves 1,776 interviews over 147 scenarios. Local Gemma labelled the topic of each question the adviser asked. Every score below is on folds that were not trained on, with settings chosen inside the training folds. The input is only what the farmer said, not the scenario text, so these figures are lower than the ones above and closer to real use.

### Next question

1,378 interviews have a usable question about a detail after the farmer had spoken. 1,085 of them have one about a *new* detail; those 2,160 questions train the final planner, against 605 before.

| Matches the expert's next new topic, 1,085 interviews | First choice | In top 3 |
|---|---|---|
| Planner 0.2.0, with the answered-details fix | 25% (21 to 28) | 49% |
| Simple rule: ask about a mentioned detail, commonest first | 34% (30 to 38) | 61% |
| **Planner 0.3.0** | **39%** (36 to 43) | **67%** |

- The gain over the simple rule is 5 points (2 to 8). Its settings were chosen on these folds. Choosing them inside the training folds gives the same 39%.
- **It does not help with the first question in a chat.** In 809 of these 1,085 cases the expert had already asked something before the farmer spoke, which does not happen in the bot. On the 276 true first questions the planner (33%) and the rule (34%) are level. On second and third questions the planner is ahead, 39% against 33%.
- **It depends on who labels the question.** With word rules instead of Gemma, the gain over the rule is 1 point (-3 to +4), and on true first questions the 0.2.0 planner scores higher (36% against 29%, 144 cases, could be chance).
- Two interviews on the same scenario choose the same topic about 27% of the time, so a perfect score is not possible. The data does not say which expert asked, and the true limit is not known.
- The checklist per decision type was removed. With it the best score was 37%. Experts went outside it in 27% of cases, and the planner does in 29%.
- The planner now nearly always asks three questions before a draft.
- A match means the same topic. No agronomist has judged the questions, and Gemma's labels were checked on invented questions only.

### Decision type

Main score: the average of accuracy on 439 written items and on the farmer's first three turns (1,619 interviews).

| Model | Written items | Farmer's first three turns | Gain in main score (95% t interval) |
|---|---|---|---|
| Always the commonest type | 35% | 30% | |
| **Frozen E5 and logistic regression (kept)** | 72% | 45% | |
| Fine-tuned E5, best of 3 training sets | 71% | 43% | -1.3 (-3.8 to +1.1) |
| Fine-tuned AfroXLMR-76L, best of 3 | 69% | 41% | -3.9 (-7.0 to -0.8) |
| Local Gemma, no examples | 56% | 47% | -7.4 (-12.7 to -2.1) |
| Local Gemma, 8 written examples | 63% | 48% | -3.6 (-8.0 to +0.9) |
| E5, word counts and Gemma joined, settings chosen inside the folds | 71% | 50% | +2.2 (-0.8 to +5.2) |

- **Nothing clearly beat the model already in use, so it stays.** The interviews do not help it: there are 1,776 of them, but only 147 scenarios and so 147 separate labels.
- The joined model did gain on farmers' words alone, by 5.0 points (1.5 to 8.6). That was a secondary score. It is a lead to test on new data, and it needs the Gemma server for every message.
- **Confidence is weaker on farmers' words.** When the router is "sure" it is right for 77% of written items but 52% of farmers' words. The decision type never decides what a farmer is told; it goes to the planner and the expert.

### Decision type in Amharic

| Model, given Amharic text | Farmer's first three turns (226 interviews) | Summary (1,686 interviews) |
|---|---|---|
| Always the commonest type | 27% | 27% |
| Router 0.2.0, trained on English only | 30% | 35% |
| **Router 0.3.0, a second model that also learns from Amharic interviews** | **45%** (36 to 54) | **45%** (39 to 50) |
| Translate with Gemma, then the English router | 45% | 44% (300 interviews) |
| Local Gemma directly on the Amharic | 47% | 49% (300 interviews) |

- These scores choose settings inside the training folds. The one setting now used scores 46% and 44% (`amharic_kept.json`).
- The gain over 0.2.0 is 15 points (5 to 25) on farmers' words and 10 (3 to 17) on summaries. It brings Amharic level with English on the same interviews (46% and 48%).
- It is still wrong more than half the time, and no confidence cut-off made it reliable. Amharic messages are therefore never marked "sure".
- Gemma is not clearly better and adds 1 to 6 seconds a message, so it is not used here.
- Only 226 interviews mark who is speaking in Amharic, so the first column is a small test. The transcripts have not been checked by native speakers.
- English messages still use the first model, unchanged. The question planner was tested on English text only.

Totals: `amharic_all_interviews.json`, `planner_kept.json`, `planner_all_interviews.json`, `router_all_interviews.json`, `router_gemma.json`, `finetune_router.json`. Code: `experiments/train_all.sh` and the scripts it calls.

## Safety

The safety tests below were run on version 0.3.0. On 26 December 2026 one rule changed: a poisoning told over several messages ("my son drank from a bottle", then "it was malathion") now gets the urgent message. Before, only a message that was urgent by itself did. New unit tests cover it. The blind safety sets were not run again.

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

- How good the Amharic questions, messages and drafts are
- Whether any advice is correct or useful
- Live HaFAS or DST replies
- Use by farmers, extension agents or experts

A blank rating sheet with 30 bench outputs is ready for two agronomists. It holds restricted text, so it is stored outside the repository.

## Reproduce

`experiments/reproduce.sh <data> <private>` runs the checks with the current version, and calls `experiments/train_all.sh` first if its training rows are missing. The 0.2.0 numbers need the code of the 0.2.0 commit, given the restricted data and the local models. Each step was run on its own; neither script has been run from start to finish.
