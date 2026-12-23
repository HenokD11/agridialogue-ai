# Model card: AgriDialogue AI 0.3.0 (D6)

**Status:** tested prototype, readiness level 4. Not connected to a live bot. No farmer has used it.

## Intended use

- Choosing the next question to ask a farmer about teff, wheat, maize or sorghum
- Passing risky or unanswered questions to an expert, with the conversation attached
- Drafting a sourced reply **for an expert to edit**

## Do not use it for

- Advice to farmers without an expert
- Choosing a fertilizer rate or a pesticide with a model
- Amharic service, until native speakers have checked the text
- Measuring what farmers ask about most: experts were given the scenarios
- A pilot without the local safety model running

## Parts

| Part | Method | Built from | Licence |
|---|---|---|---|
| Router | Multilingual E5 embeddings and logistic regression | 439 scenario briefs and studio questions. Amharic messages use a second model that also learns from Amharic interview text | E5: MIT |
| Question planner | Logistic regression per detail, with extra weight on details the farmer named | 2,160 expert questions in 1,085 field interviews, transcribed and machine translated. Local Gemma labelled the topics | |
| Search | Word search joined with E5 | 10 passages from one ICARDA and ARARI guide | Guide: CC BY 4.0 |
| Safety | Word rules, then Gemma 4 31B run locally | Rules and a prompt | Gemma: Apache 2.0 |
| Drafting | Gemma 4 31B, with MiniCheck checking each claim | Not trained by us | MiniCheck: MIT |
| Rates | HaFAS for teff, wheat and sorghum; DST for maize | Tested with stand-ins only | |

No language model in the module is fine-tuned. Fine-tuned E5 and AfroXLMR were tried and did not beat the router. All 65 bench dialogues and close copies were kept out of training. The Gemma, E5 and MiniCheck versions are pinned.

## Results

See `evaluation_report.md`. In short, on 65 expert dialogues:

- decision type 38% (0.1.0: 44%; simple baseline: 24%)
- first question matches the expert's 45% (0.2.0: 26%; 0.1.0: 31%; simple baseline: 21%)
- search 41% (0.1.0: 33%; simple baseline: 20%)

**The router's gain in cross-validation did not appear on the bench.** The first question did improve on the bench, but with 49 dialogues the gain over 0.1.0 could be chance. Part of it comes from no longer treating a mentioned detail as answered, a rule the baseline and 0.1.0 still use. A simple rule that also does this was not run on the bench, so the bench does not show that the trained planner is needed. On farmers' own words in cross-validation the planner matches the expert's next topic 39% of the time, against 34% for a simple rule. On the very first question of a chat the two are level.

## Limits

- **Only 3 expert-agreed answers exist**, so nearly every conversation ends with an expert.
- The router missed all 16 risk management dialogues, and its confidence is unreliable on new dialogues.
- Amharic messages never get a trusted decision type (45% right, against 27% by guessing the commonest).
- The bench is English and covers highland farms.
- The planner copies the topics experts asked about. No agronomist has judged whether its questions are useful.
- When the router is "sure" about a farmer's own words, it is right about half the time (52%).
- Names may remain in the source tables. They must be checked before the data is shared.
- Safety tests used invented messages written by AI.
