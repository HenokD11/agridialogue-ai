# AgriDialogue AI module: technical note (D7)

ICRISAT, December 2026. Tested prototype, readiness level 4.

## Problem

Farmers often describe a problem without the details an adviser needs. A chatbot that answers at once may give unsafe advice. This module asks for the most useful missing detail, blocks unsafe requests, and passes the rest to an expert.

## Data

| Source | Size | Used for |
|---|---|---|
| Field cases collected by experts | 5,971 cases; 2,012 with Amharic text | Coverage figures |
| Interviews with usable English text | 1,776, of which 1,085 train the planner | Learning which question to ask next |
| Written questions and scenario briefs | 439 | Learning decision types |
| Expert-agreed answers | 3 | Replies shown word for word |
| Openly licensed guide | 10 passages | Drafts for experts |
| Expert bench | 65 dialogues, 20 scenarios | Testing only |

The interviews are transcribed and machine translated. Of 2,265 reviewed cases, 2 are approved. No field trial data was used to build this module.

## How it works

```text
Telegram message
      |
Role and consent check
      |
Safety: fixed rules + local model ----> urgent help message, refusal, or expert
      |
Rate question? ----> HaFAS (teff, wheat, sorghum) or DST (maize); on failure, expert
      |
Crop and decision type
      |
Expert-agreed answer to the same question? ----> send it word for word
      |
Useful detail missing? ----> ask one question (three at most)
      |
Search approved passages -> local model drafts -> claims checked -> expert edits and sends
```

All models run on the project's own server. No model ever sets a fertilizer rate.

## Methods

- **Decision type and next question:** multilingual E5 embeddings with logistic regression.
- **Search:** word matching joined with embeddings, with separate English and Amharic indexes.
- **Drafting:** Gemma 4 31B writes from approved passages only. Each sentence needs an exact quote, and a second model checks it.
- **Testing:** five fixed folds that keep similar questions together, then one run on the bench with frozen code.

## Results

| Bench, 65 dialogues | Simple baseline | 0.1.0 | Now |
|---|---|---|---|
| Decision type correct | 24% | 44% | 38% |
| First question matches the expert's | 21% | 31% | 45% |
| Search results share the decision type | 20% | 33% | 41% |

**The first question improved; the decision type did not.** The bench is small, so the gain over 0.1.0 could be chance. Part of it comes from no longer treating a mentioned detail as answered, a rule the baseline and 0.1.0 still use. A simple rule that also does this was not run on the bench, so the bench does not show that the trained planner is needed. Search shows an early gain.

**Safety improved.** On unseen invented messages, word rules alone stopped 15 of 55 risky ones; adding the local model stopped 53 of 55. In a second set of 144 through the whole module, all 32 urgent messages were caught and no reply showed an ungrounded rate or a pesticide.

## Roles

Farmer, extension agent, expert reviewer, institution manager and admin. Access is denied unless a role allows it. The roles are mapped to those in the live bot.

## Limits

- **Approved content is the bottleneck.** With 3 agreed answers, almost every conversation ends with an expert.
- No native speaker has checked the Amharic text. In Amharic the decision type is right 45% of the time.
- HaFAS, DST and the live bot were never called.
- No expert has rated the advice, and no farmer has used the module.

## Next steps

1. Check the field data for names.
2. Have experts approve answers, starting with wheat inputs and sorghum diagnosis.
3. Have native speakers check the Amharic text.
4. Have two agronomists rate the 30 prepared outputs.
5. Connect HaFAS in a test setting, then run a small supervised pilot.
