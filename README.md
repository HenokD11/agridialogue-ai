# AgriDialogue AI

AI/ML analytics module for AgriDialogue, built from expert and farmer Q&A on teff, wheat, maize and sorghum in Ethiopia. It is designed to feed a Telegram advisory chatbot.

**Status: tested prototype, version 0.3.0 (readiness level 4).** It is not connected to a live bot and no farmer has used it. Drafts go to an expert, never straight to a farmer.

## What it does

| File | Job |
| --- | --- |
| `bot_adapter.py` | One function for the bot: message in; ask, answer, rate, fixed message or escalate out |
| `safety.py`, `screen.py` | Fixed rules in English and Amharic, then a local model that can only add caution |
| `improved.py` | Decision type, next question to ask, and search |
| `annotate.py` | A local model labels expert questions by topic, for training |
| `details.py` | A local model reads which details the farmer has already answered. Optional |
| `hafas.py` | Fertilizer rates: HaFAS for teff, wheat and sorghum, DST for maize |
| `knowledge.py`, `drafting.py` | Openly licensed passages, and drafts whose every claim is checked |
| `roles.py`, `tele_bot_roles.py` | Five roles, consent, and the match with the live bot's roles |
| `coverage.py` | What the collection covers, hiding counts under 10 |
| `build.py`, `bench.py` | Train from the restricted data, and score on the bench |

`assistant.py`, `router.py`, `planner.py`, `search.py`, `policy.py` and `evaluate.py` are version 0.1.0, kept for comparison.

## Roles

| Role | Can do |
| --- | --- |
| Farmer | Ask and give feedback |
| Extension agent | Also ask for a farmer and see own history |
| Expert reviewer | See evidence, answer the queue, flag answers |
| Institution manager | See usage totals for their own zone |
| Admin | Grant roles, set versions, stop the bot |

## Results

Each version was scored once on 65 expert dialogues over 20 scenarios kept out of training.

| Part | Simple baseline | 0.1.0 | 0.2.0 | 0.3.0 |
| --- | --- | --- | --- | --- |
| Decision type correct | 24% | 44% | 38% | 38% |
| First question matches the expert's | 21% | 31% | 26% | 45% |
| Search results share the decision type | 20% | 33% | 41% | 41% |

The first question improved and the decision type did not. The bench is small, so the gain over 0.1.0 could be chance. Part of it comes from no longer treating a mentioned detail as answered, a rule the baseline and 0.1.0 still use. A simple rule that also does this was not run on the bench, so the bench does not show that the trained planner is needed. See `docs/evaluation_report.md` for intervals and the safety tests.

## Run it

```text
pip install -e ".[dev]"
pytest
python -m agridialogue_ai.demo
```

The demo and tests use invented examples and need no models. To repeat the reported numbers you need the restricted data and local models:

```text
experiments/reproduce.sh <data folder> <private folder>
experiments/train_all.sh <data folder> <private folder> <local model addresses>
```

To use it from a bot, see `docs/integration.md`.

## Data

No farmer data is included. The field interviews are de-identified but not anonymous, and neither dataset has a public licence yet. `tests/test_no_data.py` fails if data files or upload calls are added.

## Credits

Henok Desalegn and Gizaw Desta (ICRISAT), Siyabusa Mkuhlani (IITA), Aniruddha Ghosh (Alliance of Bioversity International and CIAT) are the authors of the AgriDialogue datasets.
