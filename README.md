# AgriDialogue AI

AI/ML analytics module for AgriDialogue, built from expert and farmer Q&A on teff, wheat, maize and sorghum in Ethiopia. It is designed to feed a Telegram advisory chatbot.

**Status: tested prototype, version 0.1.0.** It runs from the command line and passes its tests. It is not yet connected to a live bot, has not been used by farmers, and does not write advice.

## What it does

| Module | Job |
| --- | --- |
| `router.py` | Finds the crop (English and Amharic names) and the type of farm decision (English only) |
| `planner.py` | Learns from expert interviews which missing detail to ask about first |
| `search.py` | Finds similar expert dialogues and field interviews |
| `policy.py` | Fixed rules: fertilizer rates only from the HaFAS API; agrochemical and unlabelled-product questions go to an expert |
| `roles.py` | Five roles, consent check, keyed hashing of Telegram ids, zone limits for managers |
| `assistant.py` | Joins the parts and returns one decision: ask, call HaFAS, use agreed evidence, or escalate |
| `coverage.py` | Shows which crops and decisions the collection covers, hiding counts under 10 |
| `evaluate.py` | Scores everything on the held-out expert bench |

`data_pipeline/` holds the scripts that count, de-identify and package the source data. They need the restricted archive to run.

## Roles

| Role | Can do |
| --- | --- |
| Farmer | Ask and give feedback |
| Extension agent | Also ask for a farmer and see own history |
| Expert reviewer | See evidence, answer the queue, flag answers |
| Institution manager | See usage totals for their own zone |
| Admin | Grant roles, set versions, stop the bot |

## Results

Scored on 65 expert dialogues over 20 scenarios that were kept out of training. Ranges are 95% intervals from resampling scenarios.

| Part | Result | Simple baseline |
| --- | --- | --- |
| Crop named correctly | 90% (75% to 100%) | not measured |
| Decision type correct | 44% (26% to 63%) | 24% (9% to 40%), always the most common type |
| Top 5 search results share the decision type | 33% (20% to 48%) | 20% (16% to 24%), random dialogue on the same crop |
| First question covers a detail the expert asked about first | 32% (16% to 48%) | 21% (7% to 38%), same question order every time |
| One of the top 3 questions does | 44% (27% to 63%) | not measured |

The bench is small and the intervals overlap for most rows, so treat the differences as early signs. See `docs/model_card.md` for limits.

## Run it

```text
pip install -e ".[dev]"
pytest
python -m agridialogue_ai.demo
```

The demo and tests use invented examples. To repeat the evaluation you need access to the restricted data:

```text
python -m agridialogue_ai.evaluate --release <release folder> --bench <bench folder> --out results.json
```

## Use from a bot

```python
from agridialogue_ai.assistant import Assistant
from agridialogue_ai.roles import Role, User, user_key

user = User(key=user_key(telegram_id, SECRET), role=Role.FARMER, consent=True)
decision = assistant.respond(user, messages, has_location=False)
# decision["action"]: ask | call_hafas | advise_from_evidence | escalate
```

## Data

No farmer data is included. The field interviews are de-identified but not anonymous, and neither dataset has a public licence yet. `tests/test_no_data.py` fails if data files or upload calls are added.

## Credits

Henok Desalegn and Gizaw Desta (ICRISAT), Siyabusa Mkuhlani (IITA), Aniruddha Ghosh (Alliance of Bioversity International and CIAT) are the authors of the AgriDialogue datasets.
