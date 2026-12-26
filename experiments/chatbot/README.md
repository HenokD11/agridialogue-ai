# Amharic farm adviser: training a 9B chat model

Scripts that turn field conversations and expert debriefs into Amharic chats, fine-tune AfriqueQwen3.5-9B-50Langs-Instruct-v1 on them, and test the result. Research prototype: it has given wrong advice, so an expert must check every answer.

No data, model weights or outputs are here. The scripts read private tables that are not public, and they print counts, never farmer text. They are single-use experiment code, written for a Slurm cluster with 16 to 24 GB GPUs.

| Step | Script | What it does |
|---|---|---|
| 1 | `cases/build_cases.py` | Links each conversation to its debrief and splits cases by scenario |
| 2 | `chat/make_chats.py`, `check_chats.py`, `build_sft.py` | A local Gemma 26B rewrites each case as a chat; chats that break a rule are left out |
| 3 | `clean/label.py`, `clean/build.py` | Takes out questions that copy the farmer or ask for the advice, and adds small talk |
| 4 | `train/train_chat.py` | QLoRA fine-tuning on one or more GPUs |
| 5 | `eval/chat_gen.py`, `behave.py`, `chat_judge.py` | Replies to held-out chats, behaviour counts, and a blind comparison by a local model. Run `chat_gen.py` a second time to finish replies that were cut off |
| 6 | `demo/` | Private test page with ratings |

`rag/search.py` finds similar expert debriefs. `dpo/` (preference pairs) and `flow/` (chats with a better question flow) are unfinished: neither has completed a full run.

## Training

| | First | Retrained |
|---|---|---|
| Training chats | 3,431 | 3,548 (376 of them invented small talk) |
| Assistant turns | 15,408 | 10,675 |
| Epochs | 2 | 2 |

LoRA rank 32, alpha 32, learning rate 1e-4, 4-bit NF4 base.

## Results on 108 held-out chats

| | First | Retrained |
|---|---|---|
| Its questions that mostly copy the farmer | 28% | 16% |
| Its questions that ask the farmer for the advice | 10% | 1% |
| Gives advice where the expert did | 63% | 75% |
| Final replies that get stuck repeating words | 9% | 13% |

These are automatic counts. Correctness of the retrained model's advice: not run.

- The cleaning step and these counts use the same word patterns to find questions that copy the farmer or ask for the advice, so part of that gain is expected.
- 101 of the retrained model's 396 question turns were cut off at the length limit and not run again. The first model had 15. The two shares about questions may change once those turns are finished.
- 41 training chats come from scenarios close to the bench, so do not score this model on the bench.

## Settings

`AGRI_ROOT` is the project folder, `AGRI_PRIVATE` its private results folder, `AGRI_PYTHON` the Python to use, and `BIND` the address of the test page's model server. The job scripts expect to run from `$AGRI_PRIVATE/textllm`, with these folders copied there. `make_chats.py` and `write.py` also need `amh.py`, a reader for spoken Amharic numbers that is not included.
