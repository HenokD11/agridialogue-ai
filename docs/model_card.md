# Model card: AgriDialogue AI 0.1.0

## Models

- **Router:** crop names by rule; decision type by logistic regression on word and character features. Trained on 160 scenario briefs and 281 studio questions.
- **Question planner:** how often each detail appears in an expert's first three questions, by decision type. Trained on 1,055 field interviews.
- **Search:** word and character TF-IDF merged by rank, over 1,840 documents.

No large language model is used, and nothing was fine-tuned.

## Data checks

- Bench dialogues were removed from training by id and by matching opening question.
- Of the 1,840 searchable documents, only 5 are expert-agreed or approved. The module will not base advice on the others, so it usually asks or escalates.
- Of 2,265 reviewed field cases, 2,235 carry a send-back verdict, mostly for split sittings or missing transcripts. They are used to learn question patterns, not as advice.

## Known limits

- The English interviews are machine transcribed and machine translated. Speaker labels are sometimes swapped.
- The planner spots details with keyword rules, which miss unusual wording.
- The bench is in English and covers highland farms only. Amharic is limited to crop names, and Amharic performance is not measured.
- Search is scored on matching decision type, not on whether the advice would be useful.
- The bench was scored during development, after two planner changes: more training data, and a fix to how given details are recognised. Treat the results as development figures.
- Safety rules are pattern based. They need expert review before any pilot.

## Not suitable for

Giving advice to farmers without an expert, or measuring what farmers ask about most. Experts were given scenarios to take to the field, so case counts reflect the collection plan.
