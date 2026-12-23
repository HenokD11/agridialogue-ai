# Evidence map (D8)

Indicator: SP02, AoW01. Overall: **a tested prototype that meets some parts. The field experimentation part is not met.**

| Part of the indicator | Status | Evidence | Still missing |
|---|---|---|---|
| AI/ML analytics modules | **Met** | `agridialogue_ai/`, 205 passing tests, `docs/analytics.json` | |
| Field experimentation data | **Not met** | A HaFAS client is written. Its developers report field trial calibration (`research_report.md`, R9) | A live HaFAS connection, and written confirmation of which trials each crop layer uses. This module was not trained on trial data |
| Q&A entries | **Met** | 1,085 field interviews and 439 written questions train the module; 1,776 interviews were used in testing (`evaluation_report.md`, `data_audit.md`) | Expert approval: only 3 answers are agreed |
| Tailored content generation | **Partly met** | Questions depend on crop, problem and what is known. Sourced drafts work on invented examples | Approved content. No draft was written for any of the 65 bench dialogues |
| Various contexts | **Partly met** | Four crops, six decision types | Lowland testing, Amharic testing |
| Various users | **Partly met** | Five roles, mapped to the live bot's roles | Use by real users |
| Input into the Telegram chatbot | **Partly met** | `bot_adapter.py`, tested with a mock bot; `integration.md` | Connection to the live bot |
| Refined and improved content generation | **Not met** | Safety and search improved. The first question matches the expert's more often on the bench, though the gain over 0.1.0 could be chance. The router did not beat 0.1.0 | Expert ratings showing better content |
| Site-specific recommendations | **Partly met** | Rates are requested by crop and location, tested with stand-ins | Live HaFAS and DST replies |
| AI/ML model scripts | **Met** | `agridialogue_ai/`, `experiments/`, `experiments/reproduce.sh` | A chosen licence and a place to publish |
| Role-based access | **Met** in the prototype | Every role tested against every permission | Enforcement in the live bot |
