# AgriDialogue AI

Routes questions from Ethiopian farmers on teff, wheat, maize and sorghum: ask one useful question, fetch a rate, or pass to an expert. Tested prototype, not connected to a live bot.

Read before changing behaviour: `docs/PRODUCT.md`, `docs/DESIGN.md`, `docs/SECURITY.md`.

## Hard rules

- **Never display farmer or expert text.** What you display leaves the server. From the restricted tables print only column names, counts and averages, and debug with invented examples. The trained module can return expert text too, so print its `action` and `reason`, not its `text`.
- **Never send that text anywhere**: no outside API, search or website. Never commit data, or embeddings, indexes or models made from it.
- The data folder is read-only. Write private results to the private folder, never into this repository.
- **Never read the bench or tune on it.** It is scored once per version, on committed code, when the owner asks.
- Never invent a number or a source. If something was not run, write "not run".
- Ask the owner before you push, publish, call the live HaFAS or DST service, touch the live bot, or fine-tune a model.
- Never open `.env*`, `api.env` or `serve.env`. The server is shared: no `sudo`, and stop only jobs you started.
- Commits say what changed. No agent attribution.

## Check your work

Run `scripts/verify.sh` before saying a change is done. The `verify` skill says when to add the real-model check.
