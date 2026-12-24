---
name: verify
description: Check a change to AgriDialogue AI end to end. Use after any code, prompt, wording or doc change and before saying it is done, committing or pushing.
---

# Verify

1. **Always:** `scripts/verify.sh`. It runs the tests, a conversation check through the demo module, script syntax, and the search for restricted text. It takes seconds. Without the data folder, as in a cloud session, it says the text search was not run; repeat it on the server before a push.
2. **If you changed anything a farmer's message passes through** (`bot_adapter`, `safety`, `screen`, `improved`, `drafting`, `hafas`, `embed`, `build`, prompts), also run `scripts/verify.sh real`. It puts invented messages through the real trained module on a GPU. It needs the server and a running local Gemma. Look at `nvidia-smi` or `sinfo` first, because the server is shared.
3. **If you changed training or a method:** compare old and new with the matching script in `experiments/`, by scenario, with an interval. Do not use the bench.
4. **After a push:** `scripts/verify.sh public` downloads the public copy without signing in and checks it.

Fix the cause of a failure and run it again. Never loosen a check to make it pass. Report what ran, what failed and what was not run.

The real check prints actions and reasons only, because replies can contain restricted expert text. Keep it that way.
