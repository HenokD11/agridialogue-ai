# Security and safety

## What we protect, in order

1. **People and animals** from harmful advice.
2. **Farmers' words and identity.** The interviews are de-identified, not anonymous, and names may remain.
3. **Keys and accounts.**
4. **Honest results.**

## Threats that matter

| Threat | Protection | Checked by |
|---|---|---|
| Poisoning or self-harm message missed, also when told over several messages | Fixed rules, then a local safety model; urgent help message and a person alerted | `test_safety.py`, `test_bot_adapter.py`, `scripts/verify_real.py` |
| A model gives a fertilizer rate or pesticide advice | Rates only from HaFAS or DST; pesticides and unknown products go to an expert | `test_safety.py`, `test_bot_adapter.py` |
| An unapproved draft reaches a farmer | Drafts go only in `for_expert` | `test_bot_adapter.py` |
| Farmer text leaves the server through code, a commit or an AI agent | Local models only; data kept outside the repository; agents blocked from opening the main text files | `test_no_data.py`, `leak_check.py`, `.claude/settings.json` |
| Someone sees more than their role allows | Access denied unless a role allows it; consent needed first | `test_module.py`, `test_tele_bot_roles.py` |
| Instructions hidden in a message, web page or data file | Treated as content; model output is checked before use | `drafting.py`, `safety.py` |

**The agent block is a safety net, not a wall.** It stops the usual ways of opening a file, but a script can still print one. The rule in `CLAUDE.md` is what counts.

## Accepted for now

- Word rules alone miss most risky messages, so a pilot needs the safety model running.
- The caller proves who the user is. This module trusts the role it is given.
- Heavy traffic and attacks on the server are the bot's concern.

## If something goes wrong

If data or a key is pushed, tell the owner at once. Cancel the key first, then clean the history: deleting the file is not enough.
