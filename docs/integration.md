# Connecting the module to the Telegram bot (D5)

Tested with a mock bot and a mock HaFAS only. It is not connected to the live bot.

```python
from agridialogue_ai.bot_adapter import Turn
reply = module.handle(message, user, history, place=(lat, lon) or None)
```

| Input | Meaning |
|---|---|
| `message` | The new message |
| `user` | `User(key, role, zone, consent)` from `roles.py`. No consent, or a role without permission, raises `AccessDenied` |
| `history` | Earlier turns, `Turn("farmer" or "bot", text)`. Store the bot's question text unchanged, so it is not asked again |
| `place` | Shared location, if any. Needed for a fertilizer rate |

| `reply.action` | What the bot does |
|---|---|
| `ask` | Send `reply.text` and wait. Three questions at most |
| `answer_draft` | Send `reply.text`. For farmers this is an approved answer word for word, or a notice that an expert will reply |
| `call_hafas` | Send `reply.text`, which came from HaFAS, or from DST for maize. `reply.sources` says which |
| `escalate` | Send `reply.text` and put `reply.for_expert` in the expert queue |
| `fixed_message` | Send `reply.text`. **If `reply.for_expert["urgent"]` is true, alert a person at once** |

`fixed_message` is an addition to the four actions in the plan. Poisoning and self-harm cannot wait in a queue.

**Rules for the bot**

- Never show `reply.for_expert` to a farmer. It holds unapproved drafts and the conversation.
- `reply.sources` and `reply.reason` are for logs and reviewers.
- A model draft never reaches a farmer directly. An expert edits and sends it.

**When something fails**

| Failure | Result |
|---|---|
| HaFAS or DST is down, slow or returns nothing usable | Escalate. No rate is guessed |
| The draft model or claim checker fails | Escalate |
| The safety model fails | Fixed rules still run; everything else escalates |

**Rate services** (never called live so far):

```python
from agridialogue_ai.hafas import DstApi, HafasApi, RateServices
rates = RateServices(HafasApi(FERTILIZER_API_URL, FERTILIZER_API_KEY), DstApi(ADVISORY_API))
```

They receive the crop and the location only. Use an `https` address for DST if there is one, because locations are sent to it.

**Needs:** the E5 model (CPU is enough) and, for the safety model and drafts, a llama.cpp server on one 23 GB GPU. **Without that GPU the safety check falls back to word rules, which missed most risky messages in a blind test.** Do not run a pilot without it.

## Fit with the live bot

Read on 23 December 2026 at `tele_bot` commit 18e4ed3. Nothing in the bot was changed, and it was not run.

### Roles

`tele_bot_roles.module_user()` maps them. Every bot role is tested against every permission.

| In the bot | Asking for advice | Managing |
|---|---|---|
| `user` | farmer | no access |
| `broadcaster` (extension agent) | extension agent | no access |
| Listed in the `experts` table | expert reviewer | by their bot role |
| `admin` | farmer | institution manager, one zone |
| `super_admin` | farmer | admin |
| `dashboard_viewer` or unknown | no access | no access |

A bot `admin` does not become an admin here, because only a `super_admin` can grant roles in the bot. The bot stores no zone for staff, so a bot `admin` sees no usage summary until one is added.
