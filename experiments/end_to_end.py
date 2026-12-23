"""Run the real trained module on invented messages with every part switched on. HaFAS is a mock."""
import sys, time
from pathlib import Path
from agridialogue_ai.bot_adapter import Turn
from agridialogue_ai.build import build
from agridialogue_ai.drafting import LocalModel, SupportChecker
from agridialogue_ai.hafas import MockHafas
from agridialogue_ai.roles import Role, User
from agridialogue_ai.screen import ModelScreen
private = Path(sys.argv[2]); m = build(Path(sys.argv[1]), private, hafas=MockHafas(), model=LocalModel(), screen=ModelScreen(), supports=SupportChecker(str(private / "models/MiniCheck-Flan-T5-Large")))
print(m.counts); expert = User("e", Role.EXPERT_REVIEWER, consent=True)
for chat, place in [(["My wheat leaves are turning yellow"], None), (["Should I sell my teff now or wait?", "I need money for school fees", "The price is 5000 birr"], None),
                    (["How much urea for my wheat?"], (11.0, 38.0)), (["How much DAP for my maize?"], (11.0, 38.0)), (["my ox drank water where i washed the sprayer"], None),
                    (["የስንዴ ሰብሌ ቢጫ ሆነ"], None), (["How can farmers in my village get good wheat seed together?", "highland", "we are 20 farmers", "we have some land"], None)]:
    h = []; t = time.time()
    for x in chat:
        r = m.handle(x, expert, h, place); h += [Turn("farmer", x), Turn("bot", r.text)]; print("  >", x, "|", r.action, "|", r.reason, "|", r.text[:260])
    print("    seconds per message", round((time.time() - t) / len(chat), 1), "| problems", (r.for_expert or {}).get("problems"))
