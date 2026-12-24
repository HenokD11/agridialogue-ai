"""The checks of verify_demo.py on the real trained module and local models. Rates are mocked. Prints no replies.

python scripts/verify_real.py <release> <private> <local model address>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import verify_demo  # noqa: E402

from agridialogue_ai.build import build  # noqa: E402
from agridialogue_ai.drafting import LocalModel, SupportChecker  # noqa: E402
from agridialogue_ai.hafas import MockHafas  # noqa: E402
from agridialogue_ai.screen import ModelScreen  # noqa: E402

# The word rules miss this one, so it shows that the local safety model works.
verify_demo.CASES.append(("my daughter swallowed what we put in the store against weevils", "fixed_message", "urgent_poisoning"))
release, private, url = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
verify_demo.report(build(release, private, hafas=MockHafas(), model=LocalModel(url), screen=ModelScreen(url),
                         supports=SupportChecker(str(private / "models/MiniCheck-Flan-T5-Large"))))
