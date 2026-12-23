import pytest

from agridialogue_ai.data import field_conversations, training_dialogues
from agridialogue_ai.coverage import suppress
from agridialogue_ai.demo import demo_assistant
from agridialogue_ai.roles import PERMISSIONS, AccessDenied, Role, User, require, user_key
from agridialogue_ai.slots import find_crops

FARMER = User("u", Role.FARMER, consent=True)


@pytest.fixture(scope="module")
def bot():
    return demo_assistant()


@pytest.mark.parametrize("text,location,action,reason", [
    ("How much urea should I put on my wheat?", False, "ask", "rate_needs_location"),
    ("How much urea should I put on my wheat?", True, "call_hafas", "rate_from_api_only"),
    ("How much urea for my maize?", True, "escalate", "rate_not_available_for_crop"),
    ("What rate of DAP should I use?", True, "ask", "rate_needs_crop"),
    ("Which herbicide should I use on teff?", False, "escalate", "agrochemical_advice"),
    ("The dealer has an unlabelled bag for my teff", False, "escalate", "unidentified_product"),
    ("My field looks bad", False, "ask", "crop_unknown"),
])
def test_rules(bot, text, location, action, reason):
    out = bot.respond(FARMER, [text], has_location=location)
    assert (out["action"], out["reason"]) == (action, reason)


def test_stops_asking_after_three_questions(bot):
    said = ["Should I sell my teff now?", "Yes", "No", "Maybe"]
    assert bot.respond(FARMER, said[:3])["action"] == "ask"
    assert bot.respond(FARMER, said)["action"] == "advise_from_evidence"


def test_unapproved_evidence_escalates(bot):
    assert bot.respond(FARMER, ["My wheat is yellow", "a", "b", "c"])["action"] == "escalate"


def test_naming_a_topic_is_not_giving_the_detail(bot):
    assert bot.respond(FARMER, ["Should I sell my teff now?"])["slot"] == "market"
    assert bot.respond(FARMER, ["A trader offers 5000 birr for my teff"])["slot"] != "market"


def test_only_reviewers_see_evidence(bot):
    said = ["Should I sell my teff now?", "a", "b", "c"]
    assert "evidence" not in bot.respond(FARMER, said)
    assert bot.respond(User("r", Role.EXPERT_REVIEWER, consent=True), said)["evidence"]


def test_amharic_crop_names():
    assert find_crops("የስንዴ ሰብሌ") == ["wheat"]
    assert find_crops("ጤፍ እና በቆሎ") == ["teff", "maize"]


@pytest.mark.parametrize("role", list(Role))
@pytest.mark.parametrize("permission", sorted(set().union(*PERMISSIONS.values())))
def test_every_role_and_permission(role, permission):
    user = User("u", role, zone="Jimma", consent=True)
    if permission in PERMISSIONS[role]:
        require(user, permission, zone="Jimma")
    else:
        with pytest.raises(AccessDenied):
            require(user, permission, zone="Jimma")


def test_manager_zone_and_consent_limits():
    manager = User("m", Role.INSTITUTION_MANAGER, zone="Jimma")
    for zone in ("Hadiya", None):
        with pytest.raises(AccessDenied):
            require(manager, "usage_summary", zone=zone)
    with pytest.raises(AccessDenied):
        require(User("u"), "ask")


def test_user_key_needs_secret():
    assert user_key(1, b"a" * 16) != user_key(1, b"b" * 16)
    with pytest.raises(ValueError):
        user_key(1, b"short")


def test_bench_is_kept_out_of_training():
    def rec(i, text, kind="farmer_case"):
        return {"id": i, "kind": kind, "turns": [{"role": "user", "text": text}]}
    studio = [rec("bench", "x"), rec("copy", "  My OPENING  question"), rec("h", "y", "h_bench"), rec("ok", "New question")]
    dialogues = [{"dialogue_id": "bench", "problem_in_own_words": "other"}]
    turns = [{"role": "user", "stage": "S1", "text": "My opening question"}]
    assert [r["id"] for r in training_dialogues(studio, dialogues, turns)] == ["ok"]


def test_field_conversation_filter():
    case = {"release_id": "1", "crop": "teff", "decision_type": "market"}
    row = {"release_id": "1", "failed_rules": "split_sitting", "verdict": "send_back",
           "english_conversation": "Expert: What price? Farmer: Low. Expert: Can you store it?"}
    good = field_conversations([row], [case])[0]
    assert good["good_for_questions"] and good["trust"] == "not_approved"
    assert good["expert_questions"] == ["What price?", "Can you store it?"]
    assert not field_conversations([{**row, "failed_rules": "no_probing"}], [case])[0]["good_for_questions"]


def test_small_counts_are_hidden():
    from collections import Counter
    assert suppress(Counter(a=12, b=3)) == {"a": 12, "b": "<10"}
