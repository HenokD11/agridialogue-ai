import pytest

from agridialogue_ai.roles import PERMISSIONS, AccessDenied, Role, require
from agridialogue_ai.tele_bot_roles import module_user

BOT_ROLES = ("user", "broadcaster", "admin", "super_admin", "dashboard_viewer", "", "Admin", None)
EVERY = sorted(set().union(*PERMISSIONS.values()))


def allowed(permission, zone="Z", **who):
    try:
        require(module_user("k", who.pop("bot_role"), zone="Z", consent=True, **who), permission, zone)
        return True
    except AccessDenied:
        return False


EXPECTED = {
    ("user", False, False): {"ask", "feedback"},
    ("broadcaster", False, False): {"ask", "feedback", "ask_for_farmer", "own_history"},
    ("admin", False, False): {"ask", "feedback"},
    ("super_admin", False, False): {"ask", "feedback"},
    ("admin", False, True): {"usage_summary"},
    ("super_admin", False, True): {"grant_role", "usage_summary", "set_version", "stop_bot"},
    ("admin", True, True): {"usage_summary"},
    ("super_admin", True, True): {"grant_role", "usage_summary", "set_version", "stop_bot"},
    **{(r, True, False): {"ask", "feedback", "see_evidence", "answer_queue", "flag_answer"} for r in ("user", "broadcaster", "admin", "super_admin")},
}


@pytest.mark.parametrize("bot_role", BOT_ROLES)
@pytest.mark.parametrize("is_expert", [False, True])
@pytest.mark.parametrize("managing", [False, True])
def test_every_bot_role_against_every_permission(bot_role, is_expert, managing):
    got = {p for p in EVERY if allowed(p, bot_role=bot_role, is_expert=is_expert, managing=managing)}
    assert got == EXPECTED.get((bot_role, is_expert, managing), set())


def test_a_bot_admin_sees_one_zone_only():
    assert allowed("usage_summary", zone="Z", bot_role="admin", managing=True)
    assert not allowed("usage_summary", zone="Y", bot_role="admin", managing=True)
    with pytest.raises(AccessDenied):
        require(module_user("k", "admin", managing=True), "usage_summary", None)


def test_consent_is_not_assumed():
    with pytest.raises(AccessDenied):
        require(module_user("k", "user"), "ask")
    assert module_user("k", "super_admin", managing=True).role is Role.ADMIN
