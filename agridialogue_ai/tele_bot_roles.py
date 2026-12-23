"""Map the live bot's roles to this module's five roles. Matches tele_bot at commit 18e4ed3.

In the bot a person has one staff role, and experts are kept in a separate table. In this module the roles do not nest,
so the same person can be a farmer when asking and an admin when managing.
"""
from __future__ import annotations

from .roles import AccessDenied, Role, User

ASKING = {"user": Role.FARMER, "broadcaster": Role.EXTENSION_AGENT, "admin": Role.FARMER, "super_admin": Role.FARMER}
# Only a super_admin may grant roles in the bot, so only a super_admin becomes ADMIN here.
MANAGING = {"super_admin": Role.ADMIN, "admin": Role.INSTITUTION_MANAGER}


def module_user(key: str, bot_role: str, *, is_expert: bool = False, managing: bool = False, zone: str | None = None,
                consent: bool = False) -> User:
    """bot_role comes from the bot's get_role(), is_expert from its active experts. An unknown role is refused."""
    if managing:
        role = MANAGING.get(bot_role)
    else:
        role = ASKING.get(bot_role)
        if role and is_expert:
            role = Role.EXPERT_REVIEWER
    if role is None:
        raise AccessDenied(f"the bot role {bot_role!r} has no access here")
    return User(key, role, zone, consent)
