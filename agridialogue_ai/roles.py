"""Role-based access. The bot calls require() before each handler."""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    FARMER = "farmer"
    EXTENSION_AGENT = "extension_agent"
    EXPERT_REVIEWER = "expert_reviewer"
    INSTITUTION_MANAGER = "institution_manager"
    ADMIN = "admin"


PERMISSIONS: dict[Role, frozenset[str]] = {
    Role.FARMER: frozenset({"ask", "feedback"}),
    Role.EXTENSION_AGENT: frozenset({"ask", "feedback", "ask_for_farmer", "own_history"}),
    Role.EXPERT_REVIEWER: frozenset({"ask", "feedback", "see_evidence", "answer_queue", "flag_answer"}),
    Role.INSTITUTION_MANAGER: frozenset({"usage_summary"}),
    Role.ADMIN: frozenset({"grant_role", "usage_summary", "set_version", "stop_bot"}),
}


@dataclass(frozen=True)
class User:
    key: str
    role: Role = Role.FARMER
    zone: str | None = None
    consent: bool = False


class AccessDenied(PermissionError):
    pass


def user_key(telegram_id: int, secret: bytes) -> str:
    """Keyed hash. A plain hash of a Telegram id could be reversed by trying every id."""
    if len(secret) < 16:
        raise ValueError("secret must be at least 16 bytes")
    return hmac.new(secret, str(telegram_id).encode(), hashlib.sha256).hexdigest()


def require(user: User, permission: str, zone: str | None = None) -> None:
    if permission not in PERMISSIONS[user.role]:
        raise AccessDenied(f"{user.role.value} may not {permission}")
    if permission in {"ask", "ask_for_farmer"} and not user.consent:
        raise AccessDenied("consent is needed first")
    if user.role is Role.INSTITUTION_MANAGER and (user.zone is None or zone != user.zone):
        raise AccessDenied("managers see their own zone only")
