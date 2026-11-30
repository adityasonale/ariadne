"""Principals (humans and machines), delegation, API keys, and the "may X act for Y" rules."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from src.db import NOW

Kind = Literal["human", "machine"]
Role = Literal["admin", "member", "guest", "service"]


@dataclass(frozen=True)
class User:
    id: str
    name: str
    kind: str
    role: str
    disabled_at: str | None

    @property
    def active(self) -> bool:
        return self.disabled_at is None


def create_user(conn: sqlite3.Connection, name: str, kind: Kind, role: Role | None = None) -> User:
    role = role or ("service" if kind == "machine" else "member")
    uid = str(uuid.uuid4())
    with conn:
        conn.execute("INSERT INTO users (id, name, kind, role) VALUES (?, ?, ?, ?)", (uid, name, kind, role))
    return get_user(conn, uid)


def get_user(conn: sqlite3.Connection, name_or_id: str) -> User:
    row = conn.execute(
        "SELECT id, name, kind, role, disabled_at FROM users WHERE id = ? OR name = ?", (name_or_id, name_or_id)
    ).fetchone()
    if row is None:
        raise LookupError(f"Unknown user: {name_or_id}")
    return User(**dict(row))


def list_users(conn: sqlite3.Connection) -> list[User]:
    rows = conn.execute("SELECT id, name, kind, role, disabled_at FROM users ORDER BY name").fetchall()
    return [User(**dict(r)) for r in rows]


def add_delegation(conn: sqlite3.Connection, delegate: User, on_behalf_of: User) -> None:
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO delegations (delegate_id, on_behalf_of) VALUES (?, ?)", (delegate.id, on_behalf_of.id)
        )


def _delegated(conn: sqlite3.Connection, actor: User, owner: User) -> bool:
    return conn.execute(
        "SELECT 1 FROM delegations WHERE delegate_id = ? AND on_behalf_of = ?", (actor.id, owner.id)
    ).fetchone() is not None


def require_can_read_as(conn: sqlite3.Connection, actor: User, viewer: User) -> None:
    """Raise PermissionError unless `actor` may read what `viewer` can see.

    Rules: both active; acting for yourself is allowed, acting for someone else needs an explicit
    delegation row (admins included). Guests may read (as themselves).
    """
    if not actor.active or not viewer.active:
        raise PermissionError("User is disabled")
    if actor.id != viewer.id and not _delegated(conn, actor, viewer):
        raise PermissionError(f"{actor.name} may not act on behalf of {viewer.name}")


def require_can_act_for(conn: sqlite3.Connection, actor: User, owner: User) -> None:
    """Raise PermissionError unless `actor` may write documents owned by `owner`:
    the read rules, and guests own nothing."""
    require_can_read_as(conn, actor, owner)
    if owner.role == "guest" or actor.role == "guest":
        raise PermissionError("Guests are read-only")


def audit(
    conn: sqlite3.Connection, actor_id: str, acting_as: str, action: str,
    target_type: str | None = None, target_id: str | None = None, detail: dict[str, Any] | None = None,
) -> None:
    """Record a write in audit_log; `acting_as` is stored as NULL when it is the actor. Doesn't commit."""
    conn.execute(
        """INSERT INTO audit_log (actor_id, acting_as, action, target_type, target_id, detail)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (actor_id, None if acting_as == actor_id else acting_as, action, target_type, target_id,
         json.dumps(detail) if detail else None),
    )


# --- API keys --------------------------------------------------------------

KEY_PREFIX = "ari_"


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class ApiKey:
    id: str
    user_id: str
    label: str | None
    created_at: str
    last_used_at: str | None
    revoked_at: str | None


def create_api_key(conn: sqlite3.Connection, user: User, label: str | None = None) -> tuple[ApiKey, str]:
    """Returns the key record and the plaintext key. Only the hash is stored; the plaintext is shown once."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    kid = str(uuid.uuid4())
    with conn:
        conn.execute("INSERT INTO api_keys (id, user_id, key_hash, label) VALUES (?, ?, ?, ?)",
                     (kid, user.id, _hash_key(key), label))
        audit(conn, user.id, user.id, "apikey.create", "api_key", kid)
    return _get_key(conn, kid), key


def _get_key(conn: sqlite3.Connection, key_id: str) -> ApiKey:
    row = conn.execute(
        "SELECT id, user_id, label, created_at, last_used_at, revoked_at FROM api_keys WHERE id = ?", (key_id,)
    ).fetchone()
    if row is None:
        raise LookupError(f"Unknown API key: {key_id}")
    return ApiKey(**dict(row))


def list_api_keys(conn: sqlite3.Connection, user: User | None = None) -> list[ApiKey]:
    sql = "SELECT id, user_id, label, created_at, last_used_at, revoked_at FROM api_keys"
    rows = conn.execute(sql + " WHERE user_id = ? ORDER BY created_at", (user.id,)).fetchall() if user else \
        conn.execute(sql + " ORDER BY created_at").fetchall()
    return [ApiKey(**dict(r)) for r in rows]


def revoke_api_key(conn: sqlite3.Connection, key_id: str) -> None:
    key = _get_key(conn, key_id)
    with conn:
        conn.execute(f"UPDATE api_keys SET revoked_at = {NOW} WHERE id = ? AND revoked_at IS NULL", (key_id,))
        audit(conn, key.user_id, key.user_id, "apikey.revoke", "api_key", key_id)


def authenticate(conn: sqlite3.Connection, key: str) -> User:
    """Return the active user owning `key`, or raise PermissionError."""
    row = conn.execute(
        "SELECT id, user_id FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL", (_hash_key(key),)
    ).fetchone()
    if row is None:
        raise PermissionError("Invalid API key")
    user = get_user(conn, row["user_id"])
    if not user.active:
        raise PermissionError("User is disabled")
    with conn:
        conn.execute(f"UPDATE api_keys SET last_used_at = {NOW} WHERE id = ?", (row["id"],))
    return user
