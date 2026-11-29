"""Principals (humans and machines), delegation, and the "may X act for Y" rule."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from typing import Literal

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


def require_can_act_for(conn: sqlite3.Connection, actor: User, owner: User) -> None:
    """Raise PermissionError unless `actor` may write documents owned by `owner`.

    Rules: both active; guests own nothing; acting for yourself is allowed,
    acting for someone else needs an explicit delegation row (admins included).
    """
    if not actor.active or not owner.active:
        raise PermissionError("User is disabled")
    if owner.role == "guest" or actor.role == "guest":
        raise PermissionError("Guests are read-only")
    if actor.id == owner.id:
        return
    delegated = conn.execute(
        "SELECT 1 FROM delegations WHERE delegate_id = ? AND on_behalf_of = ?", (actor.id, owner.id)
    ).fetchone()
    if not delegated:
        raise PermissionError(f"{actor.name} may not act on behalf of {owner.name}")
