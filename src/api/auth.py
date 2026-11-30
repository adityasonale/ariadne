"""Request authentication: `X-API-Key` identifies the caller; optional `X-Acting-As` names whose authority
the call uses (needs a delegation row unless it's the caller themself)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from fastapi import HTTPException, status

from src.users import User, authenticate, get_user, require_can_act_for, require_can_read_as


@dataclass(frozen=True)
class Principal:
    actor: User      # who made the call (e.g. karen)
    subject: User    # whose documents / authority (e.g. mom); == actor when not delegating


def resolve(conn: sqlite3.Connection, api_key: str | None, acting_as: str | None, write: bool) -> Principal:
    if not api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key header")
    try:
        actor = authenticate(conn, api_key)
    except PermissionError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(e)) from None
    try:
        subject = get_user(conn, acting_as) if acting_as else actor
    except LookupError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    try:
        (require_can_act_for if write else require_can_read_as)(conn, actor, subject)
    except PermissionError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e)) from None
    return Principal(actor, subject)
