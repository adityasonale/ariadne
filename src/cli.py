"""Command-line entry point: `ragpipe users | ingest | query | eval` (or `python -m src.cli ...`)."""

from __future__ import annotations

import argparse
import logging
from contextlib import closing
from pathlib import Path

from src.config import get_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ragpipe")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    users = sub.add_parser("users", help="manage users (humans and machines) and delegations")
    usub = users.add_subparsers(dest="users_command", required=True)
    add = usub.add_parser("add", help="create a user")
    add.add_argument("name")
    add.add_argument("--kind", choices=["human", "machine"], default="human")
    add.add_argument("--role", choices=["admin", "member", "guest", "service"],
                     help="default: member for humans, service for machines")
    usub.add_parser("list", help="list users")
    dlg = usub.add_parser("delegate", help="allow DELEGATE to act on behalf of OWNER")
    dlg.add_argument("delegate")
    dlg.add_argument("owner")

    ing = sub.add_parser("ingest", help="parse new/changed documents for an owner")
    ing.add_argument("--owner", required=True, help="user who will own the documents")
    ing.add_argument("--as", dest="ingested_by", help="act as this user on the owner's behalf (needs delegation)")
    ing.add_argument("--visibility", choices=["private", "household"],
                     help="for new documents (default private); if given, also applied to existing ones")
    ing.add_argument("--data-dir", type=Path, help="override ingestion.data_dir")
    ing.add_argument("--force", action="store_true", help="re-parse every file")
    ing.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], help="override ingestion.device")

    q = sub.add_parser("query", help="ask a question")
    q.add_argument("question")
    sub.add_parser("eval", help="run the evaluation suite")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.command == "users":
            _users(args)
        elif args.command == "ingest":
            _ingest(args)
        else:
            raise SystemExit(f"'{args.command}' is not implemented yet")
    except (LookupError, PermissionError, RuntimeError, FileNotFoundError) as e:
        raise SystemExit(f"error: {e}") from None


def _users(args: argparse.Namespace) -> None:
    from src import users
    from src.db import connect

    with closing(connect(get_settings().ingestion.db_path)) as conn:
        if args.users_command == "add":
            u = users.create_user(conn, args.name, args.kind, args.role)
            print(f"created {u.name} ({u.kind}, {u.role}) id={u.id}")
        elif args.users_command == "list":
            for u in users.list_users(conn):
                print(f"{u.name:<16} {u.kind:<8} {u.role:<8} {'disabled' if u.disabled_at else 'active':<9} {u.id}")
        elif args.users_command == "delegate":
            users.add_delegation(conn, users.get_user(conn, args.delegate), users.get_user(conn, args.owner))
            print(f"{args.delegate} may now act on behalf of {args.owner}")


def _ingest(args: argparse.Namespace) -> None:
    from src.ingestion import ingest

    cfg = get_settings().ingestion
    overrides = {k: v for k, v in {"data_dir": args.data_dir, "device": args.device}.items() if v is not None}
    cfg = cfg.model_copy(update=overrides)
    report = ingest(cfg, owner=args.owner, ingested_by=args.ingested_by, visibility=args.visibility, force=args.force)
    print(report.summary())
    for path, err in report.failed.items():
        print(f"  FAILED {path}: {err}")
    if report.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
