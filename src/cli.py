"""Command-line entry point: `ragpipe db | users | keys | ingest | index | retrieve | eval | serve`
(or `python -m src.cli ...`). The CLI runs locally with direct database access, so it needs no API key."""

from __future__ import annotations

import argparse
import logging
from contextlib import closing
from pathlib import Path

from src.config import Settings, get_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ragpipe")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    db = sub.add_parser("db", help="database schema")
    db.add_subparsers(dest="db_command", required=True).add_parser("migrate", help="create/update the schema")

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

    keys = sub.add_parser("keys", help="manage API keys")
    ksub = keys.add_subparsers(dest="keys_command", required=True)
    kc = ksub.add_parser("create", help="create a key for USER (printed once)")
    kc.add_argument("user")
    kc.add_argument("--label")
    kl = ksub.add_parser("list", help="list keys")
    kl.add_argument("user", nargs="?")
    kr = ksub.add_parser("revoke", help="revoke a key by id")
    kr.add_argument("key_id")

    ing = sub.add_parser("ingest", help="parse new/changed documents for an owner")
    ing.add_argument("--owner", required=True, help="user who will own the documents")
    ing.add_argument("--as", dest="ingested_by", help="act as this user on the owner's behalf (needs delegation)")
    ing.add_argument("--visibility", choices=["private", "household"],
                     help="for new documents (default private); if given, also applied to existing ones")
    ing.add_argument("--data-dir", type=Path, help="override ingestion.data_dir")
    ing.add_argument("--force", action="store_true", help="re-parse every file")
    ing.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], help="override ingestion.device")
    ing.add_argument("--index", action="store_true", help="sync the vector index afterwards")

    sub.add_parser("index", help="sync the vector index with ingested documents")

    r = sub.add_parser("retrieve", help="show the top chunks for a query")
    r.add_argument("query")
    r.add_argument("--viewer", required=True, help="user whose visible documents are searched")
    r.add_argument("-k", type=int)

    ev = sub.add_parser("eval", help="run the retrieval evaluation on a golden set")
    ev.add_argument("--golden", type=Path, help="golden JSONL (default eval.golden_path)")
    ev.add_argument("--viewer", required=True, help="default viewer for questions that don't name one")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--details", action="store_true", help="print per-question results")

    sv = sub.add_parser("serve", help="run the HTTP API (with the ingestion worker)")
    sv.add_argument("--host")
    sv.add_argument("--port", type=int)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    handlers = {"db": _db, "users": _users, "keys": _keys, "ingest": _ingest, "index": _index,
                "retrieve": _retrieve, "eval": _eval, "serve": _serve}
    try:
        handlers[args.command](args, settings)
    except (LookupError, PermissionError, RuntimeError, FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None


def _db(args: argparse.Namespace, settings: Settings) -> None:
    from src.db import migrate

    applied = migrate(settings.ingestion.db_path)
    print(f"applied: {', '.join(applied)}" if applied else "schema is up to date")


def _users(args: argparse.Namespace, settings: Settings) -> None:
    from src import users
    from src.db import connect

    with closing(connect(settings.ingestion.db_path)) as conn:
        if args.users_command == "add":
            u = users.create_user(conn, args.name, args.kind, args.role)
            print(f"created {u.name} ({u.kind}, {u.role}) id={u.id}")
        elif args.users_command == "list":
            for u in users.list_users(conn):
                print(f"{u.name:<16} {u.kind:<8} {u.role:<8} {'disabled' if u.disabled_at else 'active':<9} {u.id}")
        elif args.users_command == "delegate":
            users.add_delegation(conn, users.get_user(conn, args.delegate), users.get_user(conn, args.owner))
            print(f"{args.delegate} may now act on behalf of {args.owner}")


def _keys(args: argparse.Namespace, settings: Settings) -> None:
    from src import users
    from src.db import connect

    with closing(connect(settings.ingestion.db_path)) as conn:
        if args.keys_command == "create":
            key, plaintext = users.create_api_key(conn, users.get_user(conn, args.user), args.label)
            print(f"key id={key.id}\n{plaintext}\n(store it now; it is not shown again)")
        elif args.keys_command == "list":
            owner = users.get_user(conn, args.user) if args.user else None
            names = {u.id: u.name for u in users.list_users(conn)}
            for k in users.list_api_keys(conn, owner):
                state = f"revoked {k.revoked_at}" if k.revoked_at else f"last used {k.last_used_at or 'never'}"
                print(f"{k.id}  {names.get(k.user_id, k.user_id):<12} {k.label or '-':<16} {state}")
        elif args.keys_command == "revoke":
            users.revoke_api_key(conn, args.key_id)
            print(f"revoked {args.key_id}")


def _ingest(args: argparse.Namespace, settings: Settings) -> None:
    from src.ingestion import ingest

    cfg = settings.ingestion
    overrides = {k: v for k, v in {"data_dir": args.data_dir, "device": args.device}.items() if v is not None}
    cfg = cfg.model_copy(update=overrides)
    report = ingest(cfg, owner=args.owner, ingested_by=args.ingested_by, visibility=args.visibility, force=args.force)
    print(report.summary())
    for path, err in report.failed.items():
        print(f"  FAILED {path}: {err}")
    if args.index:
        _index(args, settings)
    if report.failed:
        raise SystemExit(1)


def _index(args: argparse.Namespace, settings: Settings) -> None:
    from src.indexing import create_indexer

    report = create_indexer(settings).sync()
    print(f"index: {report.summary()}")
    for doc_id, err in report.failed.items():
        print(f"  FAILED {doc_id}: {err}")
    if report.failed:
        raise SystemExit(1)


def _retrieve(args: argparse.Namespace, settings: Settings) -> None:
    from src.retrieval import create_retriever

    hits = create_retriever(settings).retrieve(args.query, args.viewer, args.k)
    if not hits:
        print("no results")
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        print(f"\n#{i}  score={h.score:.4f}  {c.metadata.get('file_name')}  page={c.page}  section={c.section}")
        print("-" * 80)
        print(c.text)


def _eval(args: argparse.Namespace, settings: Settings) -> None:
    from src.eval import evaluate, load_golden
    from src.retrieval import create_retriever

    items = load_golden(args.golden or settings.eval.golden_path)
    report = evaluate(create_retriever(settings).retrieve, items, args.viewer, args.k)
    if args.details:
        for r in report.results:
            print(f"recall={r.recall:.2f} rr={r.rr:.2f} ndcg={r.ndcg:.2f} ranks={r.ranks}  {r.question}")
    print(report.summary())


def _serve(args: argparse.Namespace, settings: Settings) -> None:
    from src.api import serve

    serve(settings, args.host, args.port)


if __name__ == "__main__":
    main()
