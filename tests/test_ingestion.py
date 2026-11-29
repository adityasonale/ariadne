"""Ingestion tests against the real schema. A fake parser is used, so Docling isn't needed."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src import users
from src.config import IngestionConfig
from src.db import SchemaMissingError, connect
from src.ingestion import ParseResult, ingest, load_documents
from src.ingestion.docling_parser import DoclingParser
from src.models import Document

MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "0001_initial.sql"


class FakeParser:
    def __init__(self, fingerprint: str = "fake-1", fail_on: set[str] | None = None):
        self._fingerprint = fingerprint
        self.fail_on = fail_on or set()
        self.calls: list[str] = []

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def supports(self, path: Path) -> bool:
        return path.suffix in {".txt", ".pdf"}

    def parse(self, path: Path, doc_id: str) -> ParseResult:
        self.calls.append(path.name)
        if path.name in self.fail_on:
            raise ValueError("corrupt file")
        doc = Document(doc_id=doc_id, source=str(path), text=path.read_text(),
                       metadata={"parser": self.fingerprint, "format": "txt", "pages": 1, "file_name": path.name})
        return ParseResult(doc, native={"pages": 1})


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        db = self.root / "rag.db"
        with closing(sqlite3.connect(db)) as c:          # test setup applies the schema, as you would by hand
            c.executescript(MIGRATION.read_text())
        self.data = self.root / "raw"
        self.data.mkdir()
        self.cfg = IngestionConfig(data_dir=self.data, parsed_dir=self.root / "parsed", db_path=db)
        with closing(connect(db)) as conn:
            users.create_user(conn, "aditya", "human", "admin")
            users.create_user(conn, "mom", "human")
            users.create_user(conn, "guest", "human", "guest")
            karen = users.create_user(conn, "karen", "machine")
            users.add_delegation(conn, karen, users.get_user(conn, "mom"))
        self.write("a.txt", "alpha")
        self.write("sub/b.pdf", "bravo")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, name: str, text: str, root: Path | None = None) -> Path:
        p = (root or self.data) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def run_ingest(self, owner: str = "aditya", parser: FakeParser | None = None, **kw):
        parser = parser or FakeParser()
        return ingest(self.cfg, owner, parser=parser, **kw), parser

    def texts(self, viewer: str = "aditya") -> list[str]:
        return sorted(d.text for d in load_documents(self.cfg, viewer))

    def query(self, sql: str, *params) -> list[sqlite3.Row]:
        with closing(connect(self.cfg.db_path)) as conn:
            return conn.execute(sql, params).fetchall()


class IncrementalTest(Base):
    def test_first_run_parses_all(self) -> None:
        r, p = self.run_ingest()
        self.assertEqual(len(r.parsed), 2)
        self.assertEqual(sorted(p.calls), ["a.txt", "b.pdf"])
        self.assertEqual(self.texts(), ["alpha", "bravo"])

    def test_second_run_skips_unchanged(self) -> None:
        self.run_ingest()
        r, p = self.run_ingest()
        self.assertEqual(p.calls, [])
        self.assertEqual(len(r.skipped), 2)

    def test_touched_file_with_same_content_is_not_reparsed(self) -> None:
        self.run_ingest()
        f = self.data / "a.txt"
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        r, p = self.run_ingest()
        self.assertEqual(p.calls, [])
        self.assertIn(str(f.resolve()), r.skipped)

    def test_changed_content_is_reparsed(self) -> None:
        self.run_ingest()
        self.write("a.txt", "alpha v2")
        r, p = self.run_ingest()
        self.assertEqual(p.calls, ["a.txt"])
        self.assertEqual(self.texts(), ["alpha v2", "bravo"])

    def test_parser_change_forces_reparse(self) -> None:
        self.run_ingest(parser=FakeParser("fake-1"))
        _, p = self.run_ingest(parser=FakeParser("fake-2"))
        self.assertEqual(sorted(p.calls), ["a.txt", "b.pdf"])

    def test_force_reparses(self) -> None:
        self.run_ingest()
        _, p = self.run_ingest(force=True)
        self.assertEqual(len(p.calls), 2)

    def test_duplicate_content_parsed_once(self) -> None:
        self.write("copy_of_a.txt", "alpha")
        r, p = self.run_ingest()
        self.assertEqual(len(p.calls), 2)
        self.assertEqual(len(r.reused), 1)
        self.assertEqual(self.texts(), ["alpha", "bravo"])  # collapsed by content

    def test_failure_recorded_then_retried(self) -> None:
        r, _ = self.run_ingest(parser=FakeParser(fail_on={"b.pdf"}))
        self.assertEqual((len(r.failed), len(r.parsed)), (1, 1))
        rows = self.query("SELECT status, error FROM documents WHERE file_name = 'b.pdf'")
        self.assertEqual(rows[0]["status"], "failed")
        self.assertIn("corrupt file", rows[0]["error"])
        _, p = self.run_ingest()
        self.assertEqual(p.calls, ["b.pdf"])
        self.assertEqual(self.query("SELECT status FROM documents WHERE file_name = 'b.pdf'")[0]["status"], "ok")

    def test_unsupported_and_hidden_files(self) -> None:
        self.write("old.doc", "legacy")
        self.write(".DS_Store", "x")
        r, _ = self.run_ingest()
        self.assertEqual([Path(p).name for p in r.unsupported], ["old.doc"])

    def test_deleted_file_marked(self) -> None:
        self.run_ingest()
        (self.data / "a.txt").unlink()
        r, _ = self.run_ingest()
        self.assertEqual([Path(p).name for p in r.deleted], ["a.txt"])
        self.assertEqual(self.texts(), ["bravo"])
        row = self.query("SELECT status, deleted_at FROM documents WHERE file_name = 'a.txt'")[0]
        self.assertEqual(row["status"], "deleted")
        self.assertIsNotNone(row["deleted_at"])

    def test_reingest_after_delete(self) -> None:
        self.run_ingest()
        (self.data / "a.txt").unlink()
        self.run_ingest()
        self.write("a.txt", "alpha")
        r, p = self.run_ingest()
        self.assertEqual(p.calls, [])           # blob still cached
        self.assertEqual(len(r.reused), 1)
        self.assertEqual(self.texts(), ["alpha", "bravo"])


class MultiUserTest(Base):
    def test_same_content_two_owners_parsed_once_and_isolated(self) -> None:
        self.run_ingest("aditya")
        mom_dir = self.root / "mom"
        self.write("warranty.txt", "alpha", root=mom_dir)   # same bytes as aditya's a.txt
        r = ingest(self.cfg.model_copy(update={"data_dir": mom_dir}), "mom", parser=FakeParser())
        self.assertEqual(len(r.reused), 1)
        self.assertEqual(len(r.parsed), 0)
        mom_docs = list(load_documents(self.cfg, "mom"))
        self.assertEqual([d.metadata["file_name"] for d in mom_docs], ["warranty.txt"])
        self.assertTrue(mom_docs[0].source.endswith("mom/warranty.txt"))  # her own path, not aditya's
        self.assertEqual(self.texts("aditya"), ["alpha", "bravo"])
        self.assertEqual(self.query("SELECT count(*) AS n FROM blobs")[0]["n"], 2)

    def test_parse_cache_holds_no_owner_or_path(self) -> None:
        self.run_ingest()
        for f in (self.root / "parsed").glob("*.json"):
            if f.name.endswith(".native.json"):
                continue
            entry = json.loads(f.read_text())
            self.assertEqual(entry["source"], "")
            self.assertNotIn("file_name", entry["metadata"])

    def test_private_documents_invisible_to_others(self) -> None:
        self.run_ingest("aditya")
        self.assertEqual(self.texts("mom"), [])
        self.assertEqual(self.texts("guest"), [])

    def test_household_documents_visible_to_everyone(self) -> None:
        self.run_ingest("aditya", visibility="household")
        self.assertEqual(self.texts("mom"), ["alpha", "bravo"])
        self.assertEqual(self.texts("guest"), ["alpha", "bravo"])

    def test_visibility_kept_unless_given(self) -> None:
        self.run_ingest("aditya", visibility="household")
        self.run_ingest("aditya")                       # no flag: stays household
        self.assertEqual(self.texts("mom"), ["alpha", "bravo"])
        self.run_ingest("aditya", visibility="private")  # explicit: changes
        self.assertEqual(self.texts("mom"), [])

    def test_delegate_ingests_for_owner(self) -> None:
        r, _ = self.run_ingest("mom", ingested_by="karen")
        self.assertEqual(len(r.parsed), 2)
        rows = self.query(
            "SELECT o.name AS owner, i.name AS by FROM documents d "
            "JOIN users o ON o.id = d.owner_id JOIN users i ON i.id = d.ingested_by"
        )
        self.assertEqual({(x["owner"], x["by"]) for x in rows}, {("mom", "karen")})
        audit = self.query("SELECT a.name AS actor, b.name AS acting_as FROM audit_log l "
                           "JOIN users a ON a.id = l.actor_id JOIN users b ON b.id = l.acting_as")
        self.assertEqual({(x["actor"], x["acting_as"]) for x in audit}, {("karen", "mom")})
        self.assertEqual(len(audit), 2)

    def test_delegate_without_delegation_refused(self) -> None:
        with self.assertRaises(PermissionError):
            self.run_ingest("aditya", ingested_by="karen")
        with self.assertRaises(PermissionError):
            self.run_ingest("mom", ingested_by="aditya")    # admins need a delegation too
        self.assertEqual(self.query("SELECT count(*) AS n FROM documents")[0]["n"], 0)

    def test_guest_cannot_ingest(self) -> None:
        with self.assertRaises(PermissionError):
            self.run_ingest("guest")

    def test_unknown_user(self) -> None:
        with self.assertRaises(LookupError):
            self.run_ingest("nobody")

    def test_deletion_scoped_to_owner(self) -> None:
        self.run_ingest("aditya")
        self.run_ingest("mom", ingested_by="karen")         # same folder, mom's own documents
        (self.data / "a.txt").unlink()
        r, _ = self.run_ingest("aditya")
        self.assertEqual(len(r.deleted), 1)
        self.assertEqual(self.texts("mom"), ["alpha", "bravo"])  # mom's copy untouched until her next run
        self.assertEqual(self.texts("aditya"), ["bravo"])


class DbTest(unittest.TestCase):
    def test_missing_db_and_missing_schema(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SchemaMissingError):
                connect(Path(d) / "nope.db")
            self.assertFalse((Path(d) / "nope.db").exists())  # not silently created
            empty = Path(d) / "empty.db"
            sqlite3.connect(empty).close()
            with self.assertRaises(SchemaMissingError):
                connect(empty)

    def test_foreign_keys_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "rag.db"
            with closing(sqlite3.connect(db)) as c:
                c.executescript(MIGRATION.read_text())
            with closing(connect(db)) as conn:
                self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute("INSERT INTO documents (id, owner_id, ingested_by, file_name, source_uri) "
                                 "VALUES ('d', 'ghost', 'ghost', 'f', '/f')")


class DoclingParserTest(unittest.TestCase):
    """Parts of DoclingParser that don't need Docling installed."""

    def test_supports(self) -> None:
        p = DoclingParser(IngestionConfig())
        for name in ["a.pdf", "b.DOCX", "c.html", "d.xlsx", "e.txt", "f.png"]:
            self.assertTrue(p.supports(Path(name)), name)
        for name in ["a.doc", "b.eml", "c.zip"]:
            self.assertFalse(p.supports(Path(name)), name)

    def test_plain_text_needs_no_docling(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.txt"
            f.write_text("hello")
            r = DoclingParser(IngestionConfig()).parse(f, "id1")
        self.assertEqual(r.document.text, "hello")
        self.assertEqual(r.document.metadata["format"], "txt")
        self.assertIsNone(r.native)

    def test_fingerprint_tracks_settings(self) -> None:
        self.assertNotEqual(DoclingParser(IngestionConfig()).fingerprint,
                            DoclingParser(IngestionConfig(do_ocr=True)).fingerprint)


if __name__ == "__main__":
    unittest.main()
