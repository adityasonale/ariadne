"""HTTP API over fakes: auth and delegation, documents, retrieval, ingestion jobs (worker run inline)."""

from __future__ import annotations

import functools
import time
import unittest

from fastapi.testclient import TestClient

from src import users
from src.api import Services, create_app
from src.config import Settings
from src.ingestion import ingest
from tests.helpers import FakeParser, PipelineCase, make_stack


class ApiTest(PipelineCase):
    def setUp(self) -> None:
        super().setUp()
        _, self.store, _, self.indexer, retriever = make_stack(self, max_tokens=12)
        services = Services(ingestion=self.cfg, retriever=retriever, store=self.store,
                            ingest=functools.partial(ingest, parser=FakeParser(with_native=False)),
                            sync_index=self.indexer.sync)
        self.app = create_app(Settings(), services, run_worker=False)
        self.worker = services.worker
        self.client = TestClient(self.app)
        with self.conn() as conn:
            self.keys = {name: users.create_api_key(conn, users.get_user(conn, name))[1]
                         for name in ("aditya", "mom", "guest", "karen")}

    def h(self, who: str, acting_as: str | None = None) -> dict[str, str]:
        headers = {"X-API-Key": self.keys[who]}
        if acting_as:
            headers["X-Acting-As"] = acting_as
        return headers

    def ingest_job(self, who: str, path: str, acting_as: str | None = None, **body) -> str:
        r = self.client.post("/ingest", json={"path": path, **body}, headers=self.h(who, acting_as))
        self.assertEqual(r.status_code, 202, r.text)
        self.worker.run_pending()
        return r.json()["job_id"]

    def test_health_needs_no_key(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.json(), {"status": "ok", "db": True, "vector_store": True})

    def test_auth_errors(self) -> None:
        self.assertEqual(self.client.get("/documents").status_code, 401)
        self.assertEqual(self.client.get("/documents", headers={"X-API-Key": "ari_wrong"}).status_code, 401)
        self.assertEqual(self.client.get("/documents", headers=self.h("karen", "aditya")).status_code, 403)
        self.assertEqual(self.client.get("/documents", headers=self.h("karen", "nobody")).status_code, 404)
        with self.conn() as conn:
            key_id = users.list_api_keys(conn, users.get_user(conn, "mom"))[0].id
            users.revoke_api_key(conn, key_id)
        self.assertEqual(self.client.get("/documents", headers=self.h("mom")).status_code, 401)

    def test_delegate_ingests_and_retrieves_for_owner(self) -> None:
        self.write("mom/warranty.txt", "Washing machine warranty expires in March.")
        job_id = self.ingest_job("karen", "mom", acting_as="mom")
        job = self.client.get(f"/ingest/{job_id}", headers=self.h("karen", "mom")).json()
        self.assertEqual(job["status"], "done", job)
        self.assertEqual([(i["file_name"], i["status"]) for i in job["items"]], [("warranty.txt", "done")])

        docs = self.client.get("/documents", headers=self.h("mom")).json()["documents"]
        self.assertEqual([(d["file_name"], d["own"], d["status"]) for d in docs], [("warranty.txt", True, "ok")])

        chunks = self.client.post("/retrieve", json={"query": "warranty"}, headers=self.h("karen", "mom")).json()
        self.assertEqual(chunks["chunks"][0]["file_name"], "warranty.txt")
        # private to mom: aditya sees nothing
        r = self.client.post("/retrieve", json={"query": "warranty"}, headers=self.h("aditya")).json()
        self.assertEqual(r["chunks"], [])

    def test_guest_reads_but_cannot_ingest(self) -> None:
        self.write("shared/manual.txt", "Router admin password is on the sticker.")
        self.ingest_job("aditya", "shared", visibility="household")
        r = self.client.post("/retrieve", json={"query": "router password", "k": 1}, headers=self.h("guest"))
        self.assertEqual(r.json()["chunks"][0]["file_name"], "manual.txt")
        self.assertEqual(self.client.post("/ingest", json={}, headers=self.h("guest")).status_code, 403)

    def test_path_must_stay_inside_data_dir(self) -> None:
        for path in ("../", "missing"):
            r = self.client.post("/ingest", json={"path": path}, headers=self.h("aditya"))
            self.assertEqual(r.status_code, 400, path)

    def test_job_visible_only_to_its_parties(self) -> None:
        self.write("a/x.txt", "x")
        job_id = self.ingest_job("aditya", "a")
        self.assertEqual(self.client.get(f"/ingest/{job_id}", headers=self.h("mom")).status_code, 404)
        self.assertEqual(self.client.get(f"/ingest/{job_id}", headers=self.h("aditya")).status_code, 200)

    def test_failed_file_reported_on_job(self) -> None:
        self.app.state.services.worker.ingest = functools.partial(ingest, parser=FakeParser(
            fail_on={"bad.txt"}, with_native=False))
        self.write("a/bad.txt", "x")
        self.write("a/good.txt", "y")
        job = self.client.get(f"/ingest/{self.ingest_job('aditya', 'a')}", headers=self.h("aditya")).json()
        self.assertEqual(job["status"], "done")
        self.assertIn("bad.txt", job["error"])
        self.assertEqual({i["file_name"]: i["status"] for i in job["items"]}, {"bad.txt": "failed", "good.txt": "done"})

    # --- uploads, deletion, visibility -------------------------------------------

    def upload(self, who: str, name: str, text: str, acting_as: str | None = None, run: bool = True, **form):
        r = self.client.post("/documents", files={"file": (name, text.encode())},
                             data={k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in form.items()},
                             headers=self.h(who, acting_as))
        if r.status_code == 202 and run:
            self.worker.run_pending()
        return r

    def retrieve_files(self, who: str, query: str) -> list[str]:
        r = self.client.post("/retrieve", json={"query": query, "k": 10}, headers=self.h(who))
        return [c["file_name"] for c in r.json()["chunks"]]

    def test_upload_is_pending_then_parsed_and_indexed(self) -> None:
        r = self.upload("aditya", "notes.txt", "Boiler service is due in October.", run=False)
        self.assertEqual(r.status_code, 202, r.text)
        doc = r.json()["document"]
        self.assertEqual((doc["file_name"], doc["status"], doc["visibility"]), ("notes.txt", "pending", "private"))
        self.assertTrue((self.cfg.uploads_dir / self.aditya.id / "notes.txt").is_file())

        self.worker.run_pending()
        job = self.client.get(f"/ingest/{r.json()['job_id']}", headers=self.h("aditya")).json()
        self.assertEqual(job["status"], "done", job)
        self.assertEqual([(i["document_id"], i["status"]) for i in job["items"]], [(doc["id"], "done")])
        docs = self.client.get("/documents", headers=self.h("aditya")).json()["documents"]
        self.assertEqual([(d["id"], d["status"]) for d in docs], [(doc["id"], "ok")])
        self.assertEqual(self.retrieve_files("aditya", "boiler service"), ["notes.txt"])
        self.assertEqual(self.retrieve_files("mom", "boiler service"), [])

    def test_upload_name_conflict_and_replace(self) -> None:
        first = self.upload("aditya", "plan.txt", "Paint the fence in spring.").json()["document"]
        r = self.upload("aditya", "plan.txt", "Replace the gutters in autumn.")
        self.assertEqual(r.status_code, 409)
        r = self.upload("aditya", "plan.txt", "Replace the gutters in autumn.", replace=True)
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(r.json()["document"]["id"], first["id"])
        r = self.client.post("/retrieve", json={"query": "fence gutters", "k": 10}, headers=self.h("aditya"))
        texts = [c["text"] for c in r.json()["chunks"]]
        self.assertEqual(len(texts), 1, texts)              # the old content's chunk is gone
        self.assertIn("gutters", texts[0])

    def test_upload_rejections(self) -> None:
        self.assertEqual(self.upload("aditya", "tool.exe", "x").status_code, 415)
        for bad in (".hidden.txt", "con.txt", "a:b.txt", ""):
            self.assertIn(self.upload("aditya", bad, "x").status_code, (400, 422), bad)
        self.assertEqual(self.upload("guest", "g.txt", "x").status_code, 403)
        self.assertEqual(self.upload("karen", "k.txt", "x", acting_as="aditya").status_code, 403)
        self.app.state.services.max_upload_bytes = 10
        self.assertEqual(self.upload("aditya", "big.txt", "x" * 100_000).status_code, 413)
        self.assertEqual(self.upload("aditya", "big2.txt", "x" * 100).status_code, 413)   # caught while copying
        self.assertEqual(list((self.cfg.uploads_dir / self.aditya.id).iterdir()), [])     # no temp files left

    def test_upload_path_in_name_is_reduced_to_base_name(self) -> None:
        r = self.upload("aditya", "../../evil.txt", "x")
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(r.json()["document"]["file_name"], "evil.txt")
        self.assertTrue((self.cfg.uploads_dir / self.aditya.id / "evil.txt").is_file())

    def test_delete_applies_before_index_sync(self) -> None:
        doc = self.upload("karen", "receipt.txt", "Fridge receipt from the appliance store.", acting_as="mom",
                          visibility="household").json()["document"]
        self.assertEqual(self.retrieve_files("aditya", "fridge receipt"), ["receipt.txt"])
        # aditya sees it (household) but doesn't own it
        self.assertEqual(self.client.delete(f"/documents/{doc['id']}", headers=self.h("aditya")).status_code, 403)
        self.assertEqual(self.client.delete("/documents/nope", headers=self.h("mom")).status_code, 404)

        r = self.client.delete(f"/documents/{doc['id']}", headers=self.h("karen", "mom"))
        self.assertEqual(r.json(), {"id": doc["id"], "status": "deleted", "source_removed": True})
        self.assertFalse((self.cfg.uploads_dir / self.mom.id / "receipt.txt").exists())
        self.assertEqual(self.retrieve_files("aditya", "fridge receipt"), [])   # worker hasn't synced yet
        self.assertEqual(self.client.get("/documents", headers=self.h("mom")).json()["documents"], [])
        self.assertEqual(self.client.delete(f"/documents/{doc['id']}", headers=self.h("mom")).status_code, 404)

        self.worker.run_pending()   # the requested sync drops the points
        with self.conn() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM index_state WHERE document_id = ?", (doc["id"],)).fetchone())
        # the name is free again
        self.assertEqual(self.upload("mom", "receipt.txt", "New fridge receipt.").status_code, 202)

    def test_delete_folder_document_removes_its_file(self) -> None:
        path = self.write("a/old.txt", "Old insurance policy.")
        self.ingest_job("aditya", "a")
        doc_id = self.client.get("/documents", headers=self.h("aditya")).json()["documents"][0]["id"]
        r = self.client.delete(f"/documents/{doc_id}", headers=self.h("aditya"))
        self.assertTrue(r.json()["source_removed"])
        self.assertFalse(path.exists())
        self.ingest_job("aditya", "a")   # it doesn't come back
        self.assertEqual(self.client.get("/documents", headers=self.h("aditya")).json()["documents"], [])

    def test_visibility_change_applies_before_index_sync(self) -> None:
        doc = self.upload("mom", "recipe.txt", "Lentil soup recipe from grandma.").json()["document"]
        self.assertEqual(self.retrieve_files("aditya", "lentil soup"), [])
        r = self.client.patch(f"/documents/{doc['id']}", json={"visibility": "household"}, headers=self.h("mom"))
        self.assertEqual(r.json()["visibility"], "household", r.text)
        self.worker.run_pending()
        self.assertEqual(self.retrieve_files("aditya", "lentil soup"), ["recipe.txt"])

        self.assertEqual(self.client.patch(f"/documents/{doc['id']}", json={"visibility": "private"},
                                           headers=self.h("aditya")).status_code, 403)
        self.assertEqual(self.client.patch(f"/documents/{doc['id']}", json={"visibility": "public"},
                                           headers=self.h("mom")).status_code, 422)
        r = self.client.patch(f"/documents/{doc['id']}", json={"visibility": "private"},
                              headers=self.h("karen", "mom"))
        self.assertEqual(r.json()["visibility"], "private")
        self.assertEqual(self.retrieve_files("aditya", "lentil soup"), [])     # before the sync
        self.assertEqual(self.retrieve_files("mom", "lentil soup"), ["recipe.txt"])
        with self.conn() as conn:
            actions = [row["action"] for row in conn.execute(
                "SELECT action FROM audit_log WHERE target_id = ? ORDER BY id", (doc["id"],))]
        self.assertEqual(actions, ["document.upload", "document.ingest", "document.visibility", "document.visibility"])

    def test_fair_order_and_crash_recovery(self) -> None:
        from src.api.jobs import claim_next, enqueue, requeue_interrupted

        with self.conn() as conn:
            a1 = enqueue(conn, self.aditya.id, self.aditya.id, {"path": ""})
            a2 = enqueue(conn, self.aditya.id, self.aditya.id, {"path": ""})
            m1 = enqueue(conn, self.mom.id, self.mom.id, {"path": ""})
            urgent = enqueue(conn, self.mom.id, self.mom.id, {"path": ""}, priority=5)
            order = []
            for _ in range(3):
                order.append(claim_next(conn)["id"])
                time.sleep(0.01)   # distinct (millisecond) start times, as real jobs have
            self.assertEqual(order, [urgent, a1, m1])    # priority, then aditya (never served), then mom
            self.assertEqual(requeue_interrupted(conn), 3)
            self.assertIn(claim_next(conn)["id"], {a1, a2, m1, urgent})


if __name__ == "__main__":
    unittest.main()
