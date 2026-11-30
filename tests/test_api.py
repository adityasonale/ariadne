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
