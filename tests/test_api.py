from fastapi.testclient import TestClient

from finsight.api.main import create_app


def test_api_ingest_query_retrieve_delete(make_pipeline, filing_pdfs):
    pipeline = make_pipeline(ingest=False)
    with TestClient(create_app(lambda: pipeline)) as client:
        assert client.get("/health").json()["documents"] == 0
        assert client.post("/query", json={"question": "What was revenue?"}).status_code == 409

        path, filing = filing_pdfs[2]
        with path.open("rb") as handle:
            response = client.post(
                "/ingest/file",
                files={"file": (path.name, handle, "application/pdf")},
                data={"company": filing.company, "ticker": filing.ticker, "fiscal_year": "2023"},
            )
        assert response.status_code == 200, response.text
        assert response.json()["doc_id"] == "glbx-10-k-2023"
        assert [d["doc_id"] for d in client.get("/documents").json()] == ["glbx-10-k-2023"]

        answer = client.post("/query", json={"question": "What was Globex net income in 2023?"})
        assert answer.status_code == 200
        body = answer.json()
        assert "7,654" in body["answer"]
        assert body["citations"][0]["doc_id"] == "glbx-10-k-2023"

        retrieved = client.post(
            "/retrieve", json={"question": "foreign currency exchange", "retrieval_mode": "bm25"}
        ).json()
        assert "currency" in retrieved["contexts"][0]["chunk"]["text"]

        bad = client.post(
            "/ingest/file", files={"file": ("tool.exe", b"MZ")}, data={"company": "X"}
        )
        assert bad.status_code == 415
        assert client.post("/query", json={"question": "?"}).status_code == 422

        assert client.delete("/documents/glbx-10-k-2023").status_code == 200
        assert client.delete("/documents/glbx-10-k-2023").status_code == 404
