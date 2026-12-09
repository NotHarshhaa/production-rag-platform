"""Integration tests for feedback, eval reports, and tag filtering."""

import io


def test_feedback_submit_list_and_export(client):
    res = client.post(
        "/feedback",
        json={
            "question": "How does deployment work?",
            "answer": "It runs pytest and ruff in CI.",
            "rating": "up",
            "comment": "Accurate and concise",
        },
    )
    assert res.status_code == 201
    created = res.json()
    assert created["rating"] == "up"
    assert created["tenant_id"] == "public"

    listed = client.get("/feedback")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    exported = client.get("/feedback/export")
    assert exported.status_code == 200
    assert "How does deployment work?" in exported.text


def test_eval_reports_endpoint(client):
    res = client.get("/evals/reports")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_document_tags_upload_and_query_filter(client):
    up1 = client.post(
        "/documents/upload?auto_index=true&tags=team:eng,env:prod",
        files={"file": ("eng.txt", io.BytesIO(b"Kubernetes HPA scales API pods."), "text/plain")},
    )
    assert up1.status_code == 201
    assert up1.json()["tags"] == {"team": "eng", "env": "prod"}

    up2 = client.post(
        "/documents/upload?auto_index=true&tags=team:sales",
        files={
            "file": ("sales.txt", io.BytesIO(b"Kubernetes pricing tier details."), "text/plain")
        },
    )
    assert up2.status_code == 201

    res = client.post(
        "/query",
        json={
            "question": "What does Kubernetes do?",
            "tags": {"team": "eng"},
        },
    )
    assert res.status_code == 200
    cited_names = {c["document_name"] for c in res.json()["citations"]}
    assert "eng.txt" in cited_names
    assert "sales.txt" not in cited_names
