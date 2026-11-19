"""HTTP API: здоровье, аутентификация, прогноз, задачи, HITL, админка."""
from __future__ import annotations

import time



def test_health_endpoints(client) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["checks"]["database"] == "ok"
    assert payload["checks"]["knowledge_base"] > 0
    root = client.get("/")
    assert root.status_code == 200 and root.json()["docs"] == "/docs"


def test_auth_flow(client) -> None:
    bad = client.post("/auth/login", json={"email": "admin@example.com", "password": "wrong"})
    assert bad.status_code == 401
    me = client.get("/auth/me")
    assert me.status_code == 401
    token = client.post(
        "/auth/login", json={"email": "admin@example.com", "password": "Admin12345"}
    )
    assert token.status_code == 200
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    profile = client.get("/auth/me", headers=headers)
    assert profile.status_code == 200
    assert profile.json()["role"] == "admin"

    weak = client.post(
        "/auth/register",
        json={"email": "new@example.com", "username": "newuser", "password": "weak"},
    )
    assert weak.status_code == 422
    created = client.post(
        "/auth/register",
        json={"email": "new@example.com", "username": "newuser", "password": "Strong1234"},
    )
    assert created.status_code == 201
    duplicate = client.post(
        "/auth/register",
        json={"email": "new@example.com", "username": "newuser", "password": "Strong1234"},
    )
    assert duplicate.status_code == 409


def test_predict_and_documents(client, small_dataset) -> None:
    started = time.time()
    response = client.post(
        "/predict",
        json={
            "dataset_path": str(small_dataset),
            "target_column": "churn",
            "eval_mode": "baseline",
            "allow_hitl": False,
            "force": True,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["state"]["model_type"]
    assert body["state"]["metrics"]["f1"] > 0
    assert body["reasoning_log"]
    task_id = body["task_id"]

    cached = client.post(
        "/predict",
        json={
            "dataset_path": str(small_dataset),
            "target_column": "churn",
            "eval_mode": "baseline",
            "allow_hitl": False,
        },
    )
    assert cached.status_code == 200
    assert cached.json()["cached"] is True
    assert cached.json()["task_id"] != task_id

    detail = client.get(f"/tasks/{task_id}")
    assert detail.status_code == 200
    assert detail.json()["status"] == "completed"
    report = client.get(f"/tasks/{task_id}/report")
    assert report.status_code == 200
    assert report.json()["report"]["selected_model"]
    reasoning = client.get(f"/tasks/{task_id}/reasoning")
    assert reasoning.status_code == 200
    assert reasoning.json()["count"] >= 1
    listing = client.get("/tasks")
    assert listing.status_code == 200
    assert listing.json()["total"] >= 1
    assert client.get("/tasks/task_missing").status_code == 404
    assert time.time() - started < 180


def test_predict_validation(client, small_dataset) -> None:
    bad_mode = client.post(
        "/predict",
        json={"dataset_path": str(small_dataset), "eval_mode": "unknown"},
    )
    assert bad_mode.status_code == 422
    outside = client.post(
        "/predict",
        json={"dataset_path": "C:/Windows/win.ini", "eval_mode": "baseline"},
    )
    assert outside.status_code == 422


def test_predict_async_mode(client, small_dataset) -> None:
    response = client.post(
        "/predict",
        json={
            "dataset_path": str(small_dataset),
            "target_column": "churn",
            "eval_mode": "baseline",
            "allow_hitl": False,
            "async_mode": True,
            "force": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["queued"] is True
    task_id = body["task_id"]
    for _ in range(120):
        detail = client.get(f"/tasks/{task_id}").json()
        if detail["status"] in {"completed", "failed"}:
            break
        time.sleep(0.5)
    assert detail["status"] in {"completed", "failed"}


def test_batch_and_ensemble(client, small_dataset) -> None:
    prediction = client.post(
        "/predict",
        json={
            "dataset_path": str(small_dataset),
            "target_column": "churn",
            "eval_mode": "baseline",
            "allow_hitl": False,
        },
    )
    assert prediction.status_code == 200
    report = prediction.json()["report"]
    model_path = report["model_path"]
    import pandas as pd

    frame = pd.read_csv(small_dataset).drop(columns=["churn"]).head(3)
    batch = client.post(
        "/predict/batch",
        json={"model_path": model_path, "records": frame.to_dict(orient="records")},
    )
    assert batch.status_code == 200, batch.text
    assert batch.json()["count"] == 3

    missing = client.post("/predict/batch", json={"model_path": model_path})
    assert missing.status_code == 422
    forbidden_path = client.post(
        "/predict/batch",
        json={"model_path": "C:/Windows/win.ini", "records": [{}]},
    )
    assert forbidden_path.status_code == 400

    ensemble = client.post(
        "/predict/ensemble",
        json={
            "dataset_path": str(small_dataset),
            "target_column": "churn",
            "tools": ["fit_logistic_regression", "fit_random_forest"],
        },
    )
    assert ensemble.status_code == 200, ensemble.text
    assert ensemble.json()["winner"]


def test_hitl_and_admin(client, admin_headers, editor_headers, user_headers) -> None:
    pending = client.get("/hitl/pending")
    assert pending.status_code == 200
    active = client.get("/hitl/active-learning")
    assert active.status_code == 200
    feedback = client.get("/hitl/feedback")
    assert feedback.status_code == 200
    assert client.post(
        "/hitl/active-learning/missing/confirm",
        json={"corrected_label": "1"},
        headers=editor_headers,
    ).status_code == 404
    assert client.post(
        "/hitl/active-learning/missing/reject",
        json={},
        headers=editor_headers,
    ).status_code == 404

    assert client.get("/admin/stats", headers=user_headers).status_code == 403
    stats = client.get("/admin/stats", headers=admin_headers)
    assert stats.status_code == 200
    payload = stats.json()
    assert payload["users"] >= 4
    assert payload["knowledge_base"] > 0
    assert payload["glossary"] > 0
    assert client.get("/admin/cache", headers=admin_headers).status_code == 200
    assert client.get("/admin/kb", headers=admin_headers).status_code == 200
    assert client.get("/admin/glossary", headers=admin_headers).status_code == 200
    assert client.post("/admin/kb/reindex", headers=admin_headers).status_code == 200
    added = client.post(
        "/admin/glossary",
        json=[{"term": "Тестовый термин", "definition": "Определение для теста", "category": "Тест"}],
        headers=admin_headers,
    )
    assert added.status_code == 200
    health = client.get("/admin/llm/health", headers=admin_headers)
    assert health.status_code == 200
    removed = client.delete("/admin/cache", headers=admin_headers)
    assert removed.status_code == 200
    assert removed.json()["removed"] >= 0


def test_datasets_listing_and_upload(client, admin_headers) -> None:
    listing = client.get("/datasets")
    assert listing.status_code == 200
    names = {item["name"] for item in listing.json()["items"]}
    assert "churn.csv" in names
    source = next(item for item in listing.json()["items"] if item["name"] == "churn.csv")
    assert source["path"].startswith("samples/")

    assert client.post("/datasets/upload", files={"file": ("x.csv", b"a\n1\n", "text/csv")}).status_code == 401
    uploaded = client.post(
        "/datasets/upload",
        files={"file": ("api_upload.csv", b"a,b\n1,2\n", "text/csv")},
        headers=admin_headers,
    )
    assert uploaded.status_code == 201, uploaded.text
    assert "uploads" in uploaded.json()["path"]
    assert uploaded.json()["size_bytes"] == 8
    repeated = client.post(
        "/datasets/upload",
        files={"file": ("api_upload.csv", b"a,b\n1,2\n", "text/csv")},
        headers=admin_headers,
    )
    assert repeated.status_code == 201
    assert repeated.json()["name"] != "api_upload.csv"

    bad = client.post(
        "/datasets/upload",
        files={"file": ("script.exe", b"x", "application/octet-stream")},
        headers=admin_headers,
    )
    assert bad.status_code == 422
    no_name = client.post(
        "/datasets/upload",
        files={"file": ("", b"x", "text/csv")},
        headers=admin_headers,
    )
    assert no_name.status_code == 422


def test_eval_endpoints(client) -> None:
    modes = client.get("/eval/modes")
    assert modes.status_code == 200
    assert len(modes.json()["modes"]) == 8
    results = client.get("/eval/results")
    assert results.status_code == 200
    jobs = client.get("/eval/jobs")
    assert jobs.status_code == 200
    assert client.get("/eval/jobs/job_missing").status_code == 404
    bad = client.post("/eval/run", json={"modes": ["unknown"]})
    assert bad.status_code == 422
