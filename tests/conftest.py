"""Общие фикстуры: изолированная БД, тестовый датасет, клиент API."""
from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

TEST_ROOT = Path(tempfile.mkdtemp(prefix="mfl_tests_"))
REPO_ROOT = Path(__file__).resolve().parents[1]

os.environ.update(
    {
        "DATABASE_URL": f"sqlite+aiosqlite:///{(TEST_ROOT / 'test.db').as_posix()}",
        "DATA_DIR": str(TEST_ROOT / "data"),
        "ARTIFACTS_DIR": str(TEST_ROOT / "artifacts"),
        "UPLOAD_DIR": str(TEST_ROOT / "uploads"),
        "AUTO_BOOTSTRAP": "false",
        "LLM_PROVIDER": "mock",
        "LLM_FALLBACK": "mock",
        "AGENT_ENGINE": "mock",
        "VECTOR_BACKEND": "numpy",
        "CACHE_BACKEND": "db",
        "WORKER_MODE": "inline",
        "JWT_SECRET_KEY": "test-secret-key-for-mfl-2026-0123456789",
        "DEBUG": "true",
        "AUTH_REQUIRED": "false",
        "LOG_LEVEL": "WARNING",
    }
)

from backend.core.config import get_settings  # noqa: E402
from backend.data.embeddings import DatasetEmbedder  # noqa: E402
from backend.data.glossary_data import glossary_entries  # noqa: E402
from backend.data.knowledge_base import generate_knowledge_cases  # noqa: E402
from backend.db import repositories as repo  # noqa: E402
from backend.db.session import dispose_db, get_session_factory, init_db  # noqa: E402
from backend.retrieval.service import retrieval_service  # noqa: E402
from backend.utils.security import get_password_hash  # noqa: E402

ADMIN = ("admin@example.com", "admin", "Admin12345", "admin")
EDITOR = ("editor@example.com", "editor", "Editor12345", "editor")
USER = ("user@example.com", "user", "User12345", "user")


def _copy_sample_data() -> None:
    settings = get_settings()
    settings.ensure_dirs()
    source = REPO_ROOT / "data" / "samples" / "churn.csv"
    target = settings.samples_dir / "churn.csv"
    shutil.copyfile(source, target)
    frame = pd.read_csv(source)
    small = (
        frame.groupby("churn", group_keys=False)
        .apply(lambda group: group.sample(n=min(400, len(group)), random_state=42))
        .reset_index(drop=True)
    )
    small.to_csv(settings.samples_dir / "churn_small.csv", index=False)


async def _seed() -> None:
    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        for email, username, password, role in (ADMIN, EDITOR, USER):
            if await repo.get_user_by_email(session, email) is None:
                await repo.create_user(
                    session,
                    email=email,
                    username=username,
                    hashed_password=get_password_hash(password),
                    role=role,
                )
        if await repo.count_glossary(session) == 0:
            entries = glossary_entries()[:40]
            await repo.upsert_glossary(session, entries)
        if await repo.count_knowledge_base(session) == 0:
            cases = generate_knowledge_cases(count=60, seed=7)
            tabular = [case for case in cases if case.get("task_type") == "tabular"]
            embedder = DatasetEmbedder(dim=128).fit(
                [case["features_json"] for case in tabular]
            )
            embedder.save()
            vectors = embedder.transform([case["features_json"] for case in tabular])
            for case, vector in zip(tabular, vectors):
                case["embedding_json"] = [round(float(value), 6) for value in vector]
            await repo.insert_knowledge_cases(session, cases)
    retrieval_service.invalidate()


@pytest.fixture(scope="session", autouse=True)
def prepared_environment():
    _copy_sample_data()
    asyncio.run(_seed())
    yield
    try:
        asyncio.run(dispose_db())
    except Exception:  # noqa: BLE001
        pass


@pytest.fixture()
async def session():
    factory = get_session_factory()
    async with factory() as db_session:
        yield db_session


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from backend.api.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_dataset() -> Path:
    return get_settings().samples_dir / "churn.csv"


@pytest.fixture(scope="session")
def small_dataset() -> Path:
    return get_settings().samples_dir / "churn_small.csv"


def _login(client, credentials) -> dict[str, str]:  # type: ignore[no-untyped-def]
    email, _, password, _ = credentials
    response = client.post("/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def admin_headers(client) -> dict[str, str]:
    return _login(client, ADMIN)


@pytest.fixture()
def editor_headers(client) -> dict[str, str]:
    return _login(client, EDITOR)


@pytest.fixture()
def user_headers(client) -> dict[str, str]:
    return _login(client, USER)
