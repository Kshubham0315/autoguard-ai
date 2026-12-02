import os
import tempfile
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Configure isolated test DB and artifacts dir before importing app
_tmp_dir = tempfile.mkdtemp(prefix="autoguard_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_tmp_dir, 'test.db')}"
os.environ["ARTIFACTS_DIR"] = os.path.join(_tmp_dir, "artifacts")
os.environ["MLFLOW_TRACKING_URI"] = f"file:///{os.path.join(_tmp_dir, 'mlruns').replace(os.sep, '/')}"
os.environ["LLM_PROVIDER"] = "deterministic"

from app.db.base import Base  # noqa: E402
from app.db.init_db import init_db  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402


engine = create_engine(os.environ["DATABASE_URL"], connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        init_db(db)
    finally:
        db.close()
    yield


@pytest.fixture()
def db_session():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def client(db_session):
    def _override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
