import uuid

import pytest
from fastapi.testclient import TestClient

from backend import app as backend_app


@pytest.fixture(scope="module")
def client():
    # In-process: no server on port 8000. Exceptions become 500 responses so tests can assert on them.
    return TestClient(backend_app.app, raise_server_exceptions=False)


@pytest.fixture
def fresh_sid():
    return {"X-Session": f"test-{uuid.uuid4().hex}"}
