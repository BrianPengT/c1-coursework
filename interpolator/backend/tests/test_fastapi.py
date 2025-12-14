import pytest
from fastapi.testclient import TestClient
import sys
import shutil
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main import app

@pytest.fixture(scope="session")
def client():
    """Create a ``TestClient`` for exercising the FastAPI app.

    Returns
    -------
    fastapi.testclient.TestClient
        Client configured with a fresh upload directory.
    """
    UPLOAD_DIR = "uploaded_data"
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
    os.makedirs(UPLOAD_DIR)

    global app
    yield TestClient(app)

    shutil.rmtree(UPLOAD_DIR)

def test_health_check(client):
    """Verify that ``GET /health`` responds with expected status fields.

    Parameters
    ----------
    client : fastapi.testclient.TestClient
        Test client fixture configured for the application.
    """
    response = client.get("/health")
    print(response)
    print(response.json())
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] == False
    assert data["data_path"] is None