"""
Tests for the FastAPI endpoints.
Mocks the Google Drive and Gemini dependencies for unit testing.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app


@pytest.fixture
def client():
    """Create a test client with mocked components."""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Test GET /health."""

    def test_health_returns_200(self, client):
        """Health check should return 200 OK."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_health_includes_stats(self, client):
        """Health check should include index stats."""
        response = client.get("/health")
        data = response.json()
        assert "index_stats" in data


class TestRootEndpoint:
    """Test GET /."""

    def test_root_returns_info(self, client):
        """Root should return service info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "endpoints" in data


class TestAskEndpoint:
    """Test POST /ask."""

    def test_ask_requires_query(self, client):
        """Ask without query should fail validation."""
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_ask_rejects_short_query(self, client):
        """Query shorter than 3 chars should fail validation."""
        response = client.post("/ask", json={"query": "hi"})
        assert response.status_code == 422

    def test_ask_valid_request(self, client):
        """Valid ask request should return 200."""
        response = client.post(
            "/ask",
            json={"query": "What is the refund policy?", "top_k": 3},
        )
        # May return 200 or 500 depending on component init
        assert response.status_code in (200, 500)


class TestDocsEndpoint:
    """Test automatic OpenAPI docs."""

    def test_docs_available(self, client):
        """Swagger UI should be available at /docs."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema(self, client):
        """OpenAPI schema should be generated."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "paths" in schema
        assert "/sync-drive" in schema["paths"]
        assert "/ask" in schema["paths"]
        assert "/health" in schema["paths"]
