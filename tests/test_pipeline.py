"""
Integration tests for the verification pipeline.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.claim import ClaimRequest
from app.models.report import Verdict


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health check endpoint."""
    
    def test_health_check(self, client):
        """Test that health check returns 200."""
        response = client.get("/api/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "sources_available" in data


class TestSourcesEndpoint:
    """Tests for sources listing endpoint."""
    
    def test_list_sources(self, client):
        """Test that sources endpoint returns available sources."""
        response = client.get("/api/sources")
        
        assert response.status_code == 200
        data = response.json()
        assert "sources" in data
        assert len(data["sources"]) >= 5  # Should have all 5 sources


class TestVerifyEndpoint:
    """Tests for claim verification endpoint."""
    
    def test_verify_returns_report(self, client):
        """Test that verify endpoint returns a report structure."""
        response = client.post(
            "/api/verify",
            json={"claim": "The Eiffel Tower is in Paris, France"}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Check required fields
        assert "verdict" in data
        assert "truth_score" in data
        assert "confidence" in data
        assert "original_claim" in data
        assert "evidence" in data
        assert "reasoning_steps" in data
    
    def test_verify_rejects_empty_claim(self, client):
        """Test that empty claims are rejected."""
        response = client.post(
            "/api/verify",
            json={"claim": ""}
        )
        
        # Should get validation error
        assert response.status_code == 422
    
    def test_verify_rejects_short_claim(self, client):
        """Test that very short claims are rejected."""
        response = client.post(
            "/api/verify",
            json={"claim": "Hi"}
        )
        
        assert response.status_code == 422
    
    def test_verify_returns_valid_verdict(self, client):
        """Test that verdict is a valid enum value."""
        response = client.post(
            "/api/verify",
            json={"claim": "The sky appears blue during the day"}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        valid_verdicts = [v.value for v in Verdict]
        assert data["verdict"] in valid_verdicts
    
    def test_verify_truth_score_in_range(self, client):
        """Test that truth score is between 0 and 100."""
        response = client.post(
            "/api/verify",
            json={"claim": "Water freezes at 0 degrees Celsius"}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert 0 <= data["truth_score"] <= 100
        assert 0.0 <= data["confidence"] <= 1.0


class TestHomeEndpoint:
    """Tests for home page."""
    
    def test_home_returns_html(self, client):
        """Test that home page returns HTML."""
        response = client.get("/")
        
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
