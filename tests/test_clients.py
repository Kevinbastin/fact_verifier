"""
Unit tests for API clients.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx

from app.clients.wikipedia import WikipediaClient
from app.clients.wolfram_alpha import WolframAlphaClient
from app.clients.fact_check import FactCheckClient
from app.models.claim import SourceType


@pytest.fixture
def wikipedia_client():
    return WikipediaClient()


@pytest.fixture
def wolfram_client():
    return WolframAlphaClient(app_id="test_app_id")


@pytest.fixture
def fact_check_client():
    return FactCheckClient()


class TestWikipediaClient:
    """Tests for Wikipedia API client."""
    
    @pytest.mark.asyncio
    async def test_search_returns_results(self, wikipedia_client):
        """Test that search returns expected structure."""
        mock_response = {
            "query": {
                "search": [
                    {"title": "Eiffel Tower", "snippet": "...tower in Paris..."},
                    {"title": "Paris", "snippet": "...capital of France..."},
                ]
            }
        }
        
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            
            results = await wikipedia_client.search("Eiffel Tower")
            
            assert len(results) == 2
            assert results[0]["title"] == "Eiffel Tower"
    
    @pytest.mark.asyncio
    async def test_search_handles_empty_results(self, wikipedia_client):
        """Test handling of empty search results."""
        mock_response = {"query": {"search": []}}
        
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            
            results = await wikipedia_client.search("nonexistent query xyz")
            
            assert results == []
    
    @pytest.mark.asyncio
    async def test_search_handles_network_error(self, wikipedia_client):
        """Test graceful handling of network errors."""
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.ConnectError("Network error")
            
            results = await wikipedia_client.search("test")
            
            assert results == []
    
    @pytest.mark.asyncio
    async def test_get_summary_returns_extract(self, wikipedia_client):
        """Test summary extraction."""
        mock_response = {
            "query": {
                "pages": {
                    "12345": {
                        "title": "Eiffel Tower",
                        "extract": "The Eiffel Tower is a wrought-iron lattice tower...",
                        "fullurl": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                    }
                }
            }
        }
        
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            
            summary = await wikipedia_client.get_summary("Eiffel Tower")
            
            assert summary is not None
            assert summary["title"] == "Eiffel Tower"
            assert "wrought-iron" in summary["extract"]


class TestWolframAlphaClient:
    """Tests for WolframAlpha API client."""
    
    def test_client_not_available_without_key(self):
        """Test that client reports unavailable without API key."""
        client = WolframAlphaClient(app_id=None)
        assert client.is_available is False
    
    def test_client_available_with_key(self, wolfram_client):
        """Test that client is available with API key."""
        assert wolfram_client.is_available is True
    
    @pytest.mark.asyncio
    async def test_query_short_answer(self, wolfram_client):
        """Test short answer query."""
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.text = "330 meters"
            mock_get.return_value = mock_resp
            
            answer = await wolfram_client.query_short_answer("How tall is the Eiffel Tower?")
            
            assert answer == "330 meters"
    
    @pytest.mark.asyncio
    async def test_no_answer_available(self, wolfram_client):
        """Test handling when no answer is available."""
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 501  # No short answer available
            mock_get.return_value = mock_resp
            
            answer = await wolfram_client.query_short_answer("Ambiguous query")
            
            assert answer is None


class TestFactCheckClient:
    """Tests for Google Fact Check API client."""
    
    @pytest.mark.asyncio
    async def test_search_existing_fact_checks(self, fact_check_client):
        """Test searching for existing fact-checks."""
        mock_response = {
            "claims": [
                {
                    "text": "The moon landing was faked",
                    "claimant": "Unknown",
                    "claimReview": [
                        {
                            "publisher": {"name": "Snopes"},
                            "textualRating": "False",
                            "url": "https://snopes.com/moon-landing",
                        }
                    ]
                }
            ]
        }
        
        with patch.object(httpx.AsyncClient, 'get', new_callable=AsyncMock) as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            
            evidence = await fact_check_client.search_and_get_evidence("moon landing fake")
            
            assert len(evidence) == 1
            assert evidence[0].source == SourceType.FACT_CHECK
            assert "Snopes" in evidence[0].title
