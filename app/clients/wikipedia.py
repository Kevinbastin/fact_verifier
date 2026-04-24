"""
Wikipedia API client for retrieving article summaries and content.
Uses the free MediaWiki API - no API key required.
"""

import httpx
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid

from ..models.claim import Evidence, SourceType
from ..config import settings

logger = logging.getLogger(__name__)

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"


class WikipediaClient:
    """Client for Wikipedia API to retrieve article content as evidence."""
    
    # Wikipedia requires a proper User-Agent header
    HEADERS = {
        "User-Agent": "FactVerifier/1.0 (https://github.com/fact-verifier; contact@example.com) Python/httpx"
    }
    
    def __init__(self, timeout: float = None):
        self.timeout = timeout or settings.api_timeout
        self.source_type = SourceType.WIKIPEDIA
    
    async def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search Wikipedia for articles matching the query.
        
        Args:
            query: Search query string
            limit: Maximum number of results
            
        Returns:
            List of search result dictionaries
        """
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
            "utf8": 1,
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.HEADERS) as client:
                response = await client.get(WIKIPEDIA_API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                return data.get("query", {}).get("search", [])
        except Exception as e:
            logger.error(f"Wikipedia search failed: {e}")
            return []
    
    async def get_summary(self, title: str) -> Optional[Dict[str, Any]]:
        """
        Get the summary/extract for a Wikipedia article.
        
        Args:
            title: Article title
            
        Returns:
            Dictionary with article summary and metadata
        """
        params = {
            "action": "query",
            "titles": title,
            "prop": "extracts|info",
            "exintro": True,
            "explaintext": True,
            "inprop": "url",
            "format": "json",
            "utf8": 1,
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.HEADERS) as client:
                response = await client.get(WIKIPEDIA_API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                
                pages = data.get("query", {}).get("pages", {})
                for page_id, page_data in pages.items():
                    if page_id != "-1":  # -1 means page not found
                        return {
                            "title": page_data.get("title", title),
                            "extract": page_data.get("extract", ""),
                            "url": page_data.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
                            "page_id": page_id,
                        }
                return None
        except Exception as e:
            logger.error(f"Wikipedia summary fetch failed for '{title}': {e}")
            return None
    
    async def search_and_get_evidence(self, query: str, limit: int = 3) -> List[Evidence]:
        """
        Search Wikipedia and return Evidence objects.
        
        Args:
            query: Search query
            limit: Maximum number of evidence pieces
            
        Returns:
            List of Evidence objects
        """
        evidence_list = []
        search_results = await self.search(query, limit=limit)
        
        for result in search_results:
            title = result.get("title", "")
            summary = await self.get_summary(title)
            
            if summary and summary.get("extract"):
                # Truncate long extracts
                snippet = summary["extract"]
                if len(snippet) > 1000:
                    snippet = snippet[:1000] + "..."
                
                evidence = Evidence(
                    id=f"wiki_{uuid.uuid4().hex[:8]}",
                    source=self.source_type,
                    source_url=summary.get("url"),
                    title=summary.get("title", title),
                    snippet=snippet,
                    full_text=summary.get("extract"),
                    retrieved_at=datetime.utcnow(),
                    relevance_score=0.0,  # Will be calculated later
                    metadata={
                        "page_id": summary.get("page_id"),
                        "search_snippet": result.get("snippet", ""),
                    }
                )
                evidence_list.append(evidence)
        
        return evidence_list
