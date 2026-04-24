"""
DuckDuckGo Instant Answer API client.
Free, no API key required, works as a fallback when other APIs fail.
"""

import httpx
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid
import re

from ..models.claim import Evidence, SourceType
from ..config import settings

logger = logging.getLogger(__name__)

DUCKDUCKGO_API_URL = "https://api.duckduckgo.com/"


class DuckDuckGoClient:
    """Client for DuckDuckGo Instant Answer API."""
    
    HEADERS = {
        "User-Agent": "FactVerifier/1.0 (Claim Verification Tool)"
    }
    
    def __init__(self, timeout: float = None):
        self.timeout = timeout or settings.api_timeout
        self.source_type = SourceType.WIKIPEDIA  # DuckDuckGo pulls from Wikipedia
    
    async def instant_answer(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Get instant answer from DuckDuckGo.
        
        Args:
            query: Search query
            
        Returns:
            Dictionary with answer data or None
        """
        params = {
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1,
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.HEADERS) as client:
                response = await client.get(DUCKDUCKGO_API_URL, params=params)
                response.raise_for_status()
                return response.json()
        except Exception as e:
            logger.error(f"DuckDuckGo API failed: {e}")
            return None
    
    async def search_and_get_evidence(self, query: str, limit: int = 3) -> List[Evidence]:
        """
        Get evidence from DuckDuckGo instant answers.
        
        Args:
            query: Search query
            limit: Maximum evidence pieces
            
        Returns:
            List of Evidence objects
        """
        evidence_list = []
        
        data = await self.instant_answer(query)
        if not data:
            return evidence_list
        
        # Abstract (main answer)
        abstract = data.get("Abstract", "")
        abstract_url = data.get("AbstractURL", "")
        abstract_source = data.get("AbstractSource", "")
        
        if abstract:
            evidence_list.append(Evidence(
                id=f"ddg_{uuid.uuid4().hex[:8]}",
                source=self.source_type,
                source_url=abstract_url or None,
                title=data.get("Heading", query),
                snippet=abstract,
                full_text=abstract,
                retrieved_at=datetime.utcnow(),
                relevance_score=0.7,
                metadata={
                    "source": abstract_source,
                    "type": "abstract",
                }
            ))
        
        # Related topics
        related = data.get("RelatedTopics", [])
        for topic in related[:limit-1]:
            if isinstance(topic, dict) and topic.get("Text"):
                text = topic.get("Text", "")
                first_url = topic.get("FirstURL", "")
                
                evidence_list.append(Evidence(
                    id=f"ddg_{uuid.uuid4().hex[:8]}",
                    source=self.source_type,
                    source_url=first_url or None,
                    title=text[:50] + "..." if len(text) > 50 else text,
                    snippet=text,
                    full_text=text,
                    retrieved_at=datetime.utcnow(),
                    relevance_score=0.5,
                    metadata={
                        "type": "related_topic",
                    }
                ))
        
        # Infobox facts
        infobox = data.get("Infobox", {})
        if infobox and infobox.get("content"):
            facts = []
            for item in infobox.get("content", [])[:5]:
                label = item.get("label", "")
                value = item.get("value", "")
                if label and value:
                    facts.append(f"{label}: {value}")
            
            if facts:
                evidence_list.append(Evidence(
                    id=f"ddg_{uuid.uuid4().hex[:8]}",
                    source=self.source_type,
                    source_url=abstract_url or None,
                    title=f"Facts about {data.get('Heading', query)}",
                    snippet="\n".join(facts),
                    full_text="\n".join(facts),
                    retrieved_at=datetime.utcnow(),
                    relevance_score=0.8,
                    metadata={
                        "type": "infobox",
                    }
                ))
        
        return evidence_list[:limit]
