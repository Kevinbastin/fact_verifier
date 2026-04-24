"""
Wikidata API client for structured facts.
Completely free, no API key required.
"""

import httpx
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid

from ..models.claim import Evidence, SourceType
from ..config import settings

logger = logging.getLogger(__name__)

WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"


class WikidataClient:
    """Client for Wikidata API - structured knowledge base."""
    
    HEADERS = {
        "User-Agent": "FactVerifier/1.0 (Claim Verification Tool; Python/httpx)"
    }
    
    def __init__(self, timeout: float = None):
        self.timeout = timeout or settings.api_timeout
        self.source_type = SourceType.WIKIPEDIA  # Use Wikipedia type for simplicity
    
    async def search_entities(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search for entities in Wikidata.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of entity results
        """
        params = {
            "action": "wbsearchentities",
            "search": query,
            "language": "en",
            "limit": limit,
            "format": "json",
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.HEADERS) as client:
                response = await client.get(WIKIDATA_API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                return data.get("search", [])
        except Exception as e:
            logger.error(f"Wikidata search failed: {e}")
            return []
    
    async def get_entity_claims(self, entity_id: str) -> Dict[str, Any]:
        """
        Get claims/properties for a Wikidata entity.
        
        Args:
            entity_id: Wikidata ID (e.g., Q243 for Eiffel Tower)
            
        Returns:
            Dictionary of claims
        """
        params = {
            "action": "wbgetentities",
            "ids": entity_id,
            "props": "labels|descriptions|claims",
            "languages": "en",
            "format": "json",
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout, headers=self.HEADERS) as client:
                response = await client.get(WIKIDATA_API_URL, params=params)
                response.raise_for_status()
                data = response.json()
                
                entities = data.get("entities", {})
                if entity_id in entities:
                    return entities[entity_id]
                return {}
        except Exception as e:
            logger.error(f"Wikidata entity fetch failed: {e}")
            return {}
    
    async def search_and_get_evidence(self, query: str, limit: int = 3) -> List[Evidence]:
        """
        Search Wikidata and return Evidence objects.
        """
        evidence_list = []
        
        # Search for entities
        results = await self.search_entities(query, limit=limit)
        
        for result in results[:limit]:
            entity_id = result.get("id", "")
            label = result.get("label", "")
            description = result.get("description", "")
            
            # Get detailed claims for the entity
            entity_data = await self.get_entity_claims(entity_id)
            
            # Build fact statements from claims
            facts = self._extract_facts(entity_data)
            
            if description or facts:
                snippet = description
                if facts:
                    snippet += "\n\nKey facts:\n" + "\n".join(f"• {f}" for f in facts[:5])
                
                evidence_list.append(Evidence(
                    id=f"wd_{uuid.uuid4().hex[:8]}",
                    source=self.source_type,
                    source_url=f"https://www.wikidata.org/wiki/{entity_id}",
                    title=label or query,
                    snippet=snippet,
                    full_text=snippet,
                    retrieved_at=datetime.utcnow(),
                    relevance_score=0.75,
                    metadata={
                        "entity_id": entity_id,
                        "source": "wikidata",
                    }
                ))
        
        return evidence_list
    
    def _extract_facts(self, entity_data: Dict[str, Any]) -> List[str]:
        """Extract readable facts from Wikidata claims."""
        facts = []
        claims = entity_data.get("claims", {})
        
        # Property mappings (Wikidata property ID -> readable label)
        property_labels = {
            "P31": "is a",
            "P17": "country",
            "P131": "located in",
            "P625": "coordinates",
            "P571": "inception/founded",
            "P569": "date of birth",
            "P570": "date of death",
            "P1082": "population",
            "P2044": "elevation",
            "P2048": "height",
            "P2049": "width",
            "P2046": "area",
            "P36": "capital",
            "P37": "official language",
        }
        
        for prop_id, label in property_labels.items():
            if prop_id in claims:
                claim_list = claims[prop_id]
                for claim in claim_list[:1]:  # Just first value
                    value = self._extract_claim_value(claim)
                    if value:
                        facts.append(f"{label}: {value}")
        
        return facts
    
    def _extract_claim_value(self, claim: Dict[str, Any]) -> Optional[str]:
        """Extract a readable value from a Wikidata claim."""
        try:
            mainsnak = claim.get("mainsnak", {})
            datavalue = mainsnak.get("datavalue", {})
            value_type = datavalue.get("type", "")
            value = datavalue.get("value", {})
            
            if value_type == "wikibase-entityid":
                return value.get("id", "")
            elif value_type == "string":
                return value
            elif value_type == "quantity":
                amount = value.get("amount", "")
                unit = value.get("unit", "")
                if amount:
                    # Clean up the amount
                    amount = amount.lstrip("+")
                    if unit and unit != "1":
                        # Extract unit from URL
                        unit_id = unit.split("/")[-1]
                        return f"{amount} ({unit_id})"
                    return amount
            elif value_type == "time":
                time_str = value.get("time", "")
                # Extract year from time
                if time_str:
                    import re
                    year_match = re.search(r'(\d{4})', time_str)
                    if year_match:
                        return year_match.group(1)
            elif value_type == "globecoordinate":
                lat = value.get("latitude", "")
                lon = value.get("longitude", "")
                if lat and lon:
                    return f"{lat}, {lon}"
            
            return None
        except Exception:
            return None
