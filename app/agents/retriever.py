"""
Evidence Retriever Agent - fetches evidence from FREE open-source APIs only.
No API keys required!
"""

import asyncio
from typing import List, Dict, Any
from dataclasses import dataclass

from .base import BaseAgent
from ..models.claim import Claim, AtomicFact, Evidence
from ..clients.wikipedia import WikipediaClient
from ..clients.wikidata import WikidataClient
from ..clients.duckduckgo import DuckDuckGoClient
from ..clients.knowledge_base import KnowledgeBaseClient


@dataclass
class RetrievalResult:
    """Result of evidence retrieval."""
    claim: Claim
    evidence: List[Evidence]
    sources_queried: List[str]
    errors: List[str]


class EvidenceRetrieverAgent(BaseAgent[Claim, RetrievalResult]):
    """
    Agent that retrieves evidence from multiple FREE external sources.
    
    All sources are free and require NO API keys:
    - Wikipedia (article content)
    - Wikidata (structured facts)
    - DuckDuckGo (instant answers)
    - Built-in Knowledge Base (common facts)
    """
    
    def __init__(self):
        super().__init__(
            name="EvidenceRetriever",
            description="Retrieves evidence from free open-source APIs"
        )
        
        # Initialize FREE clients only
        self.wikipedia = WikipediaClient()
        self.wikidata = WikidataClient()
        self.duckduckgo = DuckDuckGoClient()
        self.knowledge_base = KnowledgeBaseClient()
    
    async def process(self, claim: Claim) -> RetrievalResult:
        """
        Retrieve evidence for a claim from all free sources.
        
        Args:
            claim: The claim with atomic facts
            
        Returns:
            RetrievalResult with all evidence
        """
        all_evidence = []
        sources_queried = []
        errors = []
        
        # Build search queries from atomic facts
        queries = self._build_queries(claim)
        
        # Query all FREE sources in parallel
        tasks = [
            self._query_wikipedia(queries),
            self._query_wikidata(queries),
            self._query_duckduckgo(queries),
            self._query_knowledge_base(queries),
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        source_names = ["wikipedia", "wikidata", "duckduckgo", "knowledge_base"]
        
        for source_name, result in zip(source_names, results):
            if isinstance(result, Exception):
                errors.append(f"{source_name}: {str(result)}")
                self.logger.warning(f"Error from {source_name}: {result}")
            elif result:
                all_evidence.extend(result)
                sources_queried.append(source_name)
        
        # Log result
        self.logger.info(f"Retrieved {len(all_evidence)} pieces of evidence from {len(sources_queried)} sources")
        
        if not all_evidence:
            self.logger.warning("No evidence retrieved from any source")
        
        return RetrievalResult(
            claim=claim,
            evidence=all_evidence,
            sources_queried=sources_queried,
            errors=errors,
        )
    
    def _build_queries(self, claim: Claim) -> List[str]:
        """Build search queries from claim and atomic facts."""
        queries = []
        
        # Add entities first (most specific)
        for fact in claim.atomic_facts:
            for entity in fact.entities[:3]:
                if entity not in queries:
                    queries.append(entity)
        
        # Add keyword combinations
        for fact in claim.atomic_facts:
            if fact.keywords:
                keyword_query = " ".join(fact.keywords[:3])
                if keyword_query not in queries:
                    queries.append(keyword_query)
        
        # Add claim text if short enough
        if len(claim.text) <= 80 and claim.text not in queries:
            queries.append(claim.text)
        
        return queries[:5]  # Limit total queries
    
    async def _query_wikipedia(self, queries: List[str]) -> List[Evidence]:
        """Query Wikipedia for each search term."""
        all_evidence = []
        
        for query in queries[:2]:  # Limit queries
            try:
                evidence = await self.wikipedia.search_and_get_evidence(query, limit=2)
                all_evidence.extend(evidence)
            except Exception as e:
                self.logger.debug(f"Wikipedia query failed for '{query}': {e}")
        
        # Deduplicate by title
        seen_titles = set()
        unique_evidence = []
        for e in all_evidence:
            if e.title not in seen_titles:
                seen_titles.add(e.title)
                unique_evidence.append(e)
        
        return unique_evidence[:4]
    
    async def _query_wikidata(self, queries: List[str]) -> List[Evidence]:
        """Query Wikidata for structured facts."""
        all_evidence = []
        
        for query in queries[:2]:
            try:
                evidence = await self.wikidata.search_and_get_evidence(query, limit=2)
                all_evidence.extend(evidence)
            except Exception as e:
                self.logger.debug(f"Wikidata query failed for '{query}': {e}")
        
        return all_evidence[:3]
    
    async def _query_duckduckgo(self, queries: List[str]) -> List[Evidence]:
        """Query DuckDuckGo for instant answers."""
        all_evidence = []
        
        for query in queries[:2]:
            try:
                evidence = await self.duckduckgo.search_and_get_evidence(query, limit=2)
                all_evidence.extend(evidence)
            except Exception as e:
                self.logger.debug(f"DuckDuckGo query failed for '{query}': {e}")
        
        # Deduplicate
        seen_titles = set()
        unique_evidence = []
        for e in all_evidence:
            if e.title not in seen_titles:
                seen_titles.add(e.title)
                unique_evidence.append(e)
        
        return unique_evidence[:3]
    
    async def _query_knowledge_base(self, queries: List[str]) -> List[Evidence]:
        """Query built-in knowledge base."""
        all_evidence = []
        
        for query in queries:
            try:
                evidence = await self.knowledge_base.search_and_get_evidence(query, limit=2)
                all_evidence.extend(evidence)
            except Exception as e:
                self.logger.debug(f"Knowledge base query failed: {e}")
        
        return all_evidence[:3]
