"""
Claim Decomposer Agent - breaks down complex claims into atomic facts.
Uses LLM for smarter decomposition when available.
"""

import uuid
from typing import List
import re

from .base import BaseAgent
from ..models.claim import Claim, AtomicFact
from ..utils.text import (
    extract_keywords,
    extract_entities,
    has_numeric_content,
    has_temporal_content,
    split_into_sentences,
)
from ..config import settings


class ClaimDecomposerAgent(BaseAgent[str, Claim]):
    """
    Agent that decomposes complex claims into atomic factual statements.
    Uses LLM for smarter decomposition when USE_LLM=true.
    """
    
    def __init__(self):
        super().__init__(
            name="ClaimDecomposer",
            description="Decomposes complex claims into atomic factual statements"
        )
        
        # Initialize LLM client based on provider
        self.llm_client = None
        if settings.use_llm:
            if settings.llm_provider == "ollama":
                from ..clients.ollama import OllamaClient
                self.llm_client = OllamaClient()
                self.logger.info(f"LLM-powered decomposition enabled via Ollama ({settings.ollama_model})")
            elif settings.llm_provider == "google" and settings.google_api_key:
                from ..clients.google_ai import GoogleAIClient
                self.llm_client = GoogleAIClient()
                self.logger.info("LLM-powered decomposition enabled via Google AI")
            elif settings.llm_provider == "openai" and settings.openai_api_key:
                from ..clients.openai_client import OpenAIClient
                self.llm_client = OpenAIClient()
                self.logger.info("LLM-powered decomposition enabled via OpenAI")
            elif settings.groq_api_key:
                from ..clients.groq import GroqClient
                self.llm_client = GroqClient()
                self.logger.info("LLM-powered decomposition enabled via Groq")
    
    async def process(self, claim_text: str) -> Claim:
        """
        Decompose a claim into atomic facts.
        """
        claim_id = f"claim_{uuid.uuid4().hex[:8]}"
        
        # Create the claim object
        claim = Claim(
            id=claim_id,
            text=claim_text,
        )
        
        # Decompose into atomic facts
        if self.llm_client and len(claim_text) > 30:
            # Use LLM for complex claims
            atomic_facts = await self._decompose_with_llm(claim_text, claim_id)
        else:
            # Use rule-based decomposition
            atomic_facts = self._decompose_claim(claim_text, claim_id)
        
        claim.atomic_facts = atomic_facts
        return claim
    
    async def _decompose_with_llm(self, text: str, claim_id: str) -> List[AtomicFact]:
        """Use LLM to decompose complex claims."""
        try:
            facts_text = await self.llm_client.decompose_claim(text)
            
            atomic_facts = []
            for i, fact_text in enumerate(facts_text):
                fact_text = fact_text.strip()
                if len(fact_text) < 5:
                    continue
                
                entities = extract_entities(fact_text)
                keywords = extract_keywords(fact_text)
                all_keywords = list(set(keywords + [e.lower() for e in entities]))
                
                atomic_facts.append(AtomicFact(
                    id=f"{claim_id}_fact_{i}",
                    statement=fact_text,
                    entities=entities,
                    keywords=all_keywords[:10],
                    has_numeric=has_numeric_content(fact_text),
                    has_temporal=has_temporal_content(fact_text),
                    original_claim_portion=fact_text,
                ))
            
            if atomic_facts:
                self.logger.info(f"LLM decomposed claim into {len(atomic_facts)} facts")
                return atomic_facts
            
        except Exception as e:
            self.logger.warning(f"LLM decomposition failed: {e}")
        
        # Fallback to rule-based
        return self._decompose_claim(text, claim_id)
    
    def _decompose_claim(self, text: str, claim_id: str) -> List[AtomicFact]:
        """Break claim into atomic facts using rules."""
        atomic_facts = []
        
        # Split by sentence
        sentences = split_into_sentences(text)
        
        for i, sentence in enumerate(sentences):
            # Further split by conjunctions
            sub_claims = self._split_by_conjunction(sentence)
            
            for j, sub_claim in enumerate(sub_claims):
                sub_claim = sub_claim.strip()
                if len(sub_claim) < 5:
                    continue
                
                fact_id = f"{claim_id}_fact_{i}_{j}"
                
                entities = extract_entities(text)
                keywords = extract_keywords(sub_claim)
                all_keywords = list(set(keywords + [e.lower() for e in entities]))
                
                atomic_fact = AtomicFact(
                    id=fact_id,
                    statement=sub_claim,
                    entities=entities,
                    keywords=all_keywords[:10],
                    has_numeric=has_numeric_content(sub_claim),
                    has_temporal=has_temporal_content(sub_claim),
                    original_claim_portion=sub_claim,
                )
                
                atomic_facts.append(atomic_fact)
        
        # If no decomposition, treat entire claim as one fact
        if not atomic_facts:
            entities = extract_entities(text)
            keywords = extract_keywords(text)
            all_keywords = list(set(keywords + [e.lower() for e in entities]))
            
            atomic_facts.append(AtomicFact(
                id=f"{claim_id}_fact_0_0",
                statement=text,
                entities=entities,
                keywords=all_keywords[:10],
                has_numeric=has_numeric_content(text),
                has_temporal=has_temporal_content(text),
                original_claim_portion=text,
            ))
        
        return atomic_facts
    
    def _split_by_conjunction(self, text: str) -> List[str]:
        """Split text by conjunctions."""
        conjunction_pattern = r'\s+(?:and|but|also|while|whereas|however|although)\s+'
        
        if len(text) < 30:
            return [text]
        
        parts = re.split(conjunction_pattern, text, flags=re.IGNORECASE)
        return [p.strip() for p in parts if len(p.strip()) > 10]
