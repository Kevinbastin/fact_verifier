"""
Groq API client for LLM-powered reasoning.
FREE tier available - get your key at https://console.groq.com
Very fast inference!
"""

import httpx
import logging
from typing import Optional, Dict, Any

from ..config import settings

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    """Client for Groq API - fast, free LLM inference."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.groq_model
        self.is_available = bool(self.api_key)
        self.timeout = settings.llm_timeout
    
    async def generate(self, prompt: str, max_tokens: int = 200) -> Optional[str]:
        """Generate text using Groq API."""
        if not self.is_available:
            logger.debug("Groq API not configured (no key)")
            return None
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(GROQ_API_URL, headers=headers, json=payload)
                response.raise_for_status()
                
                result = response.json()
                return result["choices"][0]["message"]["content"]
                
        except httpx.HTTPStatusError as e:
            logger.error(f"Groq API error: {e}")
            return None
        except Exception as e:
            logger.error(f"Groq API failed: {e}")
            return None
    
    async def analyze_claim(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Use LLM to analyze how evidence relates to a claim."""
        prompt = f"""You are a fact-checker. Analyze whether the evidence supports or contradicts the claim.

Claim: "{claim}"

Evidence: "{evidence[:500]}"

Respond with EXACTLY one word first (SUPPORTS, CONTRADICTS, or NEUTRAL), then a brief explanation.
Example: "CONTRADICTS - The evidence shows the opposite is true."

Your response:"""

        result = await self.generate(prompt, max_tokens=100)
        
        if not result:
            return {"type": "neutral", "confidence": 0.5, "reasoning": "LLM unavailable"}
        
        result_lower = result.lower()
        
        if result_lower.startswith("support") or "supports" in result_lower[:20]:
            return {"type": "supports", "confidence": 0.85, "reasoning": result.strip()}
        elif result_lower.startswith("contradict") or "contradicts" in result_lower[:20]:
            return {"type": "contradicts", "confidence": 0.85, "reasoning": result.strip()}
        else:
            return {"type": "neutral", "confidence": 0.5, "reasoning": result.strip()}
    
    async def decompose_claim(self, claim: str) -> list:
        """Use LLM to decompose a complex claim into atomic facts."""
        prompt = f"""Break this claim into simple, verifiable atomic facts.

Claim: "{claim}"

List each fact on its own line starting with a dash (-).
Keep each fact simple and independently verifiable.

Facts:"""

        result = await self.generate(prompt, max_tokens=200)
        
        if not result:
            return [claim]
        
        facts = []
        for line in result.split("\n"):
            line = line.strip()
            if line.startswith("-"):
                fact = line[1:].strip()
                if fact and len(fact) > 5:
                    facts.append(fact)
        
        return facts if facts else [claim]
