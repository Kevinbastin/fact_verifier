"""
OpenAI API client for LLM-powered reasoning.
More reliable than Groq for fact-checking tasks.
"""

import httpx
import logging
from typing import Optional, Dict, Any

from ..config import settings

logger = logging.getLogger(__name__)

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIClient:
    """Client for OpenAI API - reliable LLM inference."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model
        self.is_available = bool(self.api_key)
        self.timeout = settings.llm_timeout
    
    async def generate(self, prompt: str, max_tokens: int = 200) -> Optional[str]:
        """Generate text using OpenAI API."""
        if not self.is_available:
            logger.debug("OpenAI API not configured")
            return None
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a fact-checking assistant. Be concise and accurate."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(OPENAI_API_URL, headers=headers, json=payload)
                response.raise_for_status()
                
                result = response.json()
                return result["choices"][0]["message"]["content"]
                
        except httpx.HTTPStatusError as e:
            logger.error(f"OpenAI API error: {e}")
            return None
        except Exception as e:
            logger.error(f"OpenAI API failed: {e}")
            return None
    
    async def analyze_claim(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Use LLM to analyze how evidence relates to a claim."""
        prompt = f"""Analyze if the evidence supports or contradicts this claim.

CLAIM: "{claim}"

EVIDENCE: "{evidence[:600]}"

Respond with EXACTLY one of these three words first, then a brief explanation:
- SUPPORTS (if evidence confirms the claim is true)
- CONTRADICTS (if evidence shows the claim is false)
- NEUTRAL (if evidence is unrelated or inconclusive)

Your answer:"""

        result = await self.generate(prompt, max_tokens=100)
        
        if not result:
            return {"type": "neutral", "confidence": 0.5, "reasoning": "LLM unavailable"}
        
        result_lower = result.lower().strip()
        
        if result_lower.startswith("support"):
            return {"type": "supports", "confidence": 0.9, "reasoning": result.strip()}
        elif result_lower.startswith("contradict"):
            return {"type": "contradicts", "confidence": 0.9, "reasoning": result.strip()}
        else:
            return {"type": "neutral", "confidence": 0.5, "reasoning": result.strip()}
    
    async def decompose_claim(self, claim: str) -> list:
        """Use LLM to decompose a complex claim into atomic facts."""
        prompt = f"""Break this claim into simple, verifiable atomic facts.

Claim: "{claim}"

List each fact on its own line starting with a dash (-).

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
