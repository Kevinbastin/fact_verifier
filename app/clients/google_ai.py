"""
Google AI (Gemini) client for LLM-powered reasoning.
FREE tier available - get your key at https://aistudio.google.com/apikey
"""

import httpx
import logging
from typing import Optional, Dict, Any

from ..config import settings

logger = logging.getLogger(__name__)

GOOGLE_AI_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GoogleAIClient:
    """Client for Google AI (Gemini) API - free tier available."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.google_api_key
        self.model = model or settings.google_model
        self.is_available = bool(self.api_key)
        self.timeout = settings.llm_timeout
    
    async def generate(self, prompt: str, max_tokens: int = 200) -> Optional[str]:
        """Generate text using Google AI API."""
        if not self.is_available:
            logger.debug("Google AI API not configured")
            return None
        
        url = f"{GOOGLE_AI_URL}/{self.model}:generateContent?key={self.api_key}"
        
        headers = {
            "Content-Type": "application/json",
        }
        
        payload = {
            "contents": [
                {"parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.2,
            }
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                
                result = response.json()
                # Extract text from Gemini response
                candidates = result.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {})
                    parts = content.get("parts", [])
                    if parts:
                        return parts[0].get("text", "")
                return None
                
        except httpx.HTTPStatusError as e:
            logger.error(f"Google AI API error: {e}")
            return None
        except Exception as e:
            logger.error(f"Google AI API failed: {e}")
            return None
    
    async def analyze_claim(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Use LLM to analyze how evidence relates to a claim."""
        prompt = f"""You are a fact-checker. Analyze if the evidence supports or contradicts this claim.

CLAIM: "{claim}"

EVIDENCE: "{evidence[:600]}"

First, respond with EXACTLY one of these words: SUPPORTS, CONTRADICTS, or NEUTRAL
Then briefly explain why.

Your response:"""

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
