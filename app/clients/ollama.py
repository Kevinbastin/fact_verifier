"""
Ollama client for local LLM-powered reasoning.
No rate limits - runs on your machine!
"""

import httpx
import logging
from typing import Optional, Dict, Any

from ..config import settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for Ollama - local LLM with NO rate limits."""
    
    def __init__(self, host: str = None, model: str = None):
        self.host = host or settings.ollama_host
        self.model = model or settings.ollama_model
        self.is_available = True  # Always available locally
        self.timeout = settings.llm_timeout
    
    async def generate(self, prompt: str, max_tokens: int = 200) -> Optional[str]:
        """Generate text using Ollama API."""
        url = f"{self.host}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.2,
            }
        }
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                
                result = response.json()
                return result.get("response", "")
                
        except httpx.ConnectError:
            logger.error("Ollama not running. Start with: ollama serve")
            return None
        except Exception as e:
            logger.error(f"Ollama API failed: {e}")
            return None
    
    async def analyze_claim(self, claim: str, evidence: str) -> Dict[str, Any]:
        """Use LLM to analyze how evidence relates to a claim."""
        prompt = f"""You are a fact-checker. Analyze if the evidence supports or contradicts this claim.

CLAIM: "{claim}"

EVIDENCE: "{evidence[:400]}"

Respond with EXACTLY one word first (SUPPORTS, CONTRADICTS, or NEUTRAL), then briefly explain.

Answer:"""

        result = await self.generate(prompt, max_tokens=80)
        
        if not result:
            return {"type": "neutral", "confidence": 0.5, "reasoning": "LLM unavailable"}
        
        result_lower = result.lower().strip()
        
        if "support" in result_lower[:20]:
            return {"type": "supports", "confidence": 0.85, "reasoning": result.strip()}
        elif "contradict" in result_lower[:20]:
            return {"type": "contradicts", "confidence": 0.85, "reasoning": result.strip()}
        else:
            return {"type": "neutral", "confidence": 0.5, "reasoning": result.strip()}
    
    async def decompose_claim(self, claim: str) -> list:
        """Use LLM to decompose a complex claim into atomic facts."""
        prompt = f"""Break this claim into simple verifiable facts.

Claim: "{claim}"

List each fact on a new line with a dash (-).

Facts:"""

        result = await self.generate(prompt, max_tokens=150)
        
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
