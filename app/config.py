"""
Configuration management for Fact-Verifier.
"""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""
    
    # Ollama Configuration (Local - NO rate limits)
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field(default="gemma:2b", alias="OLLAMA_MODEL")
    
    # Google AI Configuration (FREE - recommended if not rate limited)
    google_api_key: Optional[str] = Field(default=None, alias="GOOGLE_API_KEY")
    google_model: str = Field(default="gemini-2.0-flash", alias="GOOGLE_MODEL")
    
    # OpenAI Configuration (alternative)
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    
    # Groq Configuration (alternative - fast but rate-limited)
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")
    
    # LLM Settings
    use_llm: bool = Field(default=False, alias="USE_LLM")
    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")  # "ollama", "google", "openai", or "groq"
    
    # Application Settings
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    
    # Timeouts (seconds)
    api_timeout: float = 15.0
    llm_timeout: float = 60.0  # Longer timeout for local LLMs
    
    # Source Credibility Weights
    source_weights: dict = Field(default_factory=lambda: {
        "wikipedia": 0.85,
        "wikidata": 0.90,
        "duckduckgo": 0.70,
        "knowledge_base": 0.75,
    })
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()
