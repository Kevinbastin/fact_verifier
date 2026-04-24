"""External API clients for evidence retrieval."""

from .wikipedia import WikipediaClient
from .wikidata import WikidataClient
from .duckduckgo import DuckDuckGoClient
from .knowledge_base import KnowledgeBaseClient
from .groq import GroqClient

__all__ = [
    "WikipediaClient",
    "WikidataClient",
    "DuckDuckGoClient",
    "KnowledgeBaseClient",
    "GroqClient",
]
