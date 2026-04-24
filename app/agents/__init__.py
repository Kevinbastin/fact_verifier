"""Multi-agent pipeline for claim verification."""

from .base import BaseAgent
from .decomposer import ClaimDecomposerAgent
from .retriever import EvidenceRetrieverAgent
from .analyzer import SnippetAnalyzerAgent
from .extractor import NumericTemporalExtractorAgent
from .comparator import SemanticComparatorAgent
from .consensus import ConsensusAgent

__all__ = [
    "BaseAgent",
    "ClaimDecomposerAgent",
    "EvidenceRetrieverAgent",
    "SnippetAnalyzerAgent",
    "NumericTemporalExtractorAgent",
    "SemanticComparatorAgent",
    "ConsensusAgent",
]
