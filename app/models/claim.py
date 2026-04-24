"""
Data models for claims, evidence, and scoring.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SourceType(str, Enum):
    """Types of evidence sources - ALL FREE, NO API KEYS NEEDED."""
    WIKIPEDIA = "wikipedia"
    WIKIDATA = "wikidata"
    DUCKDUCKGO = "duckduckgo"
    KNOWLEDGE_BASE = "knowledge_base"


class EvidenceType(str, Enum):
    """How evidence relates to a claim."""
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"
    UNCERTAIN = "uncertain"


class AtomicFact(BaseModel):
    """A single atomic statement extracted from a complex claim."""
    id: str = Field(..., description="Unique identifier for this fact")
    statement: str = Field(..., description="The atomic factual statement")
    entities: List[str] = Field(default_factory=list, description="Named entities in the statement")
    keywords: List[str] = Field(default_factory=list, description="Key search terms")
    has_numeric: bool = Field(default=False, description="Whether statement contains numeric data")
    has_temporal: bool = Field(default=False, description="Whether statement contains temporal data")
    original_claim_portion: str = Field(default="", description="Portion of original claim this maps to")


class Evidence(BaseModel):
    """A single piece of evidence from an external source."""
    id: str = Field(..., description="Unique identifier")
    source: SourceType = Field(..., description="Source of this evidence")
    source_url: Optional[str] = Field(default=None, description="URL to the source")
    title: str = Field(..., description="Title or heading of the evidence")
    snippet: str = Field(..., description="Relevant text snippet")
    full_text: Optional[str] = Field(default=None, description="Full text if available")
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0, description="How relevant to the claim")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional source-specific data")


class EvidenceScore(BaseModel):
    """Scoring for a piece of evidence against a claim."""
    evidence_id: str = Field(..., description="Reference to the Evidence")
    atomic_fact_id: str = Field(..., description="Reference to the AtomicFact being evaluated")
    evidence_type: EvidenceType = Field(..., description="How this evidence relates to the claim")
    support_score: float = Field(default=0.0, ge=0.0, le=1.0, description="How much it supports")
    contradiction_score: float = Field(default=0.0, ge=0.0, le=1.0, description="How much it contradicts")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Confidence in this scoring")
    reasoning: str = Field(default="", description="Explanation for this score")
    extracted_values: Dict[str, Any] = Field(default_factory=dict, description="Extracted numeric/temporal values")


class Claim(BaseModel):
    """The original claim submitted for verification."""
    id: str = Field(..., description="Unique identifier for this verification request")
    text: str = Field(..., description="The original claim text")
    submitted_at: datetime = Field(default_factory=datetime.utcnow)
    language: str = Field(default="en", description="Language of the claim")
    atomic_facts: List[AtomicFact] = Field(default_factory=list, description="Decomposed atomic facts")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class ClaimRequest(BaseModel):
    """API request model for claim verification."""
    claim: str = Field(..., min_length=5, max_length=2000, description="The claim to verify")
    
    class Config:
        json_schema_extra = {
            "example": {
                "claim": "The Eiffel Tower is 330 meters tall and located in Paris, France."
            }
        }
