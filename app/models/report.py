"""
Data models for verification reports and verdicts.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from .claim import Evidence, EvidenceScore, AtomicFact, SourceType


class Verdict(str, Enum):
    """Final verdict classifications."""
    TRUE = "TRUE"
    FALSE = "FALSE"
    PARTIALLY_TRUE = "PARTIALLY_TRUE"
    UNCERTAIN = "UNCERTAIN"


class ReasoningStep(BaseModel):
    """A single step in the reasoning chain."""
    step_number: int = Field(..., description="Order of this step")
    description: str = Field(..., description="What was analyzed/concluded")
    evidence_ids: List[str] = Field(default_factory=list, description="Evidence used in this step")
    conclusion: str = Field(..., description="Conclusion from this step")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class SourceSummary(BaseModel):
    """Summary of evidence from a single source."""
    source: SourceType
    evidence_count: int = 0
    avg_support_score: float = 0.0
    avg_contradiction_score: float = 0.0
    credibility_weight: float = 0.5
    key_findings: List[str] = Field(default_factory=list)


class Contradiction(BaseModel):
    """A detected contradiction in the evidence."""
    description: str = Field(..., description="Description of the contradiction")
    evidence_a_id: str = Field(..., description="First piece of conflicting evidence")
    evidence_b_id: str = Field(..., description="Second piece of conflicting evidence")
    severity: float = Field(default=0.5, ge=0.0, le=1.0, description="How severe the contradiction is")


class VerificationReport(BaseModel):
    """Complete verification report for a claim."""
    # Identifiers
    id: str = Field(..., description="Unique report ID")
    claim_id: str = Field(..., description="Reference to the original claim")
    
    # Original claim info
    original_claim: str = Field(..., description="The original claim text")
    atomic_facts: List[AtomicFact] = Field(default_factory=list)
    
    # Verdict
    verdict: Verdict = Field(..., description="Final verdict")
    truth_score: int = Field(..., ge=0, le=100, description="Truth score 0-100")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence")
    
    # Evidence
    evidence: List[Evidence] = Field(default_factory=list)
    evidence_scores: List[EvidenceScore] = Field(default_factory=list)
    source_summaries: List[SourceSummary] = Field(default_factory=list)
    
    # Reasoning
    reasoning_steps: List[ReasoningStep] = Field(default_factory=list)
    contradictions: List[Contradiction] = Field(default_factory=list)
    
    # Summary
    summary: str = Field(default="", description="Human-readable summary")
    key_findings: List[str] = Field(default_factory=list)
    
    # Metadata
    sources_queried: List[SourceType] = Field(default_factory=list)
    processing_time_ms: int = Field(default=0)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "report_123",
                "claim_id": "claim_123",
                "original_claim": "The Eiffel Tower is 330 meters tall",
                "verdict": "TRUE",
                "truth_score": 95,
                "confidence": 0.92,
                "summary": "The claim is verified as true based on multiple authoritative sources."
            }
        }
