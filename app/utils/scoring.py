"""
Scoring utilities for truth score calculation.
Enhanced with better weighting and verdict logic.
"""

from typing import List, Dict, Any
from ..models.claim import EvidenceScore, EvidenceType
from ..models.report import Verdict
from ..config import settings


def calculate_weighted_score(
    evidence_scores: List[EvidenceScore],
    source_weights: Dict[str, float] = None
) -> float:
    """
    Calculate weighted truth score from evidence scores.
    Enhanced with better source weighting and confidence handling.
    """
    if not evidence_scores:
        return 0.5  # Uncertain without evidence
    
    weights = source_weights or settings.source_weights
    
    total_weight = 0.0
    weighted_support = 0.0
    weighted_contradiction = 0.0
    
    for score in evidence_scores:
        # Get source weight from evidence ID prefix or metadata
        source_name = score.evidence_id.split('_')[0]
        source_weight = weights.get(source_name, 0.5)
        
        # LLM scores get a boost since they're more reliable
        if "[LLM]" in score.reasoning:
            source_weight *= 1.2
        
        # Weight by confidence too
        effective_weight = source_weight * score.confidence
        
        weighted_support += score.support_score * effective_weight
        weighted_contradiction += score.contradiction_score * effective_weight
        total_weight += effective_weight
    
    if total_weight == 0:
        return 0.5
    
    # Normalize
    avg_support = weighted_support / total_weight
    avg_contradiction = weighted_contradiction / total_weight
    
    # Calculate final score (0.5 is neutral, > 0.5 is true-leaning)
    # Support pulls toward 1.0, contradiction pulls toward 0.0
    if avg_support > avg_contradiction:
        # More support than contradiction
        net_support = avg_support - avg_contradiction
        return 0.5 + (net_support * 0.5)
    else:
        # More contradiction
        net_contradiction = avg_contradiction - avg_support
        return 0.5 - (net_contradiction * 0.5)


def score_to_truth_score(score: float) -> int:
    """Convert 0.0-1.0 score to 0-100 truth score."""
    return max(0, min(100, int(round(score * 100))))


def determine_verdict(truth_score: int, confidence: float) -> Verdict:
    """
    Determine verdict based on truth score and confidence.
    Enhanced with better thresholds.
    """
    # Very low confidence = uncertain regardless of score
    if confidence < 0.25:
        return Verdict.UNCERTAIN
    
    # High confidence, clear verdicts
    if confidence >= 0.6:
        if truth_score >= 70:
            return Verdict.TRUE
        elif truth_score <= 30:
            return Verdict.FALSE
        elif truth_score >= 45 and truth_score <= 55:
            return Verdict.UNCERTAIN
        else:
            return Verdict.PARTIALLY_TRUE
    
    # Medium confidence, need stronger signal
    if confidence >= 0.4:
        if truth_score >= 80:
            return Verdict.TRUE
        elif truth_score <= 20:
            return Verdict.FALSE
        elif truth_score >= 60:
            return Verdict.PARTIALLY_TRUE
        elif truth_score <= 40:
            return Verdict.PARTIALLY_TRUE
        else:
            return Verdict.UNCERTAIN
    
    # Low confidence
    if truth_score >= 85:
        return Verdict.TRUE
    elif truth_score <= 15:
        return Verdict.FALSE
    else:
        return Verdict.UNCERTAIN


def calculate_overall_confidence(
    evidence_scores: List[EvidenceScore],
    evidence_count: int
) -> float:
    """
    Calculate overall confidence based on evidence quality and quantity.
    Enhanced with better weighting.
    """
    if evidence_count == 0:
        return 0.1
    
    # Quantity factor (more evidence = higher confidence, with diminishing returns)
    # 5+ pieces of evidence gives max quantity bonus
    quantity_factor = min(1.0, (evidence_count ** 0.7) / 3) * 0.35
    
    # Quality factor from individual confidence scores
    if evidence_scores:
        # Weight by support/contradiction strength
        quality_scores = []
        for s in evidence_scores:
            strength = max(s.support_score, s.contradiction_score)
            quality_scores.append(s.confidence * (0.5 + strength * 0.5))
        avg_quality = sum(quality_scores) / len(quality_scores)
        quality_factor = avg_quality * 0.35
    else:
        quality_factor = 0.15
    
    # Agreement factor - do sources agree?
    if len(evidence_scores) >= 2:
        support_count = sum(1 for s in evidence_scores if s.evidence_type == EvidenceType.SUPPORTS)
        contradict_count = sum(1 for s in evidence_scores if s.evidence_type == EvidenceType.CONTRADICTS)
        
        total_decisive = support_count + contradict_count
        if total_decisive > 0:
            # High agreement = high confidence
            agreement_ratio = max(support_count, contradict_count) / total_decisive
            agreement_factor = agreement_ratio * 0.3
        else:
            agreement_factor = 0.1
    else:
        agreement_factor = 0.1
    
    return min(1.0, quantity_factor + quality_factor + agreement_factor)


def aggregate_by_source(
    evidence_scores: List[EvidenceScore],
    source_mapping: Dict[str, str]
) -> Dict[str, Dict[str, Any]]:
    """Aggregate evidence scores by source."""
    aggregations = {}
    
    for score in evidence_scores:
        source = source_mapping.get(score.evidence_id, "unknown")
        
        if source not in aggregations:
            aggregations[source] = {
                "count": 0,
                "total_support": 0.0,
                "total_contradiction": 0.0,
                "scores": [],
            }
        
        agg = aggregations[source]
        agg["count"] += 1
        agg["total_support"] += score.support_score
        agg["total_contradiction"] += score.contradiction_score
        agg["scores"].append(score)
    
    # Calculate averages
    for source, agg in aggregations.items():
        count = agg["count"]
        if count > 0:
            agg["avg_support"] = agg["total_support"] / count
            agg["avg_contradiction"] = agg["total_contradiction"] / count
    
    return aggregations
