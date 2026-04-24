"""
Numeric and Temporal Extractor Agent - extracts and normalizes values.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from .base import BaseAgent
from ..models.claim import AtomicFact, Evidence
from ..utils.text import extract_numbers, extract_dates


@dataclass
class ExtractedValue:
    """A single extracted value with context."""
    raw_value: str
    normalized_value: Any
    value_type: str  # 'numeric', 'date', 'duration'
    unit: Optional[str] = None
    context: str = ""
    source_id: Optional[str] = None


@dataclass
class ExtractionResult:
    """Extraction result for a claim/evidence pair."""
    claim_values: List[ExtractedValue] = field(default_factory=list)
    evidence_values: Dict[str, List[ExtractedValue]] = field(default_factory=dict)
    comparisons: List[Dict[str, Any]] = field(default_factory=list)


class NumericTemporalExtractorAgent(BaseAgent[Tuple[List[AtomicFact], List[Evidence]], ExtractionResult]):
    """
    Agent that extracts and compares numeric and temporal values.
    
    Normalizes units and finds discrepancies between claim and evidence.
    """
    
    def __init__(self):
        super().__init__(
            name="NumericTemporalExtractor",
            description="Extracts and compares numeric and temporal values"
        )
        
        # Unit normalization (convert to base units)
        self.unit_conversions = {
            # Length (to meters)
            'km': 1000, 'kilometers': 1000, 'kilometres': 1000,
            'miles': 1609.34, 'mile': 1609.34,
            'feet': 0.3048, 'ft': 0.3048, 'foot': 0.3048,
            'meters': 1, 'metres': 1, 'meter': 1, 'metre': 1, 'm': 1,
            # Weight (to kg)
            'kg': 1, 'kilograms': 1, 'kilogram': 1,
            'pounds': 0.453592, 'lbs': 0.453592, 'lb': 0.453592,
            'tons': 907.185, 'tonnes': 1000,
            # Time (to days)
            'years': 365, 'year': 365,
            'months': 30, 'month': 30,
            'days': 1, 'day': 1,
            # Count modifiers
            'million': 1_000_000, 'billion': 1_000_000_000, 'trillion': 1_000_000_000_000,
        }
    
    async def process(
        self,
        input_data: Tuple[List[AtomicFact], List[Evidence]]
    ) -> ExtractionResult:
        """
        Extract values from claims and evidence, then compare.
        
        Args:
            input_data: Tuple of (atomic_facts, evidence_list)
            
        Returns:
            ExtractionResult with all values and comparisons
        """
        facts, evidence_list = input_data
        
        result = ExtractionResult()
        
        # Extract values from claims
        for fact in facts:
            claim_values = self._extract_from_text(fact.statement)
            result.claim_values.extend(claim_values)
        
        # Extract values from evidence
        for evidence in evidence_list:
            evidence_values = self._extract_from_text(evidence.snippet)
            for ev in evidence_values:
                ev.source_id = evidence.id
            result.evidence_values[evidence.id] = evidence_values
        
        # Compare claim values with evidence values
        result.comparisons = self._compare_values(
            result.claim_values,
            result.evidence_values
        )
        
        return result
    
    def _extract_from_text(self, text: str) -> List[ExtractedValue]:
        """Extract all numeric and temporal values from text."""
        values = []
        
        # Extract numbers
        for value, unit in extract_numbers(text):
            normalized = self._normalize_value(value, unit)
            values.append(ExtractedValue(
                raw_value=f"{value} {unit}".strip(),
                normalized_value=normalized,
                value_type='numeric',
                unit=unit or None,
                context=text[:100],
            ))
        
        # Extract dates
        for date in extract_dates(text):
            values.append(ExtractedValue(
                raw_value=date.strftime("%Y-%m-%d"),
                normalized_value=date,
                value_type='date',
                context=text[:100],
            ))
        
        return values
    
    def _normalize_value(self, value: float, unit: str) -> float:
        """Normalize a value to base units."""
        if not unit:
            return value
        
        unit_lower = unit.lower()
        multiplier = self.unit_conversions.get(unit_lower, 1)
        
        return value * multiplier
    
    def _compare_values(
        self,
        claim_values: List[ExtractedValue],
        evidence_values: Dict[str, List[ExtractedValue]]
    ) -> List[Dict[str, Any]]:
        """
        Compare claim values with evidence values.
        
        Returns list of comparison results.
        """
        comparisons = []
        
        for cv in claim_values:
            for evidence_id, ev_list in evidence_values.items():
                for ev in ev_list:
                    # Only compare same types
                    if cv.value_type != ev.value_type:
                        continue
                    
                    comparison = self._compare_single(cv, ev, evidence_id)
                    if comparison:
                        comparisons.append(comparison)
        
        return comparisons
    
    def _compare_single(
        self,
        claim_val: ExtractedValue,
        evidence_val: ExtractedValue,
        evidence_id: str
    ) -> Optional[Dict[str, Any]]:
        """Compare two values."""
        
        if claim_val.value_type == 'numeric':
            # Numeric comparison
            if isinstance(claim_val.normalized_value, (int, float)) and \
               isinstance(evidence_val.normalized_value, (int, float)):
                
                cv = claim_val.normalized_value
                ev = evidence_val.normalized_value
                
                # Avoid division by zero
                if cv == 0 and ev == 0:
                    match_score = 1.0
                elif cv == 0 or ev == 0:
                    match_score = 0.0
                else:
                    # Percentage difference
                    diff_pct = abs(cv - ev) / max(abs(cv), abs(ev))
                    match_score = max(0, 1 - diff_pct)
                
                return {
                    'type': 'numeric',
                    'claim_value': claim_val.raw_value,
                    'evidence_value': evidence_val.raw_value,
                    'evidence_id': evidence_id,
                    'match_score': match_score,
                    'is_match': match_score > 0.9,
                    'is_close': match_score > 0.8,
                }
        
        elif claim_val.value_type == 'date':
            # Date comparison
            if isinstance(claim_val.normalized_value, datetime) and \
               isinstance(evidence_val.normalized_value, datetime):
                
                cd = claim_val.normalized_value
                ed = evidence_val.normalized_value
                
                # Days difference
                diff_days = abs((cd - ed).days)
                
                if diff_days == 0:
                    match_score = 1.0
                elif diff_days <= 30:
                    match_score = 0.9
                elif diff_days <= 365:
                    match_score = 0.5
                else:
                    match_score = 0.0
                
                return {
                    'type': 'date',
                    'claim_value': claim_val.raw_value,
                    'evidence_value': evidence_val.raw_value,
                    'evidence_id': evidence_id,
                    'match_score': match_score,
                    'is_match': match_score > 0.9,
                    'days_difference': diff_days,
                }
        
        return None
