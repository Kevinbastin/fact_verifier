"""
Consensus Agent - aggregates all signals to produce final verdict.
"""

from typing import List, Dict, Any
from datetime import datetime
import uuid

from .base import BaseAgent
from ..models.claim import Claim, Evidence, EvidenceScore, SourceType
from ..models.report import (
    VerificationReport,
    Verdict,
    ReasoningStep,
    SourceSummary,
    Contradiction,
)
from ..utils.scoring import (
    calculate_weighted_score,
    score_to_truth_score,
    determine_verdict,
    calculate_overall_confidence,
)
from ..config import settings
from .comparator import ComparisonResult
from .extractor import ExtractionResult


class ConsensusInput:
    """Input for consensus agent."""
    def __init__(
        self,
        claim: Claim,
        evidence: List[Evidence],
        comparison_results: List[ComparisonResult],
        extraction_result: ExtractionResult,
        sources_queried: List[str],
        processing_start: datetime,
    ):
        self.claim = claim
        self.evidence = evidence
        self.comparison_results = comparison_results
        self.extraction_result = extraction_result
        self.sources_queried = sources_queried
        self.processing_start = processing_start


class ConsensusAgent(BaseAgent[ConsensusInput, VerificationReport]):
    """
    Agent that aggregates all signals to produce final verdict.
    
    Weighs evidence by source credibility and produces structured report.
    """
    
    def __init__(self):
        super().__init__(
            name="ConsensusAgent",
            description="Aggregates signals and produces final verdict"
        )
    
    async def process(self, input_data: ConsensusInput) -> VerificationReport:
        """
        Generate final verification report.
        
        Args:
            input_data: All collected data for consensus
            
        Returns:
            Complete verification report
        """
        report_id = f"report_{uuid.uuid4().hex[:8]}"
        
        # Collect all evidence scores
        all_scores = []
        for result in input_data.comparison_results:
            all_scores.extend(result.evidence_scores)
        
        # Calculate truth score
        weighted_score = calculate_weighted_score(all_scores)
        truth_score = score_to_truth_score(weighted_score)
        
        # Calculate confidence
        confidence = calculate_overall_confidence(all_scores, len(input_data.evidence))
        
        # Determine verdict
        verdict = determine_verdict(truth_score, confidence)
        
        # Generate source summaries
        source_summaries = self._generate_source_summaries(
            input_data.evidence,
            all_scores
        )
        
        # Generate reasoning steps
        reasoning_steps = self._generate_reasoning_steps(
            input_data.claim,
            input_data.comparison_results,
            input_data.extraction_result,
            verdict,
        )
        
        # Find contradictions
        contradictions = self._find_contradictions(all_scores, input_data.evidence)
        
        # Generate summary
        summary = self._generate_summary(
            input_data.claim.text,
            verdict,
            truth_score,
            confidence,
            len(input_data.evidence),
        )
        
        # Key findings
        key_findings = self._extract_key_findings(
            input_data.comparison_results,
            source_summaries,
        )
        
        # Calculate processing time
        processing_time = int((datetime.utcnow() - input_data.processing_start).total_seconds() * 1000)
        
        return VerificationReport(
            id=report_id,
            claim_id=input_data.claim.id,
            original_claim=input_data.claim.text,
            atomic_facts=input_data.claim.atomic_facts,
            verdict=verdict,
            truth_score=truth_score,
            confidence=confidence,
            evidence=input_data.evidence,
            evidence_scores=all_scores,
            source_summaries=source_summaries,
            reasoning_steps=reasoning_steps,
            contradictions=contradictions,
            summary=summary,
            key_findings=key_findings,
            sources_queried=[SourceType(s) for s in input_data.sources_queried if s in [e.value for e in SourceType]],
            processing_time_ms=processing_time,
        )
    
    def _generate_source_summaries(
        self,
        evidence: List[Evidence],
        scores: List[EvidenceScore]
    ) -> List[SourceSummary]:
        """Generate summary for each source."""
        source_data: Dict[SourceType, Dict] = {}
        
        # Group evidence by source
        for e in evidence:
            if e.source not in source_data:
                source_data[e.source] = {
                    'count': 0,
                    'evidence_ids': [],
                    'findings': [],
                }
            source_data[e.source]['count'] += 1
            source_data[e.source]['evidence_ids'].append(e.id)
            if e.title:
                source_data[e.source]['findings'].append(e.title)
        
        # Calculate scores per source
        summaries = []
        for source, data in source_data.items():
            source_scores = [s for s in scores if s.evidence_id in data['evidence_ids']]
            
            avg_support = 0.0
            avg_contradiction = 0.0
            if source_scores:
                avg_support = sum(s.support_score for s in source_scores) / len(source_scores)
                avg_contradiction = sum(s.contradiction_score for s in source_scores) / len(source_scores)
            
            summaries.append(SourceSummary(
                source=source,
                evidence_count=data['count'],
                avg_support_score=avg_support,
                avg_contradiction_score=avg_contradiction,
                credibility_weight=settings.source_weights.get(source.value, 0.5),
                key_findings=data['findings'][:3],
            ))
        
        return summaries
    
    def _generate_reasoning_steps(
        self,
        claim: Claim,
        comparison_results: List[ComparisonResult],
        extraction_result: ExtractionResult,
        verdict: Verdict,
    ) -> List[ReasoningStep]:
        """Generate step-by-step reasoning chain."""
        steps = []
        step_num = 1
        
        # Step 1: Claim decomposition
        steps.append(ReasoningStep(
            step_number=step_num,
            description=f"Decomposed claim into {len(claim.atomic_facts)} atomic fact(s)",
            evidence_ids=[],
            conclusion=f"Identified: {', '.join(f.statement[:50] + '...' if len(f.statement) > 50 else f.statement for f in claim.atomic_facts[:3])}",
            confidence=0.9,
        ))
        step_num += 1
        
        # Step 2: Evidence retrieval
        total_evidence = sum(len(r.evidence_scores) for r in comparison_results)
        steps.append(ReasoningStep(
            step_number=step_num,
            description=f"Retrieved and analyzed {total_evidence} pieces of evidence",
            evidence_ids=[],
            conclusion="Gathered evidence from available sources",
            confidence=0.8,
        ))
        step_num += 1
        
        # Step 3: For each comparison result
        for result in comparison_results[:3]:  # Limit steps
            support_count = sum(1 for s in result.evidence_scores if s.support_score > 0.3)
            contradict_count = sum(1 for s in result.evidence_scores if s.contradiction_score > 0.3)
            
            steps.append(ReasoningStep(
                step_number=step_num,
                description=f"Evaluated: '{result.atomic_fact.statement[:60]}...'",
                evidence_ids=[s.evidence_id for s in result.evidence_scores[:3]],
                conclusion=result.summary,
                confidence=max((s.confidence for s in result.evidence_scores), default=0.5),
            ))
            step_num += 1
        
        # Step 4: Numeric/value comparison
        if extraction_result.comparisons:
            matches = sum(1 for c in extraction_result.comparisons if c.get('is_match'))
            total = len(extraction_result.comparisons)
            steps.append(ReasoningStep(
                step_number=step_num,
                description=f"Compared {total} numeric/temporal values",
                evidence_ids=[c.get('evidence_id', '') for c in extraction_result.comparisons[:3]],
                conclusion=f"{matches} of {total} values match evidence",
                confidence=0.85 if matches > 0 else 0.5,
            ))
            step_num += 1
        
        # Final step: Verdict
        steps.append(ReasoningStep(
            step_number=step_num,
            description="Aggregated all evidence with source credibility weights",
            evidence_ids=[],
            conclusion=f"Final verdict: {verdict.value}",
            confidence=0.9,
        ))
        
        return steps
    
    def _find_contradictions(
        self,
        scores: List[EvidenceScore],
        evidence: List[Evidence]
    ) -> List[Contradiction]:
        """Find contradictions between evidence pieces."""
        contradictions = []
        
        # Find evidence that strongly supports vs contradicts
        supporting = [s for s in scores if s.support_score > 0.6]
        contradicting = [s for s in scores if s.contradiction_score > 0.6]
        
        if supporting and contradicting:
            for supp in supporting[:2]:
                for cont in contradicting[:2]:
                    if supp.atomic_fact_id == cont.atomic_fact_id:
                        contradictions.append(Contradiction(
                            description=f"Conflicting evidence found for the same claim aspect",
                            evidence_a_id=supp.evidence_id,
                            evidence_b_id=cont.evidence_id,
                            severity=0.7,
                        ))
        
        return contradictions[:5]  # Limit
    
    def _generate_summary(
        self,
        claim_text: str,
        verdict: Verdict,
        truth_score: int,
        confidence: float,
        evidence_count: int,
    ) -> str:
        """Generate human-readable summary."""
        verdict_text = {
            Verdict.TRUE: "verified as TRUE",
            Verdict.FALSE: "determined to be FALSE",
            Verdict.PARTIALLY_TRUE: "evaluated as PARTIALLY TRUE",
            Verdict.UNCERTAIN: "marked as UNCERTAIN due to insufficient or conflicting evidence",
        }
        
        confidence_text = "high" if confidence > 0.7 else "moderate" if confidence > 0.4 else "low"
        
        return (
            f"The claim \"{claim_text[:100]}{'...' if len(claim_text) > 100 else ''}\" "
            f"has been {verdict_text[verdict]} with a truth score of {truth_score}/100. "
            f"This conclusion is based on {evidence_count} pieces of evidence "
            f"with {confidence_text} confidence ({confidence:.0%})."
        )
    
    def _extract_key_findings(
        self,
        comparison_results: List[ComparisonResult],
        source_summaries: List[SourceSummary],
    ) -> List[str]:
        """Extract key findings for the report."""
        findings = []
        
        # Add source-level findings
        for summary in source_summaries:
            if summary.avg_support_score > 0.5:
                findings.append(f"{summary.source.value.replace('_', ' ').title()} provides supporting evidence")
            elif summary.avg_contradiction_score > 0.5:
                findings.append(f"{summary.source.value.replace('_', ' ').title()} provides contradicting evidence")
        
        # Add specific findings from comparisons
        for result in comparison_results:
            if result.summary and 'support' in result.summary.lower():
                findings.append(result.summary)
        
        return findings[:5]  # Limit
