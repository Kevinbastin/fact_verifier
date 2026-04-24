"""
Pipeline Orchestrator - coordinates the multi-agent verification pipeline.
"""

import logging
from datetime import datetime
from typing import Optional

from ..models.claim import ClaimRequest
from ..models.report import VerificationReport
from ..agents import (
    ClaimDecomposerAgent,
    EvidenceRetrieverAgent,
    SnippetAnalyzerAgent,
    NumericTemporalExtractorAgent,
    SemanticComparatorAgent,
    ConsensusAgent,
)
from ..agents.consensus import ConsensusInput

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Orchestrates the multi-agent verification pipeline.
    
    Pipeline flow:
    1. Decomposer: Break claim into atomic facts
    2. Retriever: Fetch evidence from external APIs
    3. Analyzer: Analyze relevance of evidence
    4. Extractor: Extract numeric/temporal values
    5. Comparator: Compare claim vs evidence
    6. Consensus: Aggregate and produce verdict
    """
    
    def __init__(self):
        """Initialize all agents."""
        self.decomposer = ClaimDecomposerAgent()
        self.retriever = EvidenceRetrieverAgent()
        self.analyzer = SnippetAnalyzerAgent()
        self.extractor = NumericTemporalExtractorAgent()
        self.comparator = SemanticComparatorAgent()
        self.consensus = ConsensusAgent()
        
        self.logger = logging.getLogger("pipeline")
    
    async def verify_claim(self, request: ClaimRequest) -> VerificationReport:
        """
        Run the full verification pipeline.
        
        Args:
            request: The claim verification request
            
        Returns:
            Complete verification report
        """
        start_time = datetime.utcnow()
        self.logger.info(f"Starting verification for: {request.claim[:50]}...")
        
        try:
            # Stage 1: Decompose claim
            self.logger.info("Stage 1: Decomposing claim...")
            claim = await self.decomposer(request.claim)
            self.logger.info(f"Decomposed into {len(claim.atomic_facts)} atomic facts")
            
            # Stage 2: Retrieve evidence
            self.logger.info("Stage 2: Retrieving evidence...")
            retrieval_result = await self.retriever(claim)
            self.logger.info(f"Retrieved {len(retrieval_result.evidence)} pieces of evidence from {len(retrieval_result.sources_queried)} sources")
            
            if retrieval_result.errors:
                self.logger.warning(f"Retrieval errors: {retrieval_result.errors}")
            
            # Stage 3: Analyze snippets
            self.logger.info("Stage 3: Analyzing evidence snippets...")
            analysis_results = await self.analyzer(
                (claim.atomic_facts, retrieval_result.evidence)
            )
            
            # Stage 4: Extract numeric/temporal values
            self.logger.info("Stage 4: Extracting values...")
            extraction_result = await self.extractor(
                (claim.atomic_facts, retrieval_result.evidence)
            )
            
            # Stage 5: Semantic comparison
            self.logger.info("Stage 5: Comparing evidence with claims...")
            comparison_results = await self.comparator(analysis_results)
            
            # Stage 6: Consensus and verdict
            self.logger.info("Stage 6: Generating consensus verdict...")
            consensus_input = ConsensusInput(
                claim=claim,
                evidence=retrieval_result.evidence,
                comparison_results=comparison_results,
                extraction_result=extraction_result,
                sources_queried=retrieval_result.sources_queried,
                processing_start=start_time,
            )
            
            report = await self.consensus(consensus_input)
            
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            self.logger.info(f"Verification complete: {report.verdict.value} (score: {report.truth_score}) in {elapsed:.2f}s")
            
            return report
            
        except Exception as e:
            self.logger.error(f"Pipeline error: {e}")
            raise


# Global orchestrator instance
_orchestrator: Optional[PipelineOrchestrator] = None


def get_orchestrator() -> PipelineOrchestrator:
    """Get or create the global orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = PipelineOrchestrator()
    return _orchestrator
