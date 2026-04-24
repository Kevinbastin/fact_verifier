"""
Semantic Comparator Agent - compares claims with evidence semantically.
Uses Hugging Face LLM for smart analysis when available.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import asyncio

from .base import BaseAgent
from ..models.claim import AtomicFact, Evidence, EvidenceScore, EvidenceType
from ..utils.text import (
    calculate_word_overlap,
    find_contradictions,
    normalize_text,
    extract_keywords,
)
from .analyzer import AnalysisResult
from ..config import settings


@dataclass
class ComparisonResult:
    """Result of semantic comparison."""
    atomic_fact: AtomicFact
    evidence_scores: List[EvidenceScore]
    summary: str


class SemanticComparatorAgent(BaseAgent[List[AnalysisResult], List[ComparisonResult]]):
    """
    Agent that semantically compares claims with evidence.
    Uses LLM for smarter analysis when USE_LLM=true.
    """
    
    def __init__(self):
        super().__init__(
            name="SemanticComparator",
            description="Compares claims with evidence to determine support/contradiction"
        )
        
        # Initialize LLM client based on provider setting
        self.llm_client = None
        if settings.use_llm:
            if settings.llm_provider == "ollama":
                from ..clients.ollama import OllamaClient
                self.llm_client = OllamaClient()
                self.logger.info(f"LLM-powered analysis enabled via Ollama ({settings.ollama_model})")
            elif settings.llm_provider == "google" and settings.google_api_key:
                from ..clients.google_ai import GoogleAIClient
                self.llm_client = GoogleAIClient()
                self.logger.info("LLM-powered analysis enabled via Google AI (Gemini)")
            elif settings.llm_provider == "openai" and settings.openai_api_key:
                from ..clients.openai_client import OpenAIClient
                self.llm_client = OpenAIClient()
                self.logger.info("LLM-powered analysis enabled via OpenAI")
            elif settings.groq_api_key:
                from ..clients.groq import GroqClient
                self.llm_client = GroqClient()
                self.logger.info("LLM-powered analysis enabled via Groq")
        
        # Keywords indicating support
        self.support_indicators = {
            'is', 'was', 'are', 'were', 'confirmed', 'verified', 'true',
            'correct', 'accurate', 'indeed', 'yes', 'actually', 'definitely',
            'certainly', 'exactly', 'precisely', 'stands', 'measures',
        }
        
        # Keywords indicating contradiction
        self.contradiction_indicators = {
            'not', 'never', 'no', 'false', 'incorrect', 'wrong', 'inaccurate',
            'untrue', 'myth', 'debunked', 'disproven', 'contrary', 'however',
            'but', 'although', 'despite', 'instead', 'hoax', 'fake',
        }
    
    async def process(self, analysis_results: List[AnalysisResult]) -> List[ComparisonResult]:
        """Compare analyzed evidence with claims."""
        results = []
        llm_calls_remaining = 2  # Limit LLM calls to avoid rate limits
        
        for analysis in analysis_results:
            evidence_scores = []
            
            # Sort evidence by relevance to use LLM on best evidence
            sorted_evidence = sorted(
                analysis.analyzed_evidence,
                key=lambda x: x.relevance_score,
                reverse=True
            )
            
            for analyzed_evidence in sorted_evidence:
                # Use LLM only for top evidence pieces
                if self.llm_client and llm_calls_remaining > 0 and analyzed_evidence.relevance_score > 0.5:
                    score = await self._score_with_llm(
                        analysis.atomic_fact,
                        analyzed_evidence.evidence,
                        analyzed_evidence.relevance_score,
                        analyzed_evidence.relevant_sentences,
                    )
                    llm_calls_remaining -= 1
                else:
                    # Use rule-based scoring
                    score = self._score_evidence(
                        analysis.atomic_fact,
                        analyzed_evidence.evidence,
                        analyzed_evidence.relevance_score,
                        analyzed_evidence.relevant_sentences,
                    )
                evidence_scores.append(score)
            
            # Generate summary
            summary = self._generate_comparison_summary(
                analysis.atomic_fact,
                evidence_scores
            )
            
            results.append(ComparisonResult(
                atomic_fact=analysis.atomic_fact,
                evidence_scores=evidence_scores,
                summary=summary,
            ))
        
        return results
    
    async def _score_with_llm(
        self,
        fact: AtomicFact,
        evidence: Evidence,
        relevance: float,
        relevant_sentences: List[str]
    ) -> EvidenceScore:
        """Score evidence using LLM for better semantic understanding."""
        try:
            # Prepare context
            evidence_text = evidence.snippet[:500]
            if relevant_sentences:
                evidence_text = " ".join(relevant_sentences[:3])
            
            # Ask LLM to analyze
            analysis = await self.llm_client.analyze_claim(
                fact.statement,
                evidence_text
            )
            
            # Map LLM result to score
            if analysis["type"] == "supports":
                evidence_type = EvidenceType.SUPPORTS
                support_score = 0.7 + (analysis["confidence"] * 0.3)
                contradiction_score = 0.0
            elif analysis["type"] == "contradicts":
                evidence_type = EvidenceType.CONTRADICTS
                support_score = 0.0
                contradiction_score = 0.7 + (analysis["confidence"] * 0.3)
            else:
                evidence_type = EvidenceType.NEUTRAL
                support_score = 0.3
                contradiction_score = 0.1
            
            reasoning = analysis.get("reasoning", "LLM analysis")
            confidence = min(1.0, relevance + 0.3)
            
            return EvidenceScore(
                evidence_id=evidence.id,
                atomic_fact_id=fact.id,
                evidence_type=evidence_type,
                support_score=support_score,
                contradiction_score=contradiction_score,
                confidence=confidence,
                reasoning=f"[LLM] {reasoning}",
            )
            
        except Exception as e:
            self.logger.warning(f"LLM scoring failed, using rule-based: {e}")
            return self._score_evidence(fact, evidence, relevance, relevant_sentences)
    
    def _score_evidence(
        self,
        fact: AtomicFact,
        evidence: Evidence,
        relevance: float,
        relevant_sentences: List[str]
    ) -> EvidenceScore:
        """Score evidence using rule-based approach."""
        fact_text = normalize_text(fact.statement)
        snippet_text = normalize_text(evidence.snippet)
        evidence_lower = evidence.snippet.lower()
        
        # SPECIAL CASE 1: Claim asserts something is fake/false/hoax
        claim_asserts_false = self._claim_asserts_falseness(fact.statement)
        
        if claim_asserts_false:
            # Check if evidence is ABOUT conspiracy theories (documenting them, not supporting them)
            is_about_conspiracy = 'conspiracy theor' in evidence_lower or 'hoax claims' in evidence_lower
            
            # Evidence that says the thing is real/verified CONTRADICTS a "it was fake" claim
            evidence_confirms_real = self._evidence_confirms_reality(evidence.snippet)
            
            # Articles about "conspiracy theories" typically debunk them
            describes_debunking = any(word in evidence_lower for word in [
                'debunk', 'refut', 'disproven', 'no evidence', 'false claim',
                'baseless', 'unfounded', 'third-party evidence', 'overwhelming evidence'
            ])
            
            if evidence_confirms_real or describes_debunking:
                return EvidenceScore(
                    evidence_id=evidence.id,
                    atomic_fact_id=fact.id,
                    evidence_type=EvidenceType.CONTRADICTS,
                    support_score=0.0,
                    contradiction_score=0.9,
                    confidence=0.85,
                    reasoning="Evidence contradicts the claim - verifies the opposite is true",
                )
            
            # If evidence is about conspiracy theories existing but doesn't confirm them
            if is_about_conspiracy and not describes_debunking:
                # Neutral - this is just documenting that the theory exists
                return EvidenceScore(
                    evidence_id=evidence.id,
                    atomic_fact_id=fact.id,
                    evidence_type=EvidenceType.NEUTRAL,
                    support_score=0.1,
                    contradiction_score=0.1,
                    confidence=0.5,
                    reasoning="Evidence discusses conspiracy theories but does not confirm them",
                )
        
        # Calculate overlap as base similarity
        overlap = calculate_word_overlap(fact_text, snippet_text)
        
        # Check for support indicators
        support_score = self._calculate_support_score(
            fact_text, snippet_text, relevant_sentences
        )
        
        # Check for contradiction indicators
        contradiction_score = self._calculate_contradiction_score(
            fact_text, snippet_text, relevant_sentences
        )
        
        # Check for numeric matches
        numeric_match = self._check_numeric_match(fact.statement, evidence.snippet)
        if numeric_match > 0:
            support_score = max(support_score, numeric_match)
        
        # Determine evidence type
        if contradiction_score > 0.5:
            evidence_type = EvidenceType.CONTRADICTS
        elif support_score > 0.4:
            evidence_type = EvidenceType.SUPPORTS
        elif support_score > 0.2 or overlap > 0.3:
            evidence_type = EvidenceType.NEUTRAL
        else:
            evidence_type = EvidenceType.UNCERTAIN
        
        # Calculate confidence
        confidence = min(1.0, (relevance + overlap) / 2 + 0.3)
        
        # Generate reasoning
        reasoning = self._generate_reasoning(
            fact, evidence, evidence_type, support_score, contradiction_score
        )
        
        return EvidenceScore(
            evidence_id=evidence.id,
            atomic_fact_id=fact.id,
            evidence_type=evidence_type,
            support_score=support_score,
            contradiction_score=contradiction_score,
            confidence=confidence,
            reasoning=reasoning,
        )
    
    def _claim_asserts_falseness(self, claim: str) -> bool:
        """Check if claim asserts something that's known misinformation."""
        claim_lower = claim.lower()
        
        # Words that indicate the claim is asserting something is fake/hoax
        false_assertion_words = ['fake', 'hoax', 'false', 'lie', 'fabricated', 'faked', 'staged', 'conspiracy']
        
        # Known false claim patterns (the claim itself is false)
        known_false_patterns = [
            'earth is flat', 'flat earth',
            'vaccines cause autism', 'vaccine autism',
            '5g covid', '5g causes', '5g spreads',
            'moon landing fake', 'moon landing hoax', 'never landed on moon',
            'climate change is fake', 'climate change hoax', 'global warming fake',
        ]
        
        # Check for false assertion words
        if any(word in claim_lower for word in false_assertion_words):
            return True
        
        # Check for known false patterns
        if any(pattern in claim_lower for pattern in known_false_patterns):
            return True
        
        return False
    
    def _evidence_confirms_reality(self, evidence: str) -> bool:
        """Check if evidence confirms something is real/true or debunks a false claim."""
        evidence_lower = evidence.lower()
        
        # Patterns indicating evidence says something is real/true
        reality_patterns = [
            'not fake', 'not a hoax', 'was real', 'is real', 'was true', 'is true',
            'actually happened', 'verified', 'confirmed', 'debunked', 'false claim',
            'not faked', 'not staged', 'not fabricated', 'conspiracy theories have been',
            'is not flat', 'not flat', 'is spherical', 'oblate spheroid', 'round',
            'proven false', 'been disproven', 'has been refuted', 'evidence shows',
            'scientific consensus', 'scientists agree', 'proven', 'demonstrate',
            'is not', 'are not', 'was not', 'were not',  # General negation patterns
        ]
        return any(pattern in evidence_lower for pattern in reality_patterns)
    
    def _check_numeric_match(self, claim: str, evidence: str) -> float:
        """Check if numbers in claim match evidence (with fuzzy matching)."""
        import re
        
        # Extract numbers from both texts
        claim_numbers = re.findall(r'[\d,]+\.?\d*', claim)
        evidence_numbers = re.findall(r'[\d,]+\.?\d*', evidence)
        
        if not claim_numbers or not evidence_numbers:
            return 0.0
        
        # Clean and convert to floats
        def to_float(s):
            try:
                return float(s.replace(',', ''))
            except:
                return None
        
        claim_nums = [to_float(n) for n in claim_numbers if to_float(n) is not None]
        evidence_nums = [to_float(n) for n in evidence_numbers if to_float(n) is not None]
        
        if not claim_nums or not evidence_nums:
            return 0.0
        
        # Check for matches (allow 10% tolerance for fuzzy matching)
        best_match = 0.0
        for cn in claim_nums:
            for en in evidence_nums:
                if cn == 0 or en == 0:
                    continue
                # Calculate similarity
                diff = abs(cn - en) / max(cn, en)
                if diff < 0.1:  # Within 10%
                    match_score = 1.0 - diff
                    best_match = max(best_match, match_score)
                elif diff < 0.2:  # Within 20%
                    match_score = 0.7 - diff
                    best_match = max(best_match, match_score)
        
        return best_match
    
    def _calculate_support_score(
        self,
        fact_text: str,
        snippet_text: str,
        relevant_sentences: List[str]
    ) -> float:
        """Calculate how much evidence supports the claim."""
        score = 0.0
        
        # Base overlap contributes to support
        overlap = calculate_word_overlap(fact_text, snippet_text)
        score += overlap * 0.5
        
        # Entity matches in relevant sentences
        fact_words = set(extract_keywords(fact_text))
        for sentence in relevant_sentences:
            sentence_words = set(extract_keywords(sentence.lower()))
            match_ratio = len(fact_words & sentence_words) / max(len(fact_words), 1)
            score += match_ratio * 0.25
        
        # Check for support indicators
        snippet_words = set(snippet_text.split())
        support_matches = snippet_words & self.support_indicators
        if support_matches:
            score += 0.1 * min(len(support_matches), 3)
        
        return min(1.0, score)
    
    def _calculate_contradiction_score(
        self,
        fact_text: str,
        snippet_text: str,
        relevant_sentences: List[str]
    ) -> float:
        """Calculate how much evidence contradicts the claim."""
        score = 0.0
        
        # Check for explicit contradictions
        contradictions = find_contradictions(fact_text, snippet_text)
        score += len(contradictions) * 0.3
        
        # Check for contradiction indicators
        snippet_words = set(snippet_text.split())
        contradiction_matches = snippet_words & self.contradiction_indicators
        
        if contradiction_matches:
            score += 0.15 * min(len(contradiction_matches), 3)
            
            # Negation near key terms is stronger
            fact_keywords = set(extract_keywords(fact_text))
            for sentence in relevant_sentences:
                words = sentence.lower().split()
                for i, word in enumerate(words):
                    if word in self.contradiction_indicators:
                        nearby = set(words[max(0, i-3):i+4])
                        if nearby & fact_keywords:
                            score += 0.2
        
        return min(1.0, score)
    
    def _generate_reasoning(
        self,
        fact: AtomicFact,
        evidence: Evidence,
        evidence_type: EvidenceType,
        support_score: float,
        contradiction_score: float
    ) -> str:
        """Generate human-readable reasoning."""
        source_name = evidence.source.value.replace('_', ' ').title()
        
        if evidence_type == EvidenceType.SUPPORTS:
            return f"Evidence from {source_name} supports this claim with {support_score*100:.0f}% confidence"
        elif evidence_type == EvidenceType.CONTRADICTS:
            return f"Evidence from {source_name} contradicts this claim with {contradiction_score*100:.0f}% confidence"
        elif evidence_type == EvidenceType.NEUTRAL:
            return f"Evidence from {source_name} is related but neither strongly supports nor contradicts"
        else:
            return f"Cannot determine relationship between evidence from {source_name} and this claim"
    
    def _generate_comparison_summary(
        self,
        fact: AtomicFact,
        scores: List[EvidenceScore]
    ) -> str:
        """Generate summary of all comparisons."""
        if not scores:
            return "No relevant evidence found for this claim."
        
        support_count = sum(1 for s in scores if s.evidence_type == EvidenceType.SUPPORTS)
        contradict_count = sum(1 for s in scores if s.evidence_type == EvidenceType.CONTRADICTS)
        neutral_count = sum(1 for s in scores if s.evidence_type == EvidenceType.NEUTRAL)
        
        if support_count > contradict_count:
            strength = "strongly" if support_count >= 3 else "moderately"
            return f"Evidence {strength} supports this claim ({support_count} supporting, {contradict_count} contradicting, {neutral_count} neutral)"
        elif contradict_count > support_count:
            strength = "strongly" if contradict_count >= 3 else "moderately"
            return f"Evidence {strength} contradicts this claim ({contradict_count} contradicting, {support_count} supporting)"
        else:
            return f"Evidence is mixed ({support_count} supporting, {contradict_count} contradicting, {neutral_count} neutral)"
