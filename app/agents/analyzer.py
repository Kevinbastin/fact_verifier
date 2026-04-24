"""
Snippet Analyzer Agent - analyzes evidence snippets for relevance.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from .base import BaseAgent
from ..models.claim import Evidence, AtomicFact
from ..utils.text import calculate_word_overlap, extract_keywords, normalize_text


@dataclass
class AnalyzedEvidence:
    """Evidence with relevance analysis."""
    evidence: Evidence
    relevance_score: float
    matching_keywords: List[str]
    relevant_sentences: List[str]


@dataclass
class AnalysisResult:
    """Result of snippet analysis."""
    atomic_fact: AtomicFact
    analyzed_evidence: List[AnalyzedEvidence]


class SnippetAnalyzerAgent(BaseAgent[Tuple[List[AtomicFact], List[Evidence]], List[AnalysisResult]]):
    """
    Agent that analyzes evidence snippets for relevance to claims.
    
    Calculates relevance scores and extracts matching passages.
    """
    
    def __init__(self, min_relevance: float = 0.1):
        super().__init__(
            name="SnippetAnalyzer",
            description="Analyzes evidence snippets for relevance"
        )
        self.min_relevance = min_relevance
    
    async def process(
        self,
        input_data: Tuple[List[AtomicFact], List[Evidence]]
    ) -> List[AnalysisResult]:
        """
        Analyze evidence for each atomic fact.
        
        Args:
            input_data: Tuple of (atomic_facts, evidence_list)
            
        Returns:
            List of analysis results per atomic fact
        """
        atomic_facts, evidence_list = input_data
        results = []
        
        for fact in atomic_facts:
            analyzed = self._analyze_for_fact(fact, evidence_list)
            
            # Update evidence relevance scores
            for ae in analyzed:
                ae.evidence.relevance_score = ae.relevance_score
            
            results.append(AnalysisResult(
                atomic_fact=fact,
                analyzed_evidence=analyzed,
            ))
        
        return results
    
    def _analyze_for_fact(
        self,
        fact: AtomicFact,
        evidence_list: List[Evidence]
    ) -> List[AnalyzedEvidence]:
        """
        Analyze all evidence pieces for a single atomic fact.
        """
        analyzed = []
        
        fact_text = normalize_text(fact.statement)
        fact_keywords = set(fact.keywords)
        
        for evidence in evidence_list:
            # Calculate relevance based on multiple factors
            snippet_text = normalize_text(evidence.snippet)
            
            # 1. Word overlap
            overlap_score = calculate_word_overlap(fact_text, snippet_text)
            
            # 2. Keyword matching
            snippet_keywords = set(extract_keywords(snippet_text))
            matching_keywords = fact_keywords & snippet_keywords
            keyword_score = len(matching_keywords) / max(len(fact_keywords), 1)
            
            # 3. Entity matching
            entity_score = 0.0
            for entity in fact.entities:
                if entity.lower() in snippet_text.lower():
                    entity_score += 0.3
            entity_score = min(entity_score, 1.0)
            
            # Combined relevance score
            relevance = (overlap_score * 0.3 + keyword_score * 0.4 + entity_score * 0.3)
            
            # Find relevant sentences
            relevant_sentences = self._find_relevant_sentences(
                fact.statement,
                evidence.snippet
            )
            
            if relevance >= self.min_relevance:
                analyzed.append(AnalyzedEvidence(
                    evidence=evidence,
                    relevance_score=relevance,
                    matching_keywords=list(matching_keywords),
                    relevant_sentences=relevant_sentences,
                ))
        
        # Sort by relevance
        analyzed.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return analyzed
    
    def _find_relevant_sentences(
        self,
        fact_text: str,
        snippet: str,
        max_sentences: int = 3
    ) -> List[str]:
        """
        Find sentences in snippet most relevant to the fact.
        """
        import re
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', snippet)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        if not sentences:
            return [snippet[:200] + "..." if len(snippet) > 200 else snippet]
        
        # Score each sentence
        scored = []
        for sentence in sentences:
            score = calculate_word_overlap(fact_text, sentence)
            scored.append((score, sentence))
        
        # Sort and return top sentences
        scored.sort(key=lambda x: x[0], reverse=True)
        
        return [s for _, s in scored[:max_sentences] if s]
