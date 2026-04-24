"""
Unit tests for agents.
"""

import pytest
from app.agents.decomposer import ClaimDecomposerAgent
from app.utils.text import (
    extract_keywords,
    extract_entities,
    extract_numbers,
    has_numeric_content,
    has_temporal_content,
    calculate_word_overlap,
)
from app.utils.scoring import (
    score_to_truth_score,
    determine_verdict,
)
from app.models.report import Verdict


class TestClaimDecomposerAgent:
    """Tests for the Claim Decomposer Agent."""
    
    @pytest.fixture
    def decomposer(self):
        return ClaimDecomposerAgent()
    
    @pytest.mark.asyncio
    async def test_simple_claim_decomposition(self, decomposer):
        """Test decomposition of a simple claim."""
        claim = "The Eiffel Tower is in Paris"
        result = await decomposer.process(claim)
        
        assert result.text == claim
        assert len(result.atomic_facts) >= 1
        assert result.atomic_facts[0].statement == claim
    
    @pytest.mark.asyncio
    async def test_compound_claim_decomposition(self, decomposer):
        """Test decomposition of a compound claim."""
        claim = "The Eiffel Tower is 330 meters tall and it is located in Paris, France"
        result = await decomposer.process(claim)
        
        assert result.text == claim
        assert len(result.atomic_facts) >= 1
    
    @pytest.mark.asyncio
    async def test_entity_extraction(self, decomposer):
        """Test that entities are extracted from claims."""
        claim = "Mount Everest is the tallest mountain"
        result = await decomposer.process(claim)
        
        assert len(result.atomic_facts) >= 1
        entities = result.atomic_facts[0].entities
        assert any("Mount" in e or "Everest" in e for e in entities)
    
    @pytest.mark.asyncio
    async def test_numeric_flag(self, decomposer):
        """Test that numeric content is flagged."""
        claim = "The tower is 330 meters tall"
        result = await decomposer.process(claim)
        
        assert result.atomic_facts[0].has_numeric is True
    
    @pytest.mark.asyncio
    async def test_temporal_flag(self, decomposer):
        """Test that temporal content is flagged."""
        claim = "Python was released in 1991"
        result = await decomposer.process(claim)
        
        assert result.atomic_facts[0].has_temporal is True


class TestTextUtils:
    """Tests for text processing utilities."""
    
    def test_extract_keywords(self):
        """Test keyword extraction."""
        text = "The Eiffel Tower is a famous landmark in Paris"
        keywords = extract_keywords(text)
        
        assert "eiffel" in keywords
        assert "tower" in keywords
        assert "paris" in keywords
        assert "the" not in keywords  # Stop word
    
    def test_extract_entities(self):
        """Test entity extraction."""
        text = "The Eiffel Tower was designed by Gustave Eiffel"
        entities = extract_entities(text)
        
        # Should find capitalized proper nouns
        assert any("Eiffel" in e for e in entities)
    
    def test_extract_numbers(self):
        """Test numeric extraction."""
        text = "The tower is 330 meters tall and weighs 7,300 tons"
        numbers = extract_numbers(text)
        
        assert len(numbers) == 2
        assert (330.0, 'meters') in numbers
    
    def test_has_numeric_content(self):
        """Test numeric content detection."""
        assert has_numeric_content("The tower is 330 meters tall") is True
        assert has_numeric_content("The tower is tall") is False
    
    def test_has_temporal_content(self):
        """Test temporal content detection."""
        assert has_temporal_content("It was built in 1889") is True
        assert has_temporal_content("It was built long ago") is False
    
    def test_calculate_word_overlap(self):
        """Test word overlap calculation."""
        text1 = "The Eiffel Tower is in Paris"
        text2 = "Paris has the famous Eiffel Tower"
        
        overlap = calculate_word_overlap(text1, text2)
        assert overlap > 0.5  # Significant overlap
        
        text3 = "The moon is made of cheese"
        overlap2 = calculate_word_overlap(text1, text3)
        assert overlap2 < 0.2  # Little overlap


class TestScoringUtils:
    """Tests for scoring utilities."""
    
    def test_score_to_truth_score(self):
        """Test conversion to 0-100 scale."""
        assert score_to_truth_score(0.0) == 0
        assert score_to_truth_score(0.5) == 50
        assert score_to_truth_score(1.0) == 100
        assert score_to_truth_score(0.75) == 75
    
    def test_determine_verdict_true(self):
        """Test verdict determination for true claims."""
        verdict = determine_verdict(truth_score=85, confidence=0.8)
        assert verdict == Verdict.TRUE
    
    def test_determine_verdict_false(self):
        """Test verdict determination for false claims."""
        verdict = determine_verdict(truth_score=15, confidence=0.8)
        assert verdict == Verdict.FALSE
    
    def test_determine_verdict_uncertain_low_confidence(self):
        """Test that low confidence results in uncertain."""
        verdict = determine_verdict(truth_score=85, confidence=0.2)
        assert verdict == Verdict.UNCERTAIN
    
    def test_determine_verdict_partially_true(self):
        """Test partially true verdict."""
        verdict = determine_verdict(truth_score=65, confidence=0.7)
        assert verdict == Verdict.PARTIALLY_TRUE
