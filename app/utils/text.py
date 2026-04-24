"""
Text processing utilities for claim analysis.
"""

import re
from typing import List, Tuple, Set
from datetime import datetime
from dateutil import parser as date_parser


# Common entity patterns
NUMERIC_PATTERN = re.compile(
    r'\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*'
    r'(meters?|metres?|km|kilometers?|kilometres?|miles?|feet|ft|'
    r'kg|kilograms?|pounds?|lbs?|tons?|tonnes?|'
    r'years?|months?|days?|hours?|minutes?|seconds?|'
    r'dollars?|euros?|pounds?|USD|EUR|GBP|'
    r'percent|%|'
    r'million|billion|trillion)?\b',
    re.IGNORECASE
)

DATE_PATTERN = re.compile(
    r'\b(\d{4}|\d{1,2}/\d{1,2}/\d{2,4}|'
    r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?|'
    r'\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+\d{4})?)\b',
    re.IGNORECASE
)

# Named entity patterns (simplified)
PROPER_NOUN_PATTERN = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b')


def extract_keywords(text: str, min_length: int = 3) -> List[str]:
    """
    Extract significant keywords from text.
    
    Args:
        text: Input text
        min_length: Minimum word length
        
    Returns:
        List of keywords
    """
    # Remove punctuation and lowercase
    clean_text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = clean_text.split()
    
    # Common stop words
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these',
        'those', 'it', 'its', 'of', 'in', 'on', 'at', 'to', 'for', 'with',
        'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after',
        'above', 'below', 'between', 'under', 'over', 'and', 'or', 'but',
        'not', 'no', 'yes', 'all', 'each', 'every', 'both', 'few', 'more',
        'most', 'other', 'some', 'such', 'than', 'too', 'very', 'just',
        'also', 'now', 'here', 'there', 'when', 'where', 'why', 'how',
        'which', 'who', 'whom', 'what', 'whose',
    }
    
    keywords = []
    for word in words:
        if len(word) >= min_length and word not in stop_words:
            keywords.append(word)
    
    return list(dict.fromkeys(keywords))  # Remove duplicates while preserving order


def extract_entities(text: str) -> List[str]:
    """
    Extract potential named entities from text.
    
    Args:
        text: Input text
        
    Returns:
        List of potential entity names
    """
    # Find capitalized word sequences (simple NER)
    matches = PROPER_NOUN_PATTERN.findall(text)
    
    # Filter out common sentence starters
    sentence_starters = {'The', 'This', 'That', 'These', 'Those', 'It', 'He', 'She', 'They', 'We', 'I'}
    entities = [m for m in matches if m not in sentence_starters]
    
    return list(dict.fromkeys(entities))


def extract_numbers(text: str) -> List[Tuple[float, str]]:
    """
    Extract numeric values with their units from text.
    
    Args:
        text: Input text
        
    Returns:
        List of (value, unit) tuples
    """
    results = []
    for match in NUMERIC_PATTERN.finditer(text):
        number_str = match.group(1).replace(',', '')
        unit = match.group(2) or ""
        try:
            value = float(number_str)
            results.append((value, unit.lower()))
        except ValueError:
            continue
    return results


def extract_dates(text: str) -> List[datetime]:
    """
    Extract dates from text.
    
    Args:
        text: Input text
        
    Returns:
        List of datetime objects
    """
    dates = []
    for match in DATE_PATTERN.finditer(text):
        try:
            parsed = date_parser.parse(match.group(0), fuzzy=True)
            dates.append(parsed)
        except (ValueError, TypeError):
            continue
    return dates


def has_numeric_content(text: str) -> bool:
    """Check if text contains numeric information."""
    return bool(NUMERIC_PATTERN.search(text))


def has_temporal_content(text: str) -> bool:
    """Check if text contains temporal/date information."""
    return bool(DATE_PATTERN.search(text))


def calculate_word_overlap(text1: str, text2: str) -> float:
    """
    Calculate word overlap coefficient between two texts.
    
    Args:
        text1: First text
        text2: Second text
        
    Returns:
        Overlap coefficient (0.0 to 1.0)
    """
    words1 = set(extract_keywords(text1.lower()))
    words2 = set(extract_keywords(text2.lower()))
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    min_size = min(len(words1), len(words2))
    
    return len(intersection) / min_size if min_size > 0 else 0.0


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.
    
    Args:
        text: Input text
        
    Returns:
        Normalized text
    """
    # Lowercase
    text = text.lower()
    # Remove extra whitespace
    text = ' '.join(text.split())
    # Remove punctuation except periods
    text = re.sub(r'[^\w\s.]', '', text)
    return text


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
    
    Args:
        text: Input text
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]


def find_contradictions(text1: str, text2: str) -> List[str]:
    """
    Find potential contradictions between two texts.
    Uses simple keyword and negation analysis.
    
    Args:
        text1: First text
        text2: Second text
        
    Returns:
        List of contradiction descriptions
    """
    contradictions = []
    
    # Check for negation patterns
    negation_words = {'not', 'never', 'no', "n't", 'false', 'wrong', 'incorrect', 'untrue'}
    
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    # Simple check: if one has negation and other doesn't for same topic
    neg_in_1 = bool(words1 & negation_words)
    neg_in_2 = bool(words2 & negation_words)
    
    if neg_in_1 != neg_in_2:
        # Check if they're discussing similar topics
        overlap = calculate_word_overlap(text1, text2)
        if overlap > 0.3:
            contradictions.append("Potential negation conflict detected between sources")
    
    # Check for conflicting numbers
    nums1 = extract_numbers(text1)
    nums2 = extract_numbers(text2)
    
    for (val1, unit1) in nums1:
        for (val2, unit2) in nums2:
            if unit1 and unit1 == unit2 and abs(val1 - val2) / max(val1, val2) > 0.1:
                contradictions.append(f"Conflicting values: {val1} {unit1} vs {val2} {unit2}")
    
    return contradictions
