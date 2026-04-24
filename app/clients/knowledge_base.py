"""
Built-in knowledge base for common facts and debunked myths.
Provides baseline evidence when external APIs are unavailable.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid
import re

from ..models.claim import Evidence, SourceType


# Common facts and debunked myths knowledge base
KNOWLEDGE_BASE = {
    "eiffel tower": {
        "facts": [
            "The Eiffel Tower is 330 meters (1,083 feet) tall including antennas.",
            "It is located on the Champ de Mars in Paris, France.",
            "It was built in 1889 for the World's Fair.",
            "It was named after engineer Gustave Eiffel.",
            "It is the most-visited paid monument in the world.",
        ]
    },
    "mount everest": {
        "facts": [
            "Mount Everest is the tallest mountain on Earth at 8,849 meters (29,032 feet) above sea level.",
            "It is located in the Himalayas on the border between Nepal and Tibet.",
            "It was first summited in 1953 by Edmund Hillary and Tenzing Norgay.",
        ]
    },
    "python": {
        "facts": [
            "Python programming language was first released in 1991.",
            "It was created by Guido van Rossum.",
            "Python is named after Monty Python's Flying Circus.",
            "Python 2.0 was released in 2000, and Python 3.0 in 2008.",
        ]
    },
    "moon": {
        "facts": [
            "The Moon orbits Earth approximately every 27.3 days.",
            "The average distance from Earth to the Moon is 384,400 km.",
            "The Moon is Earth's only natural satellite.",
            "The Moon is NOT made of cheese - it is composed of rock and dust.",
        ]
    },
    "moon landing": {
        "facts": [
            "The Apollo 11 moon landing on July 20, 1969 was a real historical event.",
            "Neil Armstrong was the first person to walk on the Moon.",
            "The moon landing was NOT faked - it has been verified by multiple independent sources.",
            "Moon landing conspiracy theories have been thoroughly debunked by scientists.",
            "Physical evidence of the Apollo missions includes lunar samples and retroreflectors left on the Moon.",
            "Multiple countries including the Soviet Union (US rival at the time) confirmed the moon landing.",
        ]
    },
    "apollo": {
        "facts": [
            "The Apollo 11 mission successfully landed humans on the Moon on July 20, 1969.",
            "Apollo moon landings were real events confirmed by independent verification.",
            "Claims that the moon landing was faked are FALSE and have been debunked.",
        ]
    },
    "earth shape": {
        "facts": [
            "The Earth is an oblate spheroid (roughly spherical) shape.",
            "The Earth is NOT flat - this has been proven by science for centuries.",
            "Flat Earth claims are FALSE and contradicted by overwhelming evidence.",
            "Images from space, physics, and navigation all confirm Earth is spherical.",
        ]
    },
    "flat earth": {
        "facts": [
            "The flat Earth theory is FALSE - Earth is actually spherical.",
            "Flat Earth claims have been debunked by science for centuries.",
            "Earth's curvature has been measured and photographed extensively.",
        ]
    },
    "vaccines": {
        "facts": [
            "Vaccines do NOT cause autism - this claim has been thoroughly debunked.",
            "The fraudulent study linking vaccines to autism was retracted.",
            "Vaccines are safe and effective at preventing diseases.",
            "Vaccine safety is continuously monitored by health organizations worldwide.",
        ]
    },
    "earth": {
        "facts": [
            "Earth's population reached 8 billion in November 2022.",
            "Earth is approximately 4.5 billion years old.",
            "Earth is the third planet from the Sun.",
            "Earth's diameter is about 12,742 km.",
        ]
    },
    "sun": {
        "facts": [
            "The Sun is about 4.6 billion years old.",
            "The Sun is approximately 150 million km from Earth.",
            "The Sun's surface temperature is about 5,500°C.",
            "The Sun is a yellow dwarf star.",
        ]
    },
    "india": {
        "facts": [
            "India has a population of approximately 1.4 billion people.",
            "India became the world's most populous country in 2023.",
            "The capital of India is New Delhi.",
            "India gained independence on August 15, 1947.",
        ]
    },
    "china": {
        "facts": [
            "China has a population of approximately 1.4 billion people.",
            "China was the world's most populous country until 2023 when India surpassed it.",
            "The capital of China is Beijing.",
            "China is the world's second-largest economy.",
        ]
    },
    "usa": {
        "facts": [
            "The United States has a population of approximately 330 million.",
            "The capital is Washington D.C.",
            "The USA gained independence in 1776.",
            "The USA is the world's largest economy.",
        ]
    },
    "water": {
        "facts": [
            "Water freezes at 0 degrees Celsius (32°F) at standard pressure.",
            "Water boils at 100 degrees Celsius (212°F) at standard pressure.",
            "Water is composed of hydrogen and oxygen (H2O).",
        ]
    },
    "covid": {
        "facts": [
            "COVID-19 is a real disease caused by the SARS-CoV-2 virus.",
            "COVID-19 vaccines have been proven safe and effective.",
            "COVID-19 was NOT created in a lab - evidence points to natural origin.",
        ]
    },
    "climate change": {
        "facts": [
            "Climate change is real and primarily caused by human activities.",
            "97% of climate scientists agree that climate change is human-caused.",
            "Global temperatures have risen significantly since the industrial revolution.",
        ]
    },
}


# Known false claims for better detection
FALSE_CLAIMS = {
    "moon landing fake": "The moon landing was NOT fake - it happened on July 20, 1969",
    "moon landing hoax": "The moon landing was NOT a hoax - it's verified historical fact",
    "flat earth": "The Earth is NOT flat - it is spherical",
    "vaccines autism": "Vaccines do NOT cause autism - this is debunked",
    "5g covid": "5G does NOT cause or spread COVID-19",
}


class KnowledgeBaseClient:
    """Client that provides evidence from a built-in knowledge base."""
    
    def __init__(self):
        self.source_type = SourceType.KNOWLEDGE_BASE
    
    async def search_and_get_evidence(self, query: str, limit: int = 3) -> List[Evidence]:
        """Search the knowledge base for relevant facts."""
        evidence_list = []
        query_lower = query.lower()
        
        # Check for known false claims first
        for false_pattern, fact in FALSE_CLAIMS.items():
            if all(word in query_lower for word in false_pattern.split()):
                evidence_list.append(Evidence(
                    id=f"kb_{uuid.uuid4().hex[:8]}",
                    source=self.source_type,
                    source_url=None,
                    title="Debunked Claim",
                    snippet=fact,
                    full_text=fact,
                    retrieved_at=datetime.utcnow(),
                    relevance_score=0.95,
                    metadata={
                        "source": "built_in_knowledge_base",
                        "type": "debunked_claim",
                    }
                ))
        
        # Search knowledge base topics
        for topic, data in KNOWLEDGE_BASE.items():
            topic_words = topic.split()
            if any(word in query_lower for word in topic_words):
                facts = data.get("facts", [])
                
                for fact in facts[:limit]:
                    evidence_list.append(Evidence(
                        id=f"kb_{uuid.uuid4().hex[:8]}",
                        source=self.source_type,
                        source_url=None,
                        title=f"Fact about {topic.title()}",
                        snippet=fact,
                        full_text=fact,
                        retrieved_at=datetime.utcnow(),
                        relevance_score=0.85,
                        metadata={
                            "source": "built_in_knowledge_base",
                            "topic": topic,
                        }
                    ))
        
        return evidence_list[:limit]
