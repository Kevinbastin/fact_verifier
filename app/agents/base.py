"""
Base agent class for the multi-agent pipeline.
"""

from abc import ABC, abstractmethod
from typing import TypeVar, Generic, Any
import logging

InputT = TypeVar('InputT')
OutputT = TypeVar('OutputT')


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for all agents in the verification pipeline.
    
    Each agent processes a specific type of input and produces output.
    Agents are designed to be stateless and can be reused.
    """
    
    def __init__(self, name: str = None, description: str = None):
        """
        Initialize the agent.
        
        Args:
            name: Human-readable name for the agent
            description: Description of what the agent does
        """
        self.name = name or self.__class__.__name__
        self.description = description or "No description provided"
        self.logger = logging.getLogger(f"agent.{self.name}")
    
    @abstractmethod
    async def process(self, input_data: InputT) -> OutputT:
        """
        Process input and return output.
        
        Args:
            input_data: Input data for the agent
            
        Returns:
            Processed output
        """
        pass
    
    async def __call__(self, input_data: InputT) -> OutputT:
        """Allow calling agent as a function."""
        self.logger.info(f"Processing input with {self.name}")
        try:
            result = await self.process(input_data)
            self.logger.info(f"{self.name} completed successfully")
            return result
        except Exception as e:
            self.logger.error(f"{self.name} failed: {e}")
            raise
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
