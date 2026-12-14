from abc import ABC, abstractmethod
from typing import Any


class BaseLLMProvider(ABC):
    """Base class for all LLM providers."""

    @abstractmethod
    def get_llm(self) -> Any:
        """Create and return an LLM instance."""
        pass
