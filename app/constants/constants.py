from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GeminiChatModel(str, Enum):
    """Available Gemini chat models."""

    MODEL_NAME = "gemini-3.5-flash-lite"


class EmbeddingModel(str, Enum):
    """Available embedding models."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RerankingModel(str, Enum):
    """Available reranking models."""

    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class ApplicationPaths:
    """Manages application-level directory paths."""

    BASE_DIRECTORY = Path(__file__).resolve().parent.parent.parent

    PDF_DIRECTORY = BASE_DIRECTORY / "app" / "product_details"


class LLMConfig(BaseModel):
    """Stores and validates LLM configuration settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: GeminiChatModel = GeminiChatModel.MODEL_NAME

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class EmbeddingConfig(BaseModel):
    """Stores embedding model configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: EmbeddingModel = EmbeddingModel.MODEL_NAME


class RetrievalConfig(BaseModel):
    """Stores document retrieval and reranking configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=5, gt=0)

    reranking_enabled: bool = True

    candidate_multiplier: int = Field(default=3, ge=1)

    reranking_model: RerankingModel = RerankingModel.MODEL_NAME


MAX_UPLOAD_SIZE = 50 * 1024 * 1024
MAX_EXTRACTED_SIZE = 200 * 1024 * 1024
MAX_ZIP_FILES = 100

AgentName = Literal["order", "cancellation", "enquiry"]
VALID_AGENTS = {"order", "cancellation", "enquiry"}

AgentFramework = Literal["langchain", "langgraph"]
VALID_FRAMEWORKS = {"langchain", "langgraph"}
