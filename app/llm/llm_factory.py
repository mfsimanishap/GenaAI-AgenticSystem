import os
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config.config import settings
from app.constants.constants import GeminiChatModel, LLMConfig
from app.llm.base import BaseLLMProvider


class GeminiProvider(BaseLLMProvider):
    """Provide Gemini language model integration."""

    def get_llm(self) -> ChatGoogleGenerativeAI:
        """Create and return the Gemini chat model."""

        if not settings.GEMINI_API_KEY:
            raise ValueError("LLM_API_KEY is not configured")

        llm = ChatGoogleGenerativeAI(
            model=GeminiChatModel.MODEL_NAME.value,
            temperature=LLMConfig().temperature,
            google_api_key=settings.GEMINI_API_KEY,
        )

        return llm
