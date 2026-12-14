from app.constants.constants import EmbeddingModel
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingService(Embeddings):
    """Generate normalized embeddings"""

    def __init__(self) -> None:
        self.model = HuggingFaceEmbeddings(
            model_name=EmbeddingModel.MODEL_NAME,
            encode_kwargs={
                "normalize_embeddings": True,
            },
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple text chunks"""
        return self.model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""

        return self.model.embed_query(text)
