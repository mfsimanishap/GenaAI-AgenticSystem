from qdrant_client import models


class BM25Retriever:
    """Create Qdrant-native BM25 inference docuemnts"""

    @staticmethod
    def embed(text: str) -> models.Document:
        return models.Document(text=text, model="Qdrant/bm25")
