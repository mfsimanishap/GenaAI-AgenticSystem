from qdrant_client import QdrantClient

from app.config.config import settings


def create_qdrant_client() -> QdrantClient:
    """Create a Qdrant client using application settings."""

    return QdrantClient(url=settings.QDRANT_URL)
