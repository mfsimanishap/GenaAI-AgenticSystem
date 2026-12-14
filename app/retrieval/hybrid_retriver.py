from qdrant_client import QdrantClient, models

from app.config.config import settings
from app.retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:
    """Use Qdrant native dense and sparse search with RRF."""

    def __init__(
        self,
        qdrant_client: QdrantClient,
        embedding_service,
    ) -> None:
        self.qdrant_client = qdrant_client
        self.embedding_service = embedding_service

    def search(
        self,
        question: str,
        document_id: str | None = None,
        limit: int = 5,
    ) -> list[dict]:
        candidate_limit = limit * 2
        query_filter = None

        if document_id:
            query_filter = models.Filter(
                should=[
                    models.FieldCondition(
                        key="metadata.document_id",
                        match=models.MatchValue(value=document_id),
                    ),
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    ),
                ]
            )

        dense_vector = self.embedding_service.embed_query(question)
        sparse_vector = BM25Retriever.embed(question)

        results = self.qdrant_client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    filter=query_filter,
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    filter=query_filter,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        chunks = []
        for point in results.points:
            payload = point.payload or {}
            metadata = payload.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {
                    key: value
                    for key, value in payload.items()
                    if key not in {"text", "page_content"}
                }

            chunks.append(
                {
                    "id": str(point.id),
                    "text": payload.get("page_content") or payload.get("text", ""),
                    "metadata": metadata,
                    "score": float(point.score),
                }
            )

        return chunks
