from sentence_transformers import CrossEncoder

from app.constants.constants import RetrievalConfig


class Reranker:
    """Reranks retrieved document chunks using a CrossEncoder model."""

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        """
        Initialize the reranker with the configured CrossEncoder model.

        Args:
            config: Retrieval configuration. Uses default settings if omitted.
        """
        self.config = config or RetrievalConfig()
        self.model = CrossEncoder(self.config.reranking_model.value)

    def rerank(
        self,
        question: str,
        chunks: list[dict],
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Rerank retrieved document chunks based on query relevance.

        Args:
            question: User's search question.
            chunks: Retrieved document chunks containing text.
            top_k: Maximum number of chunks to return.

        Returns:
            list[dict]: Top-ranked document chunks with reranking scores.
        """
        if not question.strip() or not chunks:
            return []

        result_limit = top_k if top_k is not None else self.config.top_k

        if result_limit <= 0:
            return []

        candidates = [
            (chunk, text) for chunk in chunks if (text := chunk.get("text", "")).strip()
        ]

        if not candidates:
            return []

        pairs = [(question, text) for _, text in candidates]

        scores = self.model.predict(pairs)

        reranked_chunks = []

        for (chunk, _), score in zip(candidates, scores):
            reranked_chunk = {
                **chunk,
                "rerank_score": float(score),
            }

            reranked_chunks.append(reranked_chunk)

        reranked_chunks.sort(
            key=lambda chunk: chunk["rerank_score"],
            reverse=True,
        )

        return reranked_chunks[:result_limit]
