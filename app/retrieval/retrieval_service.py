import logging

from app.constants.constants import RetrievalConfig
from app.retrieval.hybrid_retriver import HybridRetriever
from app.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


class RetrievalService:
    """Coordinates document retrieval and reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        """
        Initialize the retrieval service.

        Args:
            hybrid_retriever: Handles hybrid document search.
            reranker: Ranks retrieved document chunks.
            config: Retrieval configuration.
        """
        self.config = config or RetrievalConfig()
        self.hybrid_retriever = hybrid_retriever

        self.reranker = reranker if self.config.reranking_enabled else None

    def retrieve(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Retrieve relevant document chunks and optionally rerank them.

        Args:
            question: User's search question.
            document_id: Optional document ID filter.
            top_k: Maximum number of final chunks to return.

        Returns:
            list[dict]: Ranked document chunks.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        final_limit = top_k if top_k is not None else self.config.top_k

        if final_limit <= 0:
            raise ValueError("top_k must be greater than zero.")

        candidate_limit = (
            final_limit * self.config.candidate_multiplier
            if self.reranker is not None
            else final_limit
        )

        retrieved_chunks = self.hybrid_retriever.search(
            question=question,
            document_id=document_id,
            limit=candidate_limit,
        )

        if not retrieved_chunks:
            logger.info("No document chunks retrieved.")
            return []

        if self.reranker is not None:
            return self.reranker.rerank(
                question=question,
                chunks=retrieved_chunks,
                top_k=final_limit,
            )

        return retrieved_chunks[:final_limit]
