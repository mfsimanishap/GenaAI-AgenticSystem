from functools import lru_cache
from pathlib import Path

from app.config.config import settings
from app.constants.constants import ApplicationPaths, RetrievalConfig
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import DocumentIngestion
from app.ingestion.indexing_service import IndexingService
from app.retrieval.hybrid_retriver import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.retrieval_service import RetrievalService
from app.vector_store.qdrant_client import create_qdrant_client
from app.vector_store.qdrant_store import QdrantStore


class RagService:
    """Coordinates PDF ingestion, indexing and retrieval."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        document_ingestion: DocumentIngestion,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.document_ingestion = document_ingestion

    def index_pdf_directory(
        self,
        directory: Path | None = None,
    ) -> int:
        """Index all PDFs in a directory and return total chunks indexed."""

        pdf_directory = Path(directory or ApplicationPaths.PDF_DIRECTORY)

        if not pdf_directory.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {pdf_directory}")

        total_chunks = 0

        for pdf_file in sorted(pdf_directory.rglob("*.pdf")):
            total_chunks += self.document_ingestion.process_document(
                file_path=pdf_file,
                document_id=pdf_file.stem,
                filename=pdf_file.name,
            )

        return total_chunks

    def retrieve(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Retrieve relevant chunks for a product enquiry."""

        return self.retrieval_service.retrieve(
            question=question,
            document_id=document_id,
            top_k=top_k,
        )


@lru_cache(maxsize=1)
def get_rag_service() -> RagService:
    """Build and return the shared RAG service."""

    embedding_service = EmbeddingService()
    qdrant_client = create_qdrant_client()

    qdrant_store = QdrantStore(
        client=qdrant_client,
        embeddings=embedding_service,
        collection_name=settings.QDRANT_COLLECTION,
        embedding_dimension=384,
    )

    retrieval_config = RetrievalConfig()

    hybrid_retriever = HybridRetriever(
        qdrant_client=qdrant_client,
        embedding_service=embedding_service,
    )

    retrieval_service = RetrievalService(
        hybrid_retriever=hybrid_retriever,
        reranker=Reranker(retrieval_config),
        config=retrieval_config,
    )

    document_ingestion = DocumentIngestion(
        indexing_service=IndexingService(
            vector_store=qdrant_store,
        )
    )

    return RagService(
        retrieval_service=retrieval_service,
        document_ingestion=document_ingestion,
    )
