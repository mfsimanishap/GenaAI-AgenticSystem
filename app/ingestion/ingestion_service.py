from pathlib import Path
from typing import Any

from app.ingestion.chunking_service import ChunkingService
from app.ingestion.indexing_service import IndexingService
from app.ingestion.document_loader import load_documents
from app.ingestion.metadata_builder import build_chunk_metadata
from app.ingestion.text_clearner import clean_text


class DocumentIngestion:
    def __init__(
        self,
        indexing_service: IndexingService,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.indexing_service = indexing_service
        self.chunking_service = ChunkingService(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def process_document(self, file_path: Path, document_id: str, filename: str) -> int:
        file_path = Path(file_path)
        pages = load_documents(file_path)

        normalized_pages: list[dict[str, Any]] = []
        for page in pages:
            if isinstance(page, dict):
                text = page.get("text", "")
                page_number = page.get("page_number", page.get("page", 0))
            else:
                text = getattr(page, "page_content", "")
                page_number = getattr(page, "metadata", {}).get("page", 0)

            normalized_pages.append(
                {
                    "text": clean_text(text),
                    "page_number": page_number,
                }
            )

        chunks = self.chunking_service.create_chunks(normalized_pages)

        documents = build_chunk_metadata(
            chunks=chunks,
            document_id=document_id,
            filename=filename,
        )

        self.indexing_service.index_chunks(documents)

        return len(documents)
