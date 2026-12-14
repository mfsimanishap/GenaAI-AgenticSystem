from langchain_core.documents import Document


class IndexingService:
    def __init__(self, vector_store) -> None:
        self.vector_store = vector_store

    def index_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        documents = []
        ids = []

        for chunk in chunks:
            text = chunk.get("text")
            metadata = chunk.get("metadata", {})
            chunk_id = metadata.get("chunk_id")

            if not text or not chunk_id:
                raise ValueError("Each chunk must contain text and a chunk_id")

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )

            ids.append(chunk_id)

        self.vector_store.add_documents(
            documents=documents,
            ids=ids,
        )

        return len(documents)
