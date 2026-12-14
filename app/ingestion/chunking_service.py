from langchain_text_splitters import RecursiveCharacterTextSplitter


class ChunkingService:
    """Create overlapping chunks from PDF pages."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def create_chunks(self, pages: list[dict]) -> list[dict]:
        """Split PDF pages into chunks
        Args:

        """
        chunks = []
        for page in pages:
            page_chunks = self.splitter.split_text(page["text"])
            for chunk in page_chunks:
                chunks.append(
                    {
                        "chunk_index": len(chunks),
                        "page_number": page["page_number"],
                        "text": chunk,
                    }
                )
        return chunks
