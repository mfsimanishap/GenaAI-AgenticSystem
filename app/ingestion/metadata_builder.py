def build_chunk_metadata(
    chunks: list[dict],
    document_id: str,
    filename: str,
) -> list[dict]:
    """Add document information and deterministic IDs to chunks."""

    documents = []

    for chunk in chunks:
        chunk_index = chunk["chunk_index"]

        metadata = {
            "document_id": document_id,
            "chunk_id": f"{document_id}_{chunk_index}",
            "filename": filename,
            "chunk_index": chunk_index,
            "page_number": chunk["page_number"],
        }

        documents.append(
            {
                "text": chunk["text"],
                "metadata": metadata,
            }
        )

    return documents
