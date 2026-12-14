import uuid

from qdrant_client import QdrantClient, models
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from app.retrieval.bm25_retriever import BM25Retriever


class QdrantStore:
    """Store LangChain documents and embeddings in Qdrant."""

    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        collection_name: str,
        embedding_dimension: int,
    ) -> None:
        """Initialize Qdrant and create the collection if needed."""

        self.client = client
        self.embeddings = embeddings
        self.collection_name = collection_name

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=embedding_dimension,
                        distance=models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    ),
                },
            )

        else:
            collection = self.client.get_collection(collection_name)
            vectors = collection.config.params.vectors
            sparse_vectors = collection.config.params.sparse_vectors

            if (
                not isinstance(vectors, dict)
                or "dense" not in vectors
                or sparse_vectors is None
                or "bm25" not in sparse_vectors
            ):
                raise RuntimeError(
                    "The existing Qdrant collection is missing the dense or bm25 "
                    "vector configuration required for hybrid search."
                )

    def add_documents(
        self,
        documents: list[Document],
        ids: list[str],
    ) -> None:
        """Generate embeddings and upsert documents into Qdrant."""

        if len(documents) != len(ids):
            raise ValueError("Documents and IDs must have the same length")

        texts = [document.page_content for document in documents]

        vectors = self.embeddings.embed_documents(texts)

        points = []

        for document, chunk_id, vector in zip(documents, ids, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

            payload = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": vector,
                        "bm25": BM25Retriever.embed(document.page_content),
                    },
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
