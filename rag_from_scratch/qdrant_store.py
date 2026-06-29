"""Small Qdrant adapter used by the ingestion and query scripts."""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client import models

from rag_from_scratch.documents import Chunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk plus its similarity score."""

    score: float
    text: str
    title: str
    source: str
    chunk_index: int


class QdrantVectorStore:
    """Store document chunks in Qdrant and run nearest-neighbor search."""

    def __init__(self, url: str, collection_name: str) -> None:
        """Create a client for a Qdrant HTTP endpoint."""

        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

    def recreate_collection(self, vector_size: int) -> None:
        """Delete and create the collection with the expected vector size."""

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def create_collection_if_missing(self, vector_size: int) -> None:
        """Create the collection unless it already exists."""

        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        batch_size: int = 64,
    ) -> None:
        """Upload chunk vectors and metadata to Qdrant in small batches."""

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = vectors[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=chunk.id,
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "title": chunk.title,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk, vector in zip(batch_chunks, batch_vectors)
            ]
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        """Find the chunks whose vectors are closest to the query vector."""

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                SearchResult(
                    score=point.score,
                    text=str(payload.get("text", "")),
                    title=str(payload.get("title", "")),
                    source=str(payload.get("source", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )

        return results
