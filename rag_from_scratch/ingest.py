"""Index local documents into Qdrant."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_from_scratch.config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    DEFAULT_DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from rag_from_scratch.documents import chunk_documents, load_documents
from rag_from_scratch.embeddings import EmbeddingModel
from rag_from_scratch.qdrant_store import QdrantVectorStore


def main() -> None:
    """Load documents, create embeddings, and store them in Qdrant."""

    args = parse_args()
    documents_dir = Path(args.documents)

    documents = load_documents(documents_dir)
    if not documents:
        raise SystemExit(f"No .md or .txt documents found in {documents_dir}")

    embedding_model = EmbeddingModel(args.embedding_model)
    if args.chunk_size_tokens > embedding_model.max_sequence_length:
        raise SystemExit(
            "Chunk size is larger than the embedding model can read without "
            f"truncation. Requested {args.chunk_size_tokens}, but "
            f"{args.embedding_model} supports {embedding_model.max_sequence_length}."
        )

    chunks = chunk_documents(
        documents,
        chunk_size_tokens=args.chunk_size_tokens,
        chunk_overlap_tokens=args.chunk_overlap_tokens,
        count_tokens=embedding_model.count_tokens,
        tail_text=embedding_model.tail_text,
    )
    print(
        f"Loaded {len(documents)} documents and created {len(chunks)} "
        f"chunks of up to {args.chunk_size_tokens} tokens."
    )

    vectors = embedding_model.encode([chunk.embedding_text for chunk in chunks])

    store = QdrantVectorStore(url=args.qdrant_url, collection_name=args.collection)
    if args.reset:
        store.recreate_collection(vector_size=embedding_model.dimension)
    else:
        store.create_collection_if_missing(vector_size=embedding_model.dimension)

    store.upsert_chunks(chunks=chunks, vectors=vectors)
    print(f"Indexed {len(chunks)} chunks into Qdrant collection '{args.collection}'.")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for ingestion."""

    parser = argparse.ArgumentParser(description="Index documents into Qdrant.")
    parser.add_argument("--documents", default=str(DEFAULT_DOCUMENTS_DIR))
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--chunk-size-tokens", type=int, default=CHUNK_SIZE_TOKENS)
    parser.add_argument("--chunk-overlap-tokens", type=int, default=CHUNK_OVERLAP_TOKENS)
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the Qdrant collection before indexing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
