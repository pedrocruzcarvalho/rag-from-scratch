"""Ask questions against the indexed Qdrant collection."""

from __future__ import annotations

import argparse
import os

from rag_from_scratch.config import (
    ANTHROPIC_MAX_TOKENS,
    ANTHROPIC_MODEL,
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
)
from rag_from_scratch.embeddings import EmbeddingModel
from rag_from_scratch.graph import RagChatbot
from rag_from_scratch.qdrant_store import QdrantVectorStore


def main() -> None:
    """Embed a question, retrieve matching chunks, and print an answer."""

    args = parse_args()
    ensure_anthropic_key()

    embedding_model = EmbeddingModel(args.embedding_model)
    store = QdrantVectorStore(url=args.qdrant_url, collection_name=args.collection)
    chatbot = RagChatbot(
        embedding_model=embedding_model,
        store=store,
        anthropic_model=args.anthropic_model,
        anthropic_max_tokens=args.max_tokens,
        top_k=args.top_k,
    )
    try:
        state = chatbot.ask(question=args.question, history=[])
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print("\nAnswer")
    print("------")
    print(state["answer"])

    if args.show_chunks:
        print("\nRetrieved chunks")
        print("----------------")
        for index, result in enumerate(state["context"], start=1):
            print(f"[{index}] score={result.score:.3f} source={result.title}")
            print(result.text)
            print()


def parse_args() -> argparse.Namespace:
    """Parse command-line options for question answering."""

    parser = argparse.ArgumentParser(description="Ask a question using RAG.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--anthropic-model", default=ANTHROPIC_MODEL)
    parser.add_argument("--max-tokens", type=int, default=ANTHROPIC_MAX_TOKENS)
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print the raw chunks returned by vector search.",
    )
    return parser.parse_args()


def ensure_anthropic_key() -> None:
    """Fail early with a helpful message if the Anthropic key is missing."""

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Add it to .env or set it in your shell."
        )


if __name__ == "__main__":
    main()
