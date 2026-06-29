"""Interactive command-line chatbot for grounded RAG conversations."""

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
from rag_from_scratch.qdrant_store import QdrantVectorStore, SearchResult


def main() -> None:
    """Start a terminal chat session that remembers previous turns."""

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

    history: list[dict[str, str]] = []
    print("RAG chatbot ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            state = chatbot.ask(question=question, history=history)
        except RuntimeError as exc:
            print(f"\nError: {exc}\n")
            continue

        answer = state["answer"]
        print(f"\nBot: {answer}\n")

        if args.show_chunks:
            print_retrieved_chunks(state["context"])

        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the chat loop."""

    parser = argparse.ArgumentParser(description="Chat with the indexed documents.")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--anthropic-model", default=ANTHROPIC_MODEL)
    parser.add_argument("--max-tokens", type=int, default=ANTHROPIC_MAX_TOKENS)
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print the chunks used for each answer.",
    )
    return parser.parse_args()


def ensure_anthropic_key() -> None:
    """Fail early with a helpful message if the Anthropic key is missing."""

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Add it to .env or set it in your shell."
        )


def print_retrieved_chunks(results: list[SearchResult]) -> None:
    """Print retrieved chunks and scores for debugging the RAG step."""

    print("Retrieved chunks")
    print("----------------")
    for index, result in enumerate(results, start=1):
        print(f"[{index}] score={result.score:.3f} source={result.title}")
        print(result.text)
        print()


if __name__ == "__main__":
    main()
