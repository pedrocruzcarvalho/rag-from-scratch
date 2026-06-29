"""Claude answer generation constrained to retrieved RAG context."""

from __future__ import annotations

from anthropic import Anthropic
from anthropic import APIConnectionError, AuthenticationError, RateLimitError
from langsmith import traceable

from rag_from_scratch.qdrant_store import SearchResult


SYSTEM_PROMPT = """You are a RAG chatbot for this repository.

Rules:
- Answer only with facts supported by the retrieved context.
- Use the conversation history only to understand follow-up questions.
- Do not use outside knowledge.
- If the retrieved context does not contain the answer, say exactly:
  "I don't know based on the indexed documents."
- Mention source titles when they are useful.
- Keep answers concise and practical.
"""


@traceable(run_type="llm", name="Answer with Claude")
def answer_with_claude(
    question: str,
    history: list[dict[str, str]],
    results: list[SearchResult],
    model: str,
    max_tokens: int,
) -> str:
    """Ask Claude to answer using only retrieved chunks and recent chat history."""

    client = Anthropic()
    prompt = build_grounded_prompt(
        question=question,
        history=history,
        results=results,
    )

    try:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Anthropic rejected ANTHROPIC_API_KEY. Check that your .env contains "
            "a real key from the Anthropic Console, not the placeholder value."
        ) from exc
    except RateLimitError as exc:
        raise RuntimeError(
            "Anthropic rate-limited this request. Try again later or use a key "
            "with available quota."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Anthropic. Check your internet connection and try again."
        ) from exc

    return _text_from_response(response.content).strip()


def build_grounded_prompt(
    question: str,
    history: list[dict[str, str]],
    results: list[SearchResult],
) -> str:
    """Build the user prompt that contains history, retrieved context, and question."""

    return "\n\n".join(
        [
            "Conversation history:",
            _format_history(history),
            "Retrieved context:",
            _format_results(results),
            "Current question:",
            question,
            "Answer using only the retrieved context.",
        ]
    )


def _format_history(history: list[dict[str, str]], max_turns: int = 6) -> str:
    """Format recent conversation turns for resolving follow-up questions."""

    if not history:
        return "No previous conversation."

    recent_history = history[-max_turns:]
    lines = [f"{item['role']}: {item['content']}" for item in recent_history]
    return "\n".join(lines)


def _format_results(results: list[SearchResult]) -> str:
    """Format retrieved chunks with source labels for the model."""

    if not results:
        return "No retrieved context."

    formatted_chunks: list[str] = []
    for index, result in enumerate(results, start=1):
        formatted_chunks.append(
            "\n".join(
                [
                    f"[{index}] {result.title} chunk {result.chunk_index}",
                    f"Similarity score: {result.score:.3f}",
                    result.text,
                ]
            )
        )

    return "\n\n".join(formatted_chunks)


def _text_from_response(content_blocks: object) -> str:
    """Extract text blocks from an Anthropic Messages API response."""

    texts: list[str] = []
    for block in content_blocks:
        if getattr(block, "type", None) == "text":
            texts.append(block.text)
    return "\n".join(texts)
