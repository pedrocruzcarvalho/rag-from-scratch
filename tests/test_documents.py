from pathlib import Path

from rag_from_scratch.documents import Document, chunk_documents, chunk_text_by_tokens


def count_tokens(text: str) -> int:
    """Count test tokens with whitespace so tests stay lightweight."""

    return len(text.split())


def tail_text(text: str, token_count: int) -> str:
    """Return the last whitespace tokens for testing overlap behavior."""

    return " ".join(text.split()[-token_count:])


def test_chunk_text_by_tokens_uses_token_overlap() -> None:
    chunks = chunk_text_by_tokens(
        "one two three four five six",
        chunk_size_tokens=4,
        chunk_overlap_tokens=2,
        count_tokens=count_tokens,
        tail_text=tail_text,
    )

    assert chunks == [
        "one two three four",
        "three four\n\nfive six",
    ]


def test_chunk_text_by_tokens_respects_paragraph_boundaries() -> None:
    chunks = chunk_text_by_tokens(
        "# Title\n\nFirst paragraph has context.\n\nSecond paragraph stays readable.",
        chunk_size_tokens=20,
        chunk_overlap_tokens=3,
        count_tokens=count_tokens,
        tail_text=tail_text,
    )

    assert chunks == [
        "# Title\n\nFirst paragraph has context.\n\nSecond paragraph stays readable."
    ]


def test_chunk_documents_preserves_source_metadata() -> None:
    fake_path = Path("example.md")
    document = Document(
        title="Example",
        path=fake_path,
        text="alpha beta gamma delta",
    )

    chunks = chunk_documents(
        [document],
        chunk_size_tokens=3,
        chunk_overlap_tokens=1,
        count_tokens=count_tokens,
        tail_text=tail_text,
    )

    assert len(chunks) == 2
    assert chunks[0].title == "Example"
    assert chunks[0].source == str(fake_path)
    assert "Document title: Example" in chunks[0].embedding_text
    assert "Source name: example" in chunks[0].embedding_text
