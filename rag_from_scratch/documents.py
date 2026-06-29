"""Document loading and chunking utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
from uuid import uuid5, NAMESPACE_URL


TokenCounter = Callable[[str], int]
TokenTailBuilder = Callable[[str, int], str]


@dataclass(frozen=True)
class Document:
    """A source document loaded from disk."""

    title: str
    path: Path
    text: str


@dataclass(frozen=True)
class Chunk:
    """A small piece of a document that can be embedded and retrieved."""

    id: str
    text: str
    embedding_text: str
    title: str
    source: str
    chunk_index: int


def load_documents(folder: Path) -> list[Document]:
    """Load markdown and text documents from a folder."""

    documents: list[Document] = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        title = _title_from_text(path, text)
        documents.append(Document(title=title, path=path, text=text))

    return documents


def chunk_documents(
    documents: list[Document],
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    count_tokens: TokenCounter,
    tail_text: TokenTailBuilder,
) -> list[Chunk]:
    """Split documents into structure-aware overlapping token chunks."""

    chunks: list[Chunk] = []
    for document in documents:
        for chunk_index, chunk_text in enumerate(
            chunk_text_by_tokens(
                document.text,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                count_tokens=count_tokens,
                tail_text=tail_text,
            )
        ):
            chunk_id = str(uuid5(NAMESPACE_URL, f"{document.path}:{chunk_index}"))
            source_label = document.path.stem.replace("_", " ").replace("-", " ")
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    embedding_text=build_embedding_text(
                        title=document.title,
                        source_label=source_label,
                        text=chunk_text,
                    ),
                    title=document.title,
                    source=str(document.path),
                    chunk_index=chunk_index,
                )
            )

    return chunks


def build_embedding_text(title: str, source_label: str, text: str) -> str:
    """Add document metadata to the text that will be embedded for retrieval."""

    return "\n\n".join(
        [
            f"Document title: {title}",
            f"Source name: {source_label}",
            text,
        ]
    )


def chunk_text_by_tokens(
    text: str,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    count_tokens: TokenCounter,
    tail_text: TokenTailBuilder,
) -> list[str]:
    """Split text by document structure while respecting a token budget."""

    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be greater than zero")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens cannot be negative")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")

    units = _split_text_units(text)
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []
    has_new_content = False

    for unit in units:
        pieces = _split_large_unit(unit, chunk_size_tokens, count_tokens)
        for piece in pieces:
            candidate = _join_units([*current_units, piece])
            if current_units and count_tokens(candidate) > chunk_size_tokens:
                if has_new_content:
                    chunk = _join_units(current_units)
                    chunks.append(chunk)
                    overlap = tail_text(chunk, chunk_overlap_tokens)
                    current_units = [overlap] if overlap else []
                else:
                    current_units = []
                has_new_content = False

            current_units.append(piece)
            has_new_content = True

    if current_units and has_new_content:
        chunks.append(_join_units(current_units))

    return chunks


def _split_text_units(text: str) -> list[str]:
    """Split markdown-like text into headings, paragraphs, and list lines."""

    units: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            units.append("\n".join(paragraph_lines).strip())
            paragraph_lines.clear()

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            continue

        if _is_standalone_line(stripped):
            flush_paragraph()
            units.append(stripped)
            continue

        paragraph_lines.append(stripped)

    flush_paragraph()
    return units


def _is_standalone_line(line: str) -> bool:
    """Return true for markdown lines that should keep their own boundary."""

    return bool(
        line.startswith("#")
        or re.match(r"^[-*+]\s+", line)
        or re.match(r"^\d+[.)]\s+", line)
    )


def _split_large_unit(
    unit: str,
    chunk_size_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Break oversized paragraphs into sentences, then word groups if needed."""

    if count_tokens(unit) <= chunk_size_tokens:
        return [unit]

    sentence_pieces = _split_sentences(unit)
    packed_sentences = _pack_units(sentence_pieces, chunk_size_tokens, count_tokens)
    final_pieces: list[str] = []

    for piece in packed_sentences:
        if count_tokens(piece) <= chunk_size_tokens:
            final_pieces.append(piece)
        else:
            final_pieces.extend(_split_by_words(piece, chunk_size_tokens, count_tokens))

    return final_pieces


def _split_sentences(text: str) -> list[str]:
    """Split text into sentence-like units while preserving readable text."""

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence for sentence in sentences if sentence]


def _pack_units(
    units: list[str],
    chunk_size_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Pack small units together until the next one would exceed the budget."""

    packed: list[str] = []
    current: list[str] = []

    for unit in units:
        candidate = _join_units([*current, unit])
        if current and count_tokens(candidate) > chunk_size_tokens:
            packed.append(_join_units(current))
            current = [unit]
        else:
            current.append(unit)

    if current:
        packed.append(_join_units(current))

    return packed


def _split_by_words(
    text: str,
    chunk_size_tokens: int,
    count_tokens: TokenCounter,
) -> list[str]:
    """Fallback splitter for a single sentence longer than the token budget."""

    pieces: list[str] = []
    current_words: list[str] = []

    for word in text.split():
        candidate = " ".join([*current_words, word])
        if current_words and count_tokens(candidate) > chunk_size_tokens:
            pieces.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        pieces.append(" ".join(current_words))

    return pieces


def _join_units(units: list[str]) -> str:
    """Join chunk units with blank lines so original boundaries remain visible."""

    return "\n\n".join(unit.strip() for unit in units if unit.strip()).strip()


def _title_from_text(path: Path, text: str) -> str:
    """Use the first markdown heading as a title, falling back to the filename."""

    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("#"):
            return cleaned.lstrip("#").strip()

    return path.stem.replace("_", " ").replace("-", " ").title()
