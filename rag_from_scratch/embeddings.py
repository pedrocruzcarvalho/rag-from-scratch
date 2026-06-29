"""Embedding model wrapper."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Turn text into dense vectors with a local sentence-transformer model."""

    def __init__(self, model_name: str) -> None:
        """Load the embedding model by name."""

        self.model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        """Return the vector size produced by this embedding model."""

        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("Could not determine embedding dimension")
        return dimension

    @property
    def max_sequence_length(self) -> int:
        """Return the maximum token length the model embeds without truncation."""

        return int(self.model.max_seq_length)

    def count_tokens(self, text: str) -> int:
        """Count tokens with the same tokenizer used by the embedding model."""

        return len(self.model.tokenizer.encode(text, add_special_tokens=False))

    def tail_text(self, text: str, token_count: int) -> str:
        """Return the final tokens of a text decoded back into readable text."""

        if token_count <= 0:
            return ""

        token_ids = self.model.tokenizer.encode(text, add_special_tokens=False)
        tail_ids = token_ids[-token_count:]
        return self.model.tokenizer.decode(
            tail_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts as normalized vectors for cosine similarity search."""

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 8,
        )
        return vectors.tolist()
