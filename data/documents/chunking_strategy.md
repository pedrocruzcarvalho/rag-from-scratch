# Chunking Strategy

Chunking is the process of splitting source documents into smaller pieces before embedding them. It is one of the most important design choices in a RAG system because retrieval quality depends heavily on what each vector represents.

This project uses structure-aware token chunking. It first detects Markdown-like boundaries such as headings, paragraphs, and list items. Then it packs those units into chunks up to a token limit. If a paragraph is too large, it falls back to sentence splitting. If one sentence is still too large, it falls back to word groups.

## Why Not Split By Words Only

Splitting by words is easy to implement, but it ignores how embedding models actually process text. Embedding models receive tokens, not words. One word may become one token, multiple tokens, or sometimes part of a token depending on the tokenizer. A word-based limit can accidentally create chunks that are too large for the model.

Word-only splitting can also cut through important structure. If a heading is separated from the paragraph it describes, the chunk may lose meaning. If a list is split in the middle, the retrieved text may be harder for the generator to use.

## Why Token Limits Matter

Embedding models have maximum sequence lengths. Text beyond that limit may be truncated by the model. Truncation is dangerous because the application may think it embedded a whole chunk, while the model only saw part of it. This project checks the configured chunk size against the embedding model limit during ingestion.

The default chunk size is 400 tokens with an overlap of 80 tokens. This is intentionally simple and conservative. It is large enough to keep paragraphs together but small enough to avoid huge noisy chunks.

## Why Overlap Helps

Overlap repeats a small part of the previous chunk at the start of the next chunk. This reduces boundary problems. If an important concept appears at the end of one chunk and the explanation continues in the next, overlap gives both chunks enough context to be useful.

Overlap is not free. Too much overlap creates duplicate information, increases storage, and can make retrieval results repetitive. A practical starting point is 10 to 25 percent of the chunk size.

## How To Tune Chunking

Tune chunking by looking at retrieved chunks, not by guessing. Ask representative questions and inspect `--show-chunks`. If retrieved chunks are too broad, reduce chunk size. If answers lack surrounding context, increase chunk size or overlap. If chunks repeat too much, reduce overlap. If retrieval misses obvious answers, check whether the source document was indexed and whether the question vocabulary matches the document vocabulary.

In interviews, a strong answer is to say that chunking is empirical. There is no universally perfect chunk size. The best settings depend on the document type, embedding model, query style, and answer requirements.
