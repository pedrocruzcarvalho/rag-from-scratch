# Interview Talking Points

This project is intentionally small so the architecture is easy to explain. The ingestion script loads documents, chunks them, embeds each chunk, and upserts the vectors into Qdrant. The chatbot embeds the question, performs vector search, and asks Claude to answer only from the retrieved context.

The most important interview story is that the project separates indexing from querying. Indexing prepares the knowledge base. Querying uses the existing index. The chatbot does not re-ingest the documents on every question. It only embeds the current question and searches the vectors already stored in Qdrant.

## Explaining The Architecture

A clear explanation is:

1. Documents live in `data/documents`.
2. `ingest.py` loads and chunks those files.
3. `embeddings.py` turns chunks into vectors using a local model.
4. `qdrant_store.py` stores vectors and payloads in Qdrant.
5. `graph.py` defines a LangGraph flow with retrieve and answer steps.
6. `claude.py` asks Claude Haiku to answer using only retrieved context.
7. `chat.py` runs an interactive loop and keeps recent conversation memory.

This is a good interview project because each moving part is visible. It does not hide everything inside a hosted RAG product or a large framework. The code is small enough to inspect, but it includes realistic pieces: chunking, vector search, metadata, source display, conversation history, and observability.

## Good Discussion Points

Chunk size changes retrieval quality. Large chunks preserve context but can include unrelated facts. Small chunks are more precise but can lose important surrounding information. This project chunks by document structure and tokens, which is better than splitting only by raw word count.

The same embedding model must be used for documents and questions. If the documents were indexed with one embedding model and the questions are embedded with a different model, the vectors may live in incompatible semantic spaces. Even when the vector size is the same, retrieval quality can break.

Metadata is stored with every vector. Metadata makes it possible to show sources, filter results, debug retrieval behavior, and build citations. Without metadata, Qdrant could return vectors, but the application would not know which document text they represent.

LangSmith is useful because it shows the runtime flow. Instead of only seeing the final answer, you can inspect the retrieval query, the chunks Qdrant returned, and the prompt sent to Claude. This makes failures much easier to diagnose.

## Reasonable Production Upgrades

A production version could add a FastAPI or web UI layer, authenticated document upload, background indexing jobs, document deletion, incremental re-indexing, chunk versioning, hybrid search, reranking, evaluation datasets, persistent chat history, and richer source citations.

The first upgrade I would add is evaluation. A small set of questions with expected source documents can reveal whether chunking and retrieval are improving or getting worse. The second upgrade would be reranking, because dense vector search often retrieves broadly relevant chunks, while reranking can improve the final ordering.
