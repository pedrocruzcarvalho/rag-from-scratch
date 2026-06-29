# Qdrant Notes

Qdrant is an open source vector database. It stores points, where each point has a vector and an optional payload. The vector is used for similarity search. The payload stores metadata such as text, title, source path, tenant id, tags, document id, or chunk index.

In this project, Qdrant runs locally in Docker. The dashboard is available at `http://localhost:6333/dashboard` while the container is running. A local Docker instance does not require an API key unless authentication is explicitly enabled. Qdrant Cloud uses API keys because the service is hosted and secured by default.

## Collections

A Qdrant collection is similar to an index or table for vectors with the same dimensionality. If an embedding model produces 384-dimensional vectors, the collection must be configured with vector size 384. The collection also defines the distance metric, such as cosine similarity.

This project stores all demo chunks in one collection named `interview_rag_docs`. Recreating the collection with `python -m rag_from_scratch.ingest --reset` deletes the old vectors and indexes the current files again.

## Points

Each chunk becomes one Qdrant point. A point has an id, a vector, and a payload. The id is a stable UUID derived from the source path and chunk number. The vector is the embedding of the chunk text. The payload stores the original text and metadata needed for debugging and citations.

The payload used by this project includes:

- `text`: the original chunk text
- `title`: the document title
- `source`: the path of the source file
- `chunk_index`: the chunk number inside the document

When you open the Qdrant dashboard and see several cards under the Points tab, each card is one point. The collection is the vector index. The cards are not separate databases.

## Similarity Search

At query time, the user question is embedded into a vector. Qdrant compares that vector with stored chunk vectors using cosine similarity. The highest scoring points are returned as the retrieved context. The score is useful for debugging, but it is not a perfect truth measure. A high score means the text is semantically close to the query according to the embedding model.

This project retrieves the top four chunks by default. Increasing `--top-k` gives Claude more context, but too much context can add noise. A common RAG tuning task is finding the right balance between recall and precision.

## Storage

The Docker Compose file stores Qdrant data in a named Docker volume. That means vectors survive `docker compose down`, but they are deleted by `docker compose down -v`. The vectors are not committed to GitHub. A new developer can rebuild the vector database by running the ingestion command.

Keeping vector storage out of GitHub is usually the right choice. The source documents and ingestion code should be versioned. The generated database can be rebuilt.
