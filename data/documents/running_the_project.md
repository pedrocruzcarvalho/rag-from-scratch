# Running The Project

The normal development workflow has four parts: install dependencies, start Qdrant, ingest documents, and run the chatbot.

Dependencies are installed into a Python virtual environment. Qdrant runs in Docker. The source documents live in `data/documents`. The chatbot runs from the terminal and uses the existing Qdrant collection.

## Commands

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start Qdrant in the background:

```powershell
docker compose up -d
```

Index documents:

```powershell
python -m rag_from_scratch.ingest --reset
```

Start the chatbot:

```powershell
python -m rag_from_scratch.chat --show-chunks
```

## When To Re-Ingest

The chatbot does not ingest documents on every question. It reuses the vectors already stored in Qdrant. Run ingestion again only when documents change, chunking settings change, the embedding model changes, or the Qdrant volume was deleted.

`docker compose down` stops Qdrant but keeps the stored vectors. `docker compose down -v` stops Qdrant and deletes the Docker volume containing the vectors.

## Environment Variables

The project reads settings from `.env`. Anthropic requires `ANTHROPIC_API_KEY`. LangSmith tracing requires `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and the correct `LANGSMITH_ENDPOINT` for the user's region.

The real `.env` file is ignored by git. `.env.example` should contain placeholders only. Never commit real API keys.
