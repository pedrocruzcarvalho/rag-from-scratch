# RAG From Scratch

Small interview-friendly RAG project using local Qdrant and old-school dense vector search.

The goal is to make every step visible:

1. Load local documents.
2. Split them into structure-aware overlapping token chunks.
3. Embed chunks with a local sentence-transformer model.
4. Store vectors and metadata in Qdrant.
5. Embed a question.
6. Retrieve nearest chunks from Qdrant.
7. Use Claude Haiku to answer only from the retrieved context.
8. Keep recent conversation turns so follow-up questions work.

This demo does not use OpenAI. Qdrant runs locally with Docker and does not need a Qdrant Cloud key. The chatbot uses Anthropic Claude, so `ANTHROPIC_API_KEY` is required for `ask` and `chat`. LangSmith tracing is optional and useful for visualizing the RAG flow.

## Project Structure

```text
rag-from-scratch/
|-- data/documents/              # Sample knowledge base
|-- rag_from_scratch/
|   |-- ask.py                   # Query-time RAG flow
|   |-- chat.py                  # Interactive conversational chatbot
|   |-- claude.py                # Claude prompt and API call
|   |-- config.py                # Environment-driven settings
|   |-- documents.py             # Loading and token-aware chunking
|   |-- embeddings.py            # Sentence-transformer wrapper
|   |-- graph.py                 # LangGraph retrieve -> answer workflow
|   |-- ingest.py                # Index-time RAG flow
|   `-- qdrant_store.py          # Qdrant client wrapper
|-- tests/
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

## Prerequisites

- Python 3.10 or newer
- Docker Desktop

## Step By Step

### 1. Create a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first embedding run downloads `BAAI/bge-small-en-v1.5` from Hugging Face. After that it is cached locally.

### 3. Configure API keys

PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set:

```env
ANTHROPIC_API_KEY=your_real_key_here
```

To enable LangSmith tracing, also set:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key_here
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT=rag-from-scratch
```

If your LangSmith UI URL starts with `https://eu.smith.langchain.com`, use the EU API endpoint:

```env
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

Leave `LANGSMITH_TRACING=false` if you do not want tracing.

You can also set it just for the current PowerShell session:

```powershell
$env:ANTHROPIC_API_KEY="your_real_key_here"
$env:LANGSMITH_TRACING="true"
$env:LANGSMITH_API_KEY="your_langsmith_key_here"
$env:LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
$env:LANGSMITH_PROJECT="rag-from-scratch"
```

### 4. Start Qdrant

```bash
docker compose up -d
```

Open <http://localhost:6333> in your browser. You should see Qdrant version information.

Open <http://localhost:6333/dashboard> to inspect collections, points, payloads, and vectors in the Qdrant web UI.

The compose file binds Qdrant to `127.0.0.1`, which keeps the local dev database off your public network.

### 5. Index the sample documents

```bash
python -m rag_from_scratch.ingest --reset
```

Expected output will look like:

```text
Loaded 8 documents and created 12 chunks of up to 400 tokens.
Indexed 12 chunks into Qdrant collection 'interview_rag_docs'.
```

You do not need to ingest every time. Ingest only when:

- You changed files in `data/documents/`.
- You changed `EMBEDDING_MODEL`.
- You changed chunking settings.
- You deleted the Qdrant volume with `docker compose down -v`.

The `ask` and `chat` commands reuse the existing vectors in Qdrant. They only embed the new user question for search.

After adding or editing documents, always rebuild the collection:

```bash
python -m rag_from_scratch.ingest --reset
```

### 6. Ask a one-shot question

```bash
python -m rag_from_scratch.ask "Do I need a Qdrant API key for this project?" --show-chunks
```

Try a few more:

```bash
python -m rag_from_scratch.ask "What are the steps in a RAG pipeline?"
python -m rag_from_scratch.ask "Why does chunk size matter?"
python -m rag_from_scratch.ask "How would I explain this project in an interview?"
python -m rag_from_scratch.ask "What is a Qdrant point?"
python -m rag_from_scratch.ask "When do I need to run ingestion again?"
python -m rag_from_scratch.ask "What does LangSmith help debug?"
python -m rag_from_scratch.ask "Does this project use OpenAI?"
```

### 7. Start the chatbot

```bash
python -m rag_from_scratch.chat --show-chunks
```

Example conversation:

```text
You: What is Qdrant used for here?
Bot: Qdrant stores the embedded document chunks and returns the nearest chunks for a question.

You: And why do we store metadata with each vector?
Bot: Metadata lets the project show sources, filter results, and debug retrieval behavior.
```

Type `exit` or `quit` to stop.

### 8. Stop Qdrant when you are done

```bash
docker compose down
```

If you also want to delete the stored vectors:

```bash
docker compose down -v
```

### 9. Run tests

```bash
python -m pytest
```

## Configuration

Copy `.env.example` to `.env` if you want to change defaults:

```bash
cp .env.example .env
```

Important settings:

- `QDRANT_URL`: local Qdrant endpoint, default `http://localhost:6333`
- `QDRANT_COLLECTION`: collection name, default `interview_rag_docs`
- `EMBEDDING_MODEL`: local embedding model, default `BAAI/bge-small-en-v1.5`
- `CHUNK_SIZE_TOKENS`: max tokens per chunk, default `400`
- `CHUNK_OVERLAP_TOKENS`: token overlap between neighboring chunks, default `80`
- `ANTHROPIC_API_KEY`: required for the chatbot and one-shot answers
- `ANTHROPIC_MODEL`: Claude model, default `claude-haiku-4-5-20251001`
- `LANGSMITH_TRACING`: set to `true` to send traces to LangSmith
- `LANGSMITH_API_KEY`: required only when LangSmith tracing is enabled
- `LANGSMITH_ENDPOINT`: LangSmith API endpoint; use `https://eu.api.smith.langchain.com` for EU
- `LANGSMITH_PROJECT`: LangSmith project name, default example `rag-from-scratch`

## Chunking Strategy

The chunker uses the embedding model tokenizer, not a simple word count. This matters because embedding models process tokens, and chunks larger than the model limit may be truncated.

The current strategy is:

1. Split documents by markdown structure: headings, paragraphs, and list items.
2. Pack those units into chunks up to `CHUNK_SIZE_TOKENS`.
3. Add `CHUNK_OVERLAP_TOKENS` from the previous chunk so nearby context is not lost.
4. If one paragraph is too large, split it by sentences.
5. If one sentence is still too large, fall back to word groups.

The ingest script checks the embedding model limit before indexing. If you choose a chunk size larger than the model can embed without truncation, it exits with a clear error. To provide even more answer context, increase retrieval breadth with:

```bash
python -m rag_from_scratch.ask "Your question here" --top-k 6 --show-chunks
```

## How Qdrant Fits In

Qdrant stores vectors plus payloads. In this project, each document chunk becomes one Qdrant point:

- `id`: stable chunk id
- `vector`: embedding from the sentence-transformer model
- `payload.text`: original chunk text
- `payload.title`: document title
- `payload.source`: source file path
- `payload.chunk_index`: chunk number inside the source document

The vector is created from an enriched embedding text that includes the document title, source filename, and chunk text. The payload keeps the clean original chunk text for display. This helps retrieval when a question matches a title or filename better than the body text.

When a question comes in, the same embedding model turns it into a vector. Qdrant compares that query vector to stored chunk vectors with cosine similarity and returns the closest matches.

## How LangGraph Fits In

The chatbot uses a tiny LangGraph workflow:

```text
question + recent history
-> retrieve node
-> answer node
-> grounded Claude response
```

The retrieve node embeds a conversation-aware query and searches Qdrant. The answer node sends Claude the retrieved chunks, the current question, and recent conversation history. The system prompt tells Claude to answer only from retrieved context and to say it does not know when the indexed documents do not contain the answer.

## How LangSmith Fits In

LangSmith is optional observability for the chatbot. When enabled, it records traces for the LangGraph run and the custom steps decorated in the code:

- `Build retrieval query`
- `Retrieve from Qdrant`
- `Generate grounded answer`
- `Answer with Claude`

Enable it in `.env`:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key_here
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT=rag-from-scratch
```

If your LangSmith UI is `https://eu.smith.langchain.com`, set:

```env
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

Verify your local configuration and send a small test trace with:

```bash
python -m rag_from_scratch.langsmith_check
```

Then run:

```bash
python -m rag_from_scratch.chat --show-chunks
```

Open LangSmith and select the `rag-from-scratch` project to inspect the traces.

## Manual Full-Flow Test

After installing dependencies, verify the full RAG flow with:

```bash
docker compose up -d
python -m rag_from_scratch.ingest --reset
python -m rag_from_scratch.ask "What are the steps in a RAG pipeline?" --show-chunks
python -m rag_from_scratch.chat --show-chunks
```

The `example.md` path in `tests/test_documents.py` is only fake test metadata. It checks that chunk metadata preserves a source path; it is not a missing document.

## Project Scope

This is intentionally not a full production RAG stack. It keeps the moving parts simple so you can explain them clearly.

Reasonable production upgrades:

- Add FastAPI endpoints for ingestion and asking questions.
- Add hybrid search with sparse keywords plus dense vectors.
- Add reranking after vector search.
- Add document upload and background indexing.
- Add evaluation questions to measure retrieval quality.
- Add richer LangSmith dashboards or evaluation runs on top of the existing retrieve and answer traces.
