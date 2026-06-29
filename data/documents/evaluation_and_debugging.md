# Evaluation And Debugging

RAG systems should be debugged in layers. When the final answer is wrong, do not immediately blame the language model. First check whether the right documents were indexed. Then check whether Qdrant retrieved the right chunks. Then check whether Claude used the retrieved context correctly.

This project exposes retrieval with the `--show-chunks` flag. The chunks printed in the terminal are the same pieces of context sent to Claude. If the answer is not supported by those chunks, the guardrail or prompt needs work. If the chunks do not contain the answer, retrieval or indexing needs work.

## Useful Manual Tests

Ask questions that should hit a specific document:

- `What is a Qdrant point?`
- `Why should chunking use tokens instead of words?`
- `What does LangSmith help debug?`
- `Does this project use OpenAI?`
- `When do I need to run ingest again?`
- `What are good production upgrades for this project?`

Also ask questions that should not be answerable:

- `What is Pedro's favorite database?`
- `What salary should I ask for?`
- `What happened in today's news?`
- `What is the weather tomorrow?`

For out-of-context questions, the expected answer is `I don't know based on the indexed documents.`

## Retrieval Failure Modes

Retrieval may fail because the source text was never indexed, the question uses different vocabulary from the documents, the chunk is too large and noisy, the chunk is too small and missing context, or the embedding model is not strong enough for the domain.

Dense vector search is semantic, but it is not magic. Sometimes exact keywords matter. A production system might combine dense vector search with keyword search, then rerank the combined results.

## Generation Failure Modes

Generation may fail because the prompt is unclear, the context contains conflicting information, too many chunks were provided, or the model used outside knowledge despite instructions. Prompt guardrails reduce this risk but do not eliminate it completely.

LangSmith helps separate retrieval problems from generation problems. The Qdrant dashboard helps inspect stored vectors and payloads. The terminal `--show-chunks` output gives a quick local view without opening another tool.
