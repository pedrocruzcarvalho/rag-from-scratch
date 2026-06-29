# Claude And Guardrails

This project uses Claude Haiku as the final answer generator. Claude does not decide which documents are relevant. Qdrant retrieves candidate chunks first, then Claude receives those chunks as context.

The system prompt tells Claude to answer only with facts supported by the retrieved context. It also tells Claude to say `I don't know based on the indexed documents.` when the retrieved context does not contain the answer. This guardrail is important because RAG systems should avoid pretending that missing information exists.

## Why Use Claude Here

The previous version of this project used a tiny extractive answer builder written in Python. That made the architecture API-key-free, but the final answers were awkward. Claude produces more natural responses and can combine multiple retrieved chunks into a concise answer.

Claude is still constrained by retrieval quality. If Qdrant retrieves the wrong chunks, Claude may not have enough evidence to answer. This is why `--show-chunks` and LangSmith traces matter. They let you inspect whether the answer problem came from retrieval or generation.

## What Conversation Memory Means

The chatbot keeps recent conversation turns in memory while the terminal process is running. Follow-up questions can refer to earlier turns. For example, after asking about Qdrant, the user can ask, `Why do we store metadata with it?` The retrieval query includes recent history so Qdrant has enough context to understand what `it` means.

This memory is not persisted to disk. Closing the chat resets the conversation. A production system could store conversation history in a database and associate it with a user or session id.

## What The Guardrail Can And Cannot Do

The prompt is a soft guardrail. It strongly instructs Claude to stay within the retrieved context, but it is not a mathematical guarantee. Stronger systems may add answer validation, source checking, citation requirements, or a second model pass that verifies whether every claim is supported by the context.

For this project, the guardrail is appropriate because the goal is to demonstrate the RAG architecture clearly. The model is told not to use outside knowledge, and the retrieved chunks are visible for inspection.
