# RAG Basics

Retrieval augmented generation, usually called RAG, is a pattern for answering questions with information that lives outside the language model. The system first retrieves relevant context from a knowledge base, then uses that context to produce a grounded answer. In this project, the knowledge base is a folder of Markdown files, the vector database is Qdrant, and Claude Haiku writes the final response using retrieved chunks.

RAG is useful when answers must depend on private, fresh, or specialized knowledge. A model does not need to memorize every document. Instead, the retrieval layer supplies the relevant facts at question time. This is why RAG is commonly used for internal documentation, support articles, policy manuals, product knowledge bases, and codebase assistants.

## The Basic Pipeline

A basic RAG pipeline has two phases: indexing and querying.

Indexing happens before the user asks a question. Documents are loaded from files, web pages, tickets, manuals, databases, or APIs. The documents are split into chunks small enough to embed and retrieve. Each chunk is converted into a vector using an embedding model. The vector and the chunk metadata are stored in a vector database.

Querying happens when the user asks a question. The question is embedded with the same embedding model used during indexing. Qdrant compares the question vector against stored chunk vectors and returns the nearest matches. Claude receives the retrieved context and answers only from that context.

## Why Retrieval Comes Before Generation

Generation without retrieval depends only on the model's built-in knowledge and the prompt. That can be enough for general questions, but it is risky for project-specific facts. Retrieval gives the model concrete text to use. In a good RAG system, the model should behave like a careful writer using supplied notes, not like a model guessing from memory.

The retrieval result is also easier to debug than a raw model answer. If the answer is wrong, you can inspect whether the right chunks were retrieved. If retrieval was poor, the fix may be better chunking, better embeddings, more documents, metadata filters, hybrid search, or reranking. If retrieval was good but the final answer was poor, the fix may be the prompt or the generation model.

## What This Project Demonstrates

This project demonstrates an old-school dense vector search architecture. It intentionally avoids a large RAG framework for the low-level pieces so the main steps stay visible. The code shows loading, chunking, embedding, indexing, searching, and answering. LangGraph is used only to organize the conversational flow into a retrieve node and an answer node.

The sample documents are small enough to understand but large enough to test retrieval. When `--show-chunks` is enabled, the terminal shows which chunks Qdrant retrieved and what similarity scores they received. LangSmith can also show the same flow as a trace.

## What This Project Does Not Demonstrate

This project is not a production document platform. It does not include user authentication, file upload, background jobs, incremental indexing, document deletion, reranking, hybrid search, or persistent conversation storage. Those features are reasonable next steps, but leaving them out keeps the core RAG mechanism easier to explain in an interview.

It also does not use OpenAI. Embeddings come from a local sentence-transformers model downloaded from Hugging Face, and generation uses Anthropic Claude when an Anthropic key is configured.
