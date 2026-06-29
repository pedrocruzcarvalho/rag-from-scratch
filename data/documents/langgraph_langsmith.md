# LangGraph And LangSmith

LangGraph and LangSmith solve different problems in this project.

LangGraph organizes the chatbot workflow. It defines a small graph with two main nodes: retrieve and answer. The retrieve node builds a conversation-aware search query, embeds it, and searches Qdrant. The answer node sends the retrieved context to Claude and returns the final response.

LangSmith observes the workflow. When tracing is enabled, LangSmith records the steps of a run so the developer can inspect inputs, outputs, timings, and errors. This makes the invisible parts of a RAG system easier to understand.

## Why Use LangGraph

This project could call retrieval and Claude in plain Python functions. LangGraph is useful because it makes the application flow explicit. Even a small graph prepares the project for future steps such as query rewriting, reranking, answer validation, tool calls, or conditional routing.

The current graph is intentionally simple:

1. Start with the user's question and recent history.
2. Retrieve relevant chunks from Qdrant.
3. Generate a grounded answer with Claude.
4. Return the answer to the chat loop.

## Why Use LangSmith

LangSmith is useful when the output looks wrong and you need to know why. It can show whether the retrieval query was sensible, which chunks were retrieved, what prompt was sent to Claude, and how long each step took.

For example, if the answer says it does not know, LangSmith can help determine whether Qdrant returned no useful chunks or whether Claude ignored good chunks. If Qdrant returned irrelevant chunks, the fix is likely retrieval-related. If Qdrant returned strong chunks but the answer was weak, the fix is likely prompt-related.

## Region And Endpoint

LangSmith has regional deployments. If the browser URL starts with `https://eu.smith.langchain.com`, the local application should use `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`. If the app sends traces to the default endpoint while the user watches the EU UI, the traces may not appear in the expected workspace.

The `langsmith_check.py` script prints the local LangSmith configuration and sends a small smoke-test trace. It is a quick way to verify that tracing is enabled before testing the full chatbot.
