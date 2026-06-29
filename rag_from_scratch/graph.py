"""LangGraph workflow for conversational RAG."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable

from rag_from_scratch.claude import answer_with_claude
from rag_from_scratch.embeddings import EmbeddingModel
from rag_from_scratch.qdrant_store import QdrantVectorStore, SearchResult


class ChatState(TypedDict):
    """State shared by the retrieve and answer nodes."""

    question: str
    history: list[dict[str, str]]
    retrieval_query: str
    context: list[SearchResult]
    answer: str


class RagChatbot:
    """Small LangGraph chatbot that retrieves context before answering."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        store: QdrantVectorStore,
        anthropic_model: str,
        anthropic_max_tokens: int,
        top_k: int,
    ) -> None:
        """Create dependencies and compile the RAG graph."""

        self.embedding_model = embedding_model
        self.store = store
        self.anthropic_model = anthropic_model
        self.anthropic_max_tokens = anthropic_max_tokens
        self.top_k = top_k
        self.graph = self._build_graph()

    def ask(
        self,
        question: str,
        history: list[dict[str, str]],
    ) -> ChatState:
        """Run one conversational RAG turn."""

        state: ChatState = {
            "question": question,
            "history": history,
            "retrieval_query": "",
            "context": [],
            "answer": "",
        }
        return self.graph.invoke(state)

    def _build_graph(self):
        """Build a two-step graph: retrieve context, then answer with Claude."""

        builder = StateGraph(ChatState)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("answer", self._answer)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "answer")
        builder.add_edge("answer", END)
        return builder.compile()

    @traceable(run_type="retriever", name="Retrieve from Qdrant")
    def _retrieve(self, state: ChatState) -> dict[str, object]:
        """Embed the conversation-aware query and search Qdrant."""

        retrieval_query = build_retrieval_query(
            question=state["question"],
            history=state["history"],
        )
        query_vector = self.embedding_model.encode([retrieval_query])[0]
        results = self.store.search(query_vector=query_vector, top_k=self.top_k)
        return {"retrieval_query": retrieval_query, "context": results}

    @traceable(run_type="chain", name="Generate grounded answer")
    def _answer(self, state: ChatState) -> dict[str, str]:
        """Generate a grounded answer from retrieved chunks."""

        answer = answer_with_claude(
            question=state["question"],
            history=state["history"],
            results=state["context"],
            model=self.anthropic_model,
            max_tokens=self.anthropic_max_tokens,
        )
        return {"answer": answer}


@traceable(run_type="chain", name="Build retrieval query")
def build_retrieval_query(question: str, history: list[dict[str, str]]) -> str:
    """Combine recent conversation with the current question for follow-up search."""

    recent_history = history[-4:]
    history_text = "\n".join(
        f"{item['role']}: {item['content']}" for item in recent_history
    )
    if not history_text:
        return question

    return f"{history_text}\nuser: {question}"
