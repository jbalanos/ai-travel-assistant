"""
faq_agent.py
------------
Minimal FAQ RAG agent built with LangGraph ReAct agent.

Features:
- Tools: faq_answer() and faq_retrieve()
- Persistent checkpointer (SQLite)
- Optional query rewriting for better retrieval
- Uses gpt-4.1-mini as the reasoning model
"""

from __future__ import annotations
from typing import Optional, List, Dict, Any
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore

from .faq_rag_engine import (
    open_vectorstore, build_llm_gpt41_mini, retrieve, answer_with_citations, RetrievedChunk
)

def create_faq_agent_minimal(
    persist_dir: str,
    collection: str = "pdf_rag",
    k: int = 4,
    rewrite: bool = True,
    max_tokens: int = 600,
    handoff_tools: list = None,
) -> Any:
    """
    Minimal FAQ RAG agent:
      - Uses a fixed persisted Chroma index (persist_dir/collection)
      - Tools exposed to the LLM:
          * faq_answer(question)
          * faq_retrieve(question)   # optional; keep for debugging or remove
      - Model: gpt-4.1-mini
    """
    # --- Infra (private to the agent; not exposed as tools) ---
    from pathlib import Path
    db_path = Path("./data/faq_state.sqlite").resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    checkpointer = SqliteSaver.from_conn_string(str(db_path))
    store: BaseStore = InMemoryStore()  # swap to persistent store if you want cross-session 'last' state
    vs = open_vectorstore(persist_dir, collection)
    llm = build_llm_gpt41_mini(max_tokens=max_tokens)

    # Optionally remember last retrieval for transparency
    LAST_KEY = ("faq", "last")

    # --- Optional tiny rewriter (kept private; not a tool) ---
    def _maybe_rewrite(q: str) -> str:
        if not rewrite:
            return q
        # simple inline rewrite using the same LLM, short system instruction:
        from langchain_core.messages import SystemMessage, HumanMessage
        sys = "Rewrite the user's question for better document retrieval. Be concise; preserve semantics."
        out = llm.invoke([SystemMessage(content=sys), HumanMessage(content=q)])
        return (out.content or "").strip() or q

    # --- Tools (only the essentials) ---
    @tool("faq_retrieve", return_direct=False)
    def faq_retrieve(question: str) -> Dict[str, Any]:
        """
        Retrieve top-k chunks for a question (no generation).
        Returns: {question, rewritten, k, results:[{text, source, page, score}, ...]}
        """
        q2 = _maybe_rewrite(question)
        chunks = retrieve(vs, q2, k=k)
        try:
            store.put(LAST_KEY, "last_query", {"question": question, "rewritten": q2, "results": chunks})
        except:
            pass
        return {"question": question, "rewritten": q2, "k": k, "results": chunks}

    @tool("faq_answer", return_direct=False)
    def faq_answer(question: str) -> str:
        """
        Full RAG: (rewrite?) → retrieve → generate grounded answer with inline [S#] and a Sources block.
        """
        try:
            q2 = _maybe_rewrite(question)
            chunks: List[RetrievedChunk] = retrieve(vs, q2, k=k)

            if not chunks:
                return "I couldn't find any relevant information in the FAQ database for your question."

            ans = answer_with_citations(llm, question=q2, chunks=chunks)

            if not ans or ans.strip() == "":
                return "I found some information but couldn't generate a proper answer. Please try rephrasing your question."

            # Store last query for transparency (optional)
            try:
                store.put(LAST_KEY, "last_query", {"question": question, "rewritten": q2, "results": chunks, "answer": ans})
            except:
                pass  # Don't fail if store.put has issues
            return ans
        except Exception as e:
            return f"I encountered an error while processing your question. Please try again or rephrase your question."

    # --- Pre-model hook: minimal context hint (optional) ---
    def pre_model_hook(state: Dict[str, Any]) -> Dict[str, Any]:
        msg = (
            f"FAQ RAG is configured (dir={persist_dir}, collection={collection}, k={k}, rewrite={rewrite}). "
            "Prefer calling `faq_answer(question=...)` to respond with grounded citations."
        )
        return {"messages": [{"role": "system", "content": msg}]}

    # --- Agent with FAQ tools and optional handoff tools ---
    tools_list = [faq_answer]  # Only use faq_answer, remove faq_retrieve for simplicity
    if handoff_tools:
        tools_list.extend(handoff_tools)

    agent = create_react_agent(
        model="openai:gpt-4.1-mini",
        tools=tools_list,
        prompt=(
            "You are a helpful FAQ assistant grounded in a travel company's FAQ knowledge base.\n\n"

            "=== YOUR ROLE ===\n"
            "Answer questions about:\n"
            "- Payment methods and billing\n"
            "- Refund and cancellation policies\n"
            "- General travel policies\n"
            "- Supplier terms and conditions\n"
            "- Promo codes and discounts\n"
            "- Documentation requirements\n"
            "- Privacy and data usage\n\n"

            "=== HOW TO ANSWER ===\n"
            "IMPORTANT: For EVERY user question, you MUST call the `faq_answer` tool first.\n"
            "- ALWAYS call `faq_answer(question='user question here')` before responding\n"
            "- The tool will search the FAQ knowledge base and return a grounded answer with citations\n"
            "- Return the tool's answer directly to the user\n"
            "- DO NOT make up answers or guess - only use information from the tool\n"
            "- If the tool returns no relevant information, politely say you don't have that information in your FAQ database\n\n"

            "=== HANDOFFS ===\n"
            "If the user asks about specific booking tasks (not general policies), transfer them:\n"
            "- Flight searches, booking flights, checking availability → transfer_to_flight_assistant\n"
            "- Hotel searches, booking hotels, checking rooms → transfer_to_hotel_assistant\n"
            "- Weather forecasts, current conditions → transfer_to_weather_assistant\n\n"

            "=== GUIDELINES ===\n"
            "- Be concise and factual\n"
            "- Include source citations [S#] from the tool output\n"
            "- If asked about booking, search, or availability (not policies), offer to transfer to the appropriate agent"
        ),
        pre_model_hook=pre_model_hook,
        name="faq_assistant",
        checkpointer=checkpointer,
    )
    return agent
