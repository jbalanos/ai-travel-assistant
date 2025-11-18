"""
faq_rag_engine.py
-----------------
Minimal RAG engine for FAQ retrieval and answering with citations.

Components:
- Vector store loading (Chroma)
- Document retrieval with metadata
- LLM-based answer generation with inline citations
"""

from __future__ import annotations
from typing import List, Dict, Tuple, TypedDict, Optional
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.embeddings.base import Embeddings
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class RetrievedChunk(TypedDict):
    text: str
    source: str
    page: int
    score: float

def _embeddings() -> Embeddings:
    """Build local HuggingFace embeddings (no API key needed)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

def open_vectorstore(persist_dir: str, collection: str = "pdf_rag") -> Chroma:
    """Open a persisted Chroma vectorstore."""
    return Chroma(
        embedding_function=_embeddings(),
        persist_directory=persist_dir,
        collection_name=collection,
    )

def build_llm_gpt41_mini(temperature: float = 0.1, max_tokens: Optional[int] = 600) -> BaseChatModel:
    """Build OpenAI GPT-4.1-mini LLM."""
    return ChatOpenAI(model="gpt-4.1-mini", temperature=temperature, max_tokens=max_tokens)

def retrieve(vs: Chroma, query: str, k: int = 4) -> List[RetrievedChunk]:
    """Retrieve top-k relevant chunks with metadata."""
    retriever = vs.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    out: List[RetrievedChunk] = []
    for d in docs:
        meta = d.metadata or {}
        out.append({
            "text": d.page_content,
            "source": meta.get("source", "unknown"),
            "page": int(meta.get("page", 0)),
            "score": float(getattr(d, "score", float("nan"))),
        })
    return out

def _format_context_and_citations(chunks: List[RetrievedChunk]) -> Tuple[str, str]:
    """Format retrieved chunks with citation markers [S1], [S2], etc."""
    lines, mapping = [], []
    for i, ch in enumerate(chunks, start=1):
        lines.append(f"[S{i}] {ch['text'].strip()}")
        mapping.append(f"[S{i}] {ch['source']}, p.{ch['page']}")
    return "\n\n".join(lines), "\n".join(mapping)

SYSTEM_RAG = (
    "You are a precise research assistant. Answer ONLY using the provided context snippets. "
    "Use inline citations like [S1], [S2]. If the answer is not in the context, say you cannot find it."
)

def answer_with_citations(
    llm: BaseChatModel,
    question: str,
    chunks: List[RetrievedChunk],
) -> str:
    """Generate an answer with inline citations from retrieved chunks."""
    if not chunks:
        return "I cannot find information related to the question in the indexed documents."

    context_text, mapping = _format_context_and_citations(chunks)
    user_prompt = (
        f"Context snippets:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Write the answer with inline citations [S#]. After the answer, add a 'Sources' list."
    )

    out = llm.invoke([SystemMessage(content=SYSTEM_RAG), HumanMessage(content=user_prompt)])
    ans = (out.content or "").strip()

    # Ensure sources are appended
    if "Sources:" not in ans:
        ans += "\n\nSources:\n" + mapping
    elif ans.strip().endswith("Sources:"):
        ans += "\n" + mapping

    return ans
