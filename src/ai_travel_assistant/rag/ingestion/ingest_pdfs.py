"""
ingest_pdfs.py
---------------
Builds a persistent Chroma vector index from one or more PDFs.

- Stores source metadata: file path and page number
- Uses sentence-transformers for local embeddings (no API key needed)
- Persists to disk (so you can query later without re-ingesting)

Run:
  python ingest_pdfs.py --pdfs doc1.pdf doc2.pdf --persist-dir ./chroma_pdf_index

Tip:
  Re-run to append; Chroma dedupes by id if you pass 'ids', or just rebuild.
"""

from __future__ import annotations
import argparse
import os
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---- Config knobs ----
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def load_pdfs(pdf_paths: List[str]):
    """Load PDFs into LangChain Documents with page metadata."""
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs = loader.load()  # each Document typically includes metadata {'source': path, 'page': n}
        # Normalize metadata keys & ensure page is int
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["source"] = d.metadata.get("source", path)
            d.metadata["page"] = int(d.metadata.get("page", 0))
        all_docs.extend(docs)
    return all_docs


def split_docs(docs):
    """Chunk documents with overlap; keeps metadata on each chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def build_embeddings() -> Embeddings:
    """Local, no-API embeddings. Set device='cuda' if you have a GPU."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def persist_to_chroma(chunks, embeddings: Embeddings, persist_dir: str) -> None:
    """
    Create (or open) a Chroma collection on disk and add chunks.
    NOTE: If re-running, Chroma will create a new collection unless you use same
    persist_directory and collection name (default).
    """
    os.makedirs(persist_dir, exist_ok=True)
    # Create from documents writes immediately to disk on .persist()
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="pdf_rag",
    )
    vs.persist()  # ensure index is flushed to disk


def main():
    ap = argparse.ArgumentParser(description="Ingest PDFs into a persistent Chroma index.")
    ap.add_argument("--pdfs", nargs="+", required=True, help="One or more PDF paths.")
    ap.add_argument("--persist-dir", required=True, help="Directory to persist Chroma index.")
    args = ap.parse_args()

    docs = load_pdfs(args.pdfs)
    chunks = split_docs(docs)
    emb = build_embeddings()
    persist_to_chroma(chunks, emb, args.persist_dir)
    print(f"Indexed {len(chunks)} chunks into: {args.persist_dir}")


if __name__ == "__main__":
    main()
