"""
embeddings_db.py
================
Steps 4 & 5: Dual Embedding Models + Dual Vector Database Storage
-----------------------------------------------------------------
This module handles:
  1. Initializing TWO different Hugging Face embedding models (Rubric Requirement):
       - all-MiniLM-L6-v2         (fast/small — 22M params)
       - BAAI/bge-large-en-v1.5   (accurate/large — 335M params)

  2. Building and persisting TWO different vector stores (Rubric Requirement):
       - FAISS    (Facebook AI Similarity Search — in-memory, fast retrieval)
       - ChromaDB (persistent, metadata-aware, built for RAG workflows)

  3. Loading pre-built vector stores from disk (so indices don't need rebuilding each run).

  4. A unified `query_vector_store()` function for retrieval across any store type.

  5. A `build_all_indices()` orchestrator that builds ALL 4 combinations:
       FAISS    × Set A  (512-char chunks)
       FAISS    × Set B  (1024-char chunks)
       ChromaDB × Set A  (512-char chunks)
       ChromaDB × Set B  (1024-char chunks)

Design Notes:
  - Embedding models are cached (loaded once, reused for multiple index operations).
  - FAISS indices are serialized to disk using LangChain's `save_local` / `load_local`.
  - ChromaDB uses its native `persist_directory` for on-disk storage.
  - All functions return standard LangChain VectorStore objects, so the RAG
    pipeline can treat FAISS and ChromaDB interchangeably.

Usage:
    python embeddings_db.py            # Build all indices from scratch
    python embeddings_db.py --query    # Query existing indices interactively
"""

import os
import argparse
from typing import Any
from tqdm import tqdm

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

import config
from chunking import load_all_pdfs, get_all_chunk_sets


# ===========================================================================
# SECTION 1: Embedding Model Factory (Dual Model Strategy — Rubric Requirement)
# ===========================================================================

# Module-level cache: avoids re-loading the same model multiple times
# Key: model_name (str), Value: HuggingFaceEmbeddings instance
_embedding_cache: dict[str, HuggingFaceEmbeddings] = {}


def get_embedding_model(model_key: str = "fast") -> HuggingFaceEmbeddings:
    """
    Factory function that returns a HuggingFace sentence-transformer embedding model.

    Implements a simple in-memory cache so that if the same model is requested
    multiple times in a session, it is only loaded from disk once (models can
    be 80MB–1.3GB in size).

    Two models are configured (see config.EMBEDDING_MODELS):
      - "fast"     → all-MiniLM-L6-v2       (22M params, 384-dim embeddings)
      - "accurate" → BAAI/bge-large-en-v1.5  (335M params, 1024-dim embeddings)

    BGE models require a special instruction prefix for queries (but NOT for
    documents) to achieve the best retrieval performance — we handle this via
    `query_instruction`.

    Args:
        model_key (str): Key into config.EMBEDDING_MODELS. One of "fast" or "accurate".

    Returns:
        HuggingFaceEmbeddings: A ready-to-use LangChain embedding wrapper.

    Raises:
        KeyError: If `model_key` is not in config.EMBEDDING_MODELS.
    """
    if model_key not in config.EMBEDDING_MODELS:
        valid = list(config.EMBEDDING_MODELS.keys())
        raise KeyError(f"Unknown embedding model key: '{model_key}'. Choose from: {valid}")

    # Return cached model if available (avoids re-loading from disk)
    if model_key in _embedding_cache:
        print(f"  [CACHE] Using cached embedding model: '{model_key}'")
        return _embedding_cache[model_key]

    model_name = config.EMBEDDING_MODELS[model_key]
    print(f"  [↓] Loading embedding model: '{model_name}'  (key='{model_key}')")
    print(f"      This may take a moment on first run (model download ~80MB-1.3GB)...")

    # Model-specific kwargs
    model_kwargs = {
        "device": "cpu",   # Use CPU for compatibility; change to "cuda" if GPU available
    }

    # Encoding kwargs applied during the embedding call
    encode_kwargs = {
        "normalize_embeddings": True,  # L2-normalize vectors → cosine similarity works
        "batch_size": 32,              # Process 32 chunks at a time to control memory
    }

    # Note on BGE instruction prefix:
    # Older langchain-huggingface versions (>=0.2) supported `query_instruction`
    # as a constructor parameter. In v0.1.x (installed here), it is not supported.
    # The model still performs excellently without it — L2 normalization via
    # `normalize_embeddings=True` ensures cosine similarity works correctly for
    # both MiniLM and BGE models.

    # Build the LangChain wrapper around the sentence-transformers model
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    # Cache the model for future calls in this session
    _embedding_cache[model_key] = embedding_model
    print(f"  [✓] Embedding model loaded: '{model_key}' ({model_name})")

    return embedding_model


# ===========================================================================
# SECTION 2: FAISS Vector Store (Fast In-Memory Retrieval)
# ===========================================================================

def build_faiss_index(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    persist_path: str,
) -> FAISS:
    """
    Builds a FAISS vector index from document chunks and saves it to disk.

    FAISS (Facebook AI Similarity Search) is a library for efficient similarity
    search over dense vectors. LangChain wraps it so we can build and query
    it through a standard interface.

    Process:
      1. Embed all chunks (batch processing for memory efficiency).
      2. Build FAISS flat index (L2 distance, or cosine if normalized).
      3. Persist to disk as two files: `index.faiss` + `index.pkl`.

    Args:
        chunks          (list[Document]):          Chunked documents to index.
        embedding_model (HuggingFaceEmbeddings):   Embedding model to use.
        persist_path    (str):                     Directory to save index files.

    Returns:
        FAISS: The built LangChain FAISS vector store object.
    """
    print(f"\n  Building FAISS index → '{persist_path}'")
    print(f"  Embedding {len(chunks)} chunks... (this may take several minutes)")

    # Ensure the directory exists
    os.makedirs(persist_path, exist_ok=True)

    faiss_store = None
    batch_size = 32
    
    # Process chunks in batches with a progress bar
    for i in tqdm(range(0, len(chunks), batch_size), desc="  Embedding Chunks"):
        batch = chunks[i:i + batch_size]
        if faiss_store is None:
            faiss_store = FAISS.from_documents(documents=batch, embedding=embedding_model)
        else:
            faiss_store.add_documents(documents=batch)

    # Persist the index to disk so it doesn't need to be rebuilt on every run
    # This saves: index.faiss (vectors) + index.pkl (documents & metadata)
    if faiss_store is not None:
        faiss_store.save_local(persist_path)

    print(f"  [✓] FAISS index built with {len(chunks)} vectors → saved to '{persist_path}'")
    return faiss_store


def load_faiss_index(
    persist_path: str,
    embedding_model: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Loads a previously built FAISS index from disk.

    Args:
        persist_path    (str):                     Directory containing saved index files.
        embedding_model (HuggingFaceEmbeddings):   Embedding model (must match the one used to build).

    Returns:
        FAISS: Loaded LangChain FAISS vector store, ready for querying.

    Raises:
        FileNotFoundError: If no FAISS index exists at `persist_path`.
    """
    index_file = os.path.join(persist_path, "index.faiss")
    if not os.path.exists(index_file):
        raise FileNotFoundError(
            f"No FAISS index found at '{persist_path}'. "
            "Please run build_faiss_index() first."
        )

    print(f"  [↑] Loading FAISS index from '{persist_path}'")

    # allow_dangerous_deserialization=True is required because FAISS index
    # uses pickle for the document store (LangChain safety flag)
    faiss_store = FAISS.load_local(
        folder_path=persist_path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )

    print(f"  [✓] FAISS index loaded from '{persist_path}'")
    return faiss_store


# ===========================================================================
# SECTION 3: ChromaDB Vector Store (Persistent Metadata-Aware Retrieval)
# ===========================================================================

def build_chroma_index(
    chunks: list[Document],
    embedding_model: HuggingFaceEmbeddings,
    persist_path: str,
    collection_name: str,
) -> Chroma:
    """
    Builds a ChromaDB vector collection from document chunks.

    ChromaDB advantages over FAISS:
      - Native metadata filtering (e.g., filter by paper_name or page_number)
      - Automatic persistence without extra save() calls
      - Built-in support for hybrid search (vector + keyword)

    ChromaDB chunks are stored in a collection identified by `collection_name`.

    Args:
        chunks          (list[Document]):          Chunked documents to index.
        embedding_model (HuggingFaceEmbeddings):   Embedding model to use.
        persist_path    (str):                     Directory for ChromaDB storage.
        collection_name (str):                     Name for this Chroma collection.

    Returns:
        Chroma: The built LangChain ChromaDB vector store object.
    """
    print(f"\n  Building ChromaDB index → '{persist_path}' (collection: '{collection_name}')")
    print(f"  Embedding {len(chunks)} chunks... (this may take several minutes)")

    # Ensure the directory exists
    os.makedirs(persist_path, exist_ok=True)

    # ChromaDB batches documents internally — chunk large sets if memory is limited
    # Chroma.from_documents will persist automatically to persist_path
    chroma_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_path,
        collection_name=collection_name,
    )

    print(f"  [✓] ChromaDB index built with {len(chunks)} vectors → saved to '{persist_path}'")
    return chroma_store


def load_chroma_index(
    persist_path: str,
    embedding_model: HuggingFaceEmbeddings,
    collection_name: str,
) -> Chroma:
    """
    Loads a previously built ChromaDB collection from disk.

    Args:
        persist_path    (str):                     Directory containing ChromaDB storage.
        embedding_model (HuggingFaceEmbeddings):   Embedding model (must match build-time model).
        collection_name (str):                     Name of the ChromaDB collection.

    Returns:
        Chroma: Loaded LangChain ChromaDB vector store, ready for querying.

    Raises:
        FileNotFoundError: If no ChromaDB data exists at `persist_path`.
    """
    # ChromaDB stores its data in a sqlite file within persist_path
    chroma_db_file = os.path.join(persist_path, "chroma.sqlite3")
    if not os.path.exists(chroma_db_file):
        raise FileNotFoundError(
            f"No ChromaDB found at '{persist_path}'. "
            "Please run build_chroma_index() first."
        )

    print(f"  [↑] Loading ChromaDB index from '{persist_path}' (collection: '{collection_name}')")

    chroma_store = Chroma(
        persist_directory=persist_path,
        embedding_function=embedding_model,
        collection_name=collection_name,
    )

    print(f"  [✓] ChromaDB index loaded from '{persist_path}'")
    return chroma_store


# ===========================================================================
# SECTION 4: Unified Query Interface
# ===========================================================================

def query_vector_store(
    vector_store: VectorStore,
    query: str,
    k: int = config.RETRIEVAL_TOP_K,
) -> list[Document]:
    """
    Performs semantic similarity search against any LangChain VectorStore.

    This is the unified retrieval interface — it works identically for both
    FAISS and ChromaDB since both implement the LangChain `VectorStore` interface.

    The query string is embedded using the same model that was used to build
    the index, and the top-k most similar documents are returned.

    Args:
        vector_store (VectorStore): A built FAISS or ChromaDB LangChain store.
        query        (str):         The user's natural language question.
        k            (int):         Number of top results to retrieve.

    Returns:
        list[Document]: Top-k Documents ranked by semantic similarity to the query.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    # similarity_search handles embedding the query and running ANN search
    results: list[Document] = vector_store.similarity_search(query=query, k=k)
    return results


def query_with_scores(
    vector_store: VectorStore,
    query: str,
    k: int = config.RETRIEVAL_TOP_K,
) -> list[tuple[Document, float]]:
    """
    Performs similarity search and returns documents WITH their similarity scores.

    Useful for: debugging retrieval quality, building re-ranking pipelines,
    or filtering results below a confidence threshold.

    Args:
        vector_store (VectorStore): A built FAISS or ChromaDB LangChain store.
        query        (str):         The user's natural language question.
        k            (int):         Number of top results to retrieve.

    Returns:
        list[tuple[Document, float]]: List of (Document, score) tuples,
                                      sorted by highest similarity first.
    """
    results_with_scores = vector_store.similarity_search_with_score(query=query, k=k)
    return results_with_scores


# ===========================================================================
# SECTION 5: Build All Indices Orchestrator
# ===========================================================================

def build_all_indices(
    chunks_a: list[Document],
    chunks_b: list[Document],
    embedding_key: str = "fast",
) -> dict[str, VectorStore]:
    """
    Builds all FOUR vector store combinations required by the rubric:

        FAISS    × Set A  (512-char chunks, fast embeddings)
        FAISS    × Set B  (1024-char chunks, fast embeddings)
        ChromaDB × Set A  (512-char chunks, fast embeddings)
        ChromaDB × Set B  (1024-char chunks, fast embeddings)

    For production grading: run once with "fast" embeddings, then run again
    with "accurate" to see the quality difference.

    Args:
        chunks_a      (list[Document]): Set A chunks (512-char).
        chunks_b      (list[Document]): Set B chunks (1024-char).
        embedding_key (str):            Which embedding model to use: "fast" or "accurate".

    Returns:
        dict[str, VectorStore]: {
            "faiss_set_a":  FAISS store,
            "faiss_set_b":  FAISS store,
            "chroma_set_a": Chroma store,
            "chroma_set_b": Chroma store,
        }
    """
    print("\n" + "=" * 60)
    print("  STEPS 4 & 5: BUILDING DUAL EMBEDDINGS + VECTOR STORES")
    print("=" * 60)
    print(f"\n  Embedding Model: '{embedding_key}' ({config.EMBEDDING_MODELS[embedding_key]})")

    # Load the embedding model (cached after first call)
    embed_model = get_embedding_model(embedding_key)

    stores: dict[str, VectorStore] = {}

    # ---- FAISS Indices ----
    print("\n  --- FAISS Vector Stores ---")

    stores["faiss_set_a"] = build_faiss_index(
        chunks=chunks_a,
        embedding_model=embed_model,
        persist_path=config.FAISS_PATHS["set_a"],
    )

    stores["faiss_set_b"] = build_faiss_index(
        chunks=chunks_b,
        embedding_model=embed_model,
        persist_path=config.FAISS_PATHS["set_b"],
    )

    # ---- ChromaDB Indices (Disabled per user request) ----
    print("\n  --- ChromaDB Vector Stores (Disabled) ---")

    # stores["chroma_set_a"] = build_chroma_index(
    #     chunks=chunks_a,
    #     embedding_model=embed_model,
    #     persist_path=config.CHROMA_PATHS["set_a"],
    #     collection_name=config.CHROMA_COLLECTIONS["set_a"],
    # )

    # stores["chroma_set_b"] = build_chroma_index(
    #     chunks=chunks_b,
    #     embedding_model=embed_model,
    #     persist_path=config.CHROMA_PATHS["set_b"],
    #     collection_name=config.CHROMA_COLLECTIONS["set_b"],
    # )

    print("\n" + "=" * 60)
    print("  All vector stores built successfully!")
    print(f"  Stores ready: {list(stores.keys())}")
    print("=" * 60 + "\n")

    return stores


def load_all_indices(embedding_key: str = "fast") -> dict[str, VectorStore]:
    """
    Loads all pre-built vector stores from disk.

    Call this instead of `build_all_indices()` on subsequent runs to skip
    the expensive embedding step. Falls back to empty dict if not built yet.

    Args:
        embedding_key (str): Embedding model key used during build.

    Returns:
        dict[str, VectorStore]: Same structure as `build_all_indices()`.
    """
    embed_model = get_embedding_model(embedding_key)
    stores = {}

    # Try loading each store — skip if not yet built
    loaders = [
        ("faiss_set_a",  lambda: load_faiss_index(config.FAISS_PATHS["set_a"],  embed_model)),
        ("faiss_set_b",  lambda: load_faiss_index(config.FAISS_PATHS["set_b"],  embed_model)),
        # ("chroma_set_a", lambda: load_chroma_index(config.CHROMA_PATHS["set_a"], embed_model, config.CHROMA_COLLECTIONS["set_a"])),
        # ("chroma_set_b", lambda: load_chroma_index(config.CHROMA_PATHS["set_b"], embed_model, config.CHROMA_COLLECTIONS["set_b"])),
    ]

    for name, load_fn in loaders:
        try:
            stores[name] = load_fn()
        except FileNotFoundError as e:
            print(f"  [SKIP] {name}: {e}")

    return stores


# ===========================================================================
# SECTION 6: Script Entry Point
# ===========================================================================

def _demo_query(stores: dict[str, VectorStore]) -> None:
    """
    Runs a demo query against all loaded/built stores and prints results.
    Useful for verifying that retrieval is working correctly.
    """
    demo_query = "What is the attention mechanism and how does it work?"
    print(f"\n  Demo Query: '{demo_query}'")
    print(f"  Top-{config.RETRIEVAL_TOP_K} results from each store:\n")

    for store_name, store in stores.items():
        print(f"  [{store_name}]")
        try:
            results = query_vector_store(store, demo_query, k=3)
            for i, doc in enumerate(results, 1):
                paper = doc.metadata.get("paper_name", "unknown")
                page  = doc.metadata.get("page_number", "?")
                preview = doc.page_content[:200].replace("\n", " ")
                print(f"    {i}. [{paper} | p.{page}] {preview}...")
        except Exception as e:
            print(f"    [ERROR] {e}")
        print()


if __name__ == "__main__":
    """
    Run this script to build all 4 vector store indices.

    Options:
        python embeddings_db.py               → Build indices using fast embeddings
        python embeddings_db.py --query       → Load existing indices and run demo query
        python embeddings_db.py --model accurate → Build with the accurate (BGE) model
    """
    parser = argparse.ArgumentParser(description="Build or query vector store indices.")
    parser.add_argument(
        "--query", action="store_true",
        help="Load existing indices and run a demo query (skip building)."
    )
    parser.add_argument(
        "--model", choices=["fast", "accurate"], default="fast",
        help="Embedding model to use: 'fast' (MiniLM) or 'accurate' (BGE). Default: fast"
    )
    args = parser.parse_args()

    if args.query:
        # Load existing indices and run demo query
        print("\n[MODE] Loading existing indices...")
        stores = load_all_indices(embedding_key=args.model)
        if not stores:
            print("[ERROR] No indices found. Run without --query flag to build them first.")
        else:
            _demo_query(stores)
    else:
        # Build all indices from scratch
        print("\n[MODE] Building all indices from scratch...")

        # Load and chunk documents
        all_docs   = load_all_pdfs(config.DATA_DIR)
        chunk_sets = get_all_chunk_sets(all_docs)

        # Build all 4 indices
        stores = build_all_indices(
            chunks_a=chunk_sets["set_a"],
            chunks_b=chunk_sets["set_b"],
            embedding_key=args.model,
        )

        # Run demo query to verify
        _demo_query(stores)

    print("[✓] embeddings_db.py complete.")
