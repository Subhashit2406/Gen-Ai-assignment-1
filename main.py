"""
main.py
=======
Master Orchestration Script for the Research Paper RAG System
--------------------------------------------------------------
This script runs all 6 steps of the RAG pipeline end-to-end:

  Step 1 → Download 5 foundational AI papers from ArXiv
  Step 2 → Parse PDFs using PyPDFLoader + clean text
  Step 3 → Apply dual chunking strategy (512 and 1024 char chunks)
  Step 4 → Initialize dual embedding models (fast + accurate)
  Step 5 → Build dual vector databases (FAISS + ChromaDB)
  Step 6 → Run RAG pipeline with LLM + strict prompt engineering

It also serves as a convenient entry point for running just specific steps
or running a batch of benchmark queries to compare the 4 vector store
configurations against each other.

Usage:
    # Run everything (all 6 steps) end-to-end
    python main.py

    # Only download papers (Step 1)
    python main.py --steps download

    # Build indices with the accurate BGE embedding model
    python main.py --steps build --embedding accurate

    # Run demo queries against all configured stores
    python main.py --steps demo --embedding fast

    # Interactive chat session
    python main.py --steps chat --store chroma_set_b
"""

import os
import sys
import time
import argparse

import config


# ===========================================================================
# SECTION 1: Console Output Utilities
# ===========================================================================

def print_banner() -> None:
    """Prints a welcome banner with project title and configuration summary."""
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║" + " RESEARCH PAPER RAG ASSISTANT".center(63) + "║")
    print("║" + " Gen AI Final Assignment".center(63) + "║")
    print("╠" + "═" * 63 + "╣")
    print("║" + " Papers:".ljust(20) + str(list(config.PAPERS.keys())).center(43)[:43] + "║")
    print("║" + " Chunk Strategies:".ljust(20) + "Set A (512) | Set B (1024)".center(43) + "║")
    print("║" + " Embedding Models:".ljust(20) + "MiniLM-L6 | BGE-Large".center(43) + "║")
    print("║" + " Vector Stores:".ljust(20) + "FAISS | ChromaDB".center(43) + "║")
    print("║" + " LLM Backend:".ljust(20) + "Groq API (LLaMA-3.1)".center(43) + "║")
    print("╚" + "═" * 63 + "╝\n")


def print_step_header(step_num: int, title: str) -> None:
    """Prints a formatted step header for clear console output."""
    print(f"\n{'#' * 65}")
    print(f"  STEP {step_num}: {title.upper()}")
    print(f"{'#' * 65}\n")


def print_success(message: str) -> None:
    """Prints a success message with a checkmark."""
    print(f"\n  ✅ {message}\n")


def print_error(message: str) -> None:
    """Prints an error message with an X."""
    print(f"\n  ❌ ERROR: {message}\n")


# ===========================================================================
# SECTION 2: Step Execution Functions
# ===========================================================================

def run_step_1_download() -> dict:
    """
    Step 1: Downloads all 5 research papers defined in config.PAPERS.

    Returns:
        dict: Mapping of paper name → file path (or None if failed).
    """
    print_step_header(1, "Automated Document Ingestion")
    from download_data import download_all_papers

    start = time.time()
    results = download_all_papers(papers=config.PAPERS, dest_dir=config.DATA_DIR)
    elapsed = time.time() - start

    successful = sum(1 for p in results.values() if p is not None)
    print_success(f"Downloaded {successful}/{len(config.PAPERS)} papers in {elapsed:.1f}s")
    return results


def run_step_2_and_3_parse_chunk() -> dict:
    """
    Steps 2 & 3: Parse PDFs and apply dual chunking strategy.

    Returns:
        dict: {"set_a": [...], "set_b": [...]} chunk Document lists.
    """
    print_step_header(2, "PDF Parsing and Preprocessing")
    from chunking import load_all_pdfs, get_all_chunk_sets

    # Step 2: Load and parse all PDFs
    all_documents = load_all_pdfs(data_dir=config.DATA_DIR)

    print_step_header(3, "Dual Chunking Strategy")

    # Step 3: Apply dual chunking
    start = time.time()
    chunk_sets = get_all_chunk_sets(all_documents)
    elapsed = time.time() - start

    total_chunks = sum(len(c) for c in chunk_sets.values())
    print_success(
        f"Generated {total_chunks} total chunks "
        f"({len(chunk_sets['set_a'])} × Set A + {len(chunk_sets['set_b'])} × Set B) "
        f"in {elapsed:.1f}s"
    )
    return chunk_sets


def run_step_4_and_5_build_indices(
    chunk_sets: dict,
    embedding_key: str = "fast",
) -> dict:
    """
    Steps 4 & 5: Initialize embedding models and build all 4 vector store indices.

    Args:
        chunk_sets    (dict): Output from run_step_2_and_3_parse_chunk().
        embedding_key (str): "fast" (MiniLM) or "accurate" (BGE).

    Returns:
        dict[str, VectorStore]: All 4 built vector stores.
    """
    print_step_header(4, "Dual Embedding Models (Initialization)")
    from embeddings_db import get_embedding_model, build_all_indices

    # Preview both embedding models (initialize them)
    print("  Dual Embedding Strategy:")
    for key, model_name in config.EMBEDDING_MODELS.items():
        print(f"    [{key}] {model_name}")
    print(f"\n  Active model for this run: '{embedding_key}'")

    print_step_header(5, "Dual Vector Database Storage (Building Indices)")

    start = time.time()
    stores = build_all_indices(
        chunks_a=chunk_sets["set_a"],
        chunks_b=chunk_sets["set_b"],
        embedding_key=embedding_key,
    )
    elapsed = time.time() - start

    print_success(
        f"Built {len(stores)} vector store indices in {elapsed:.1f}s: "
        f"{list(stores.keys())}"
    )
    return stores


def run_step_6_demo_queries(
    stores: dict,
    embedding_key: str,
    use_groq: bool = True,
) -> None:
    """
    Step 6: Run a set of benchmark demo queries across all vector stores.

    Demonstrates the RAG pipeline end-to-end with a set of carefully crafted
    questions that span the 5 research papers.

    Args:
        stores        (dict):  All available vector stores.
        embedding_key (str):   Embedding model key.
        use_groq      (bool):  Whether to use Groq API.
    """
    print_step_header(6, "LLM Integration and Demo Queries")

    from rag_pipeline import get_groq_client, get_huggingface_pipeline, run_rag_query, display_response

    # Demo queries — each targets a different paper in our corpus
    demo_queries = [
        {
            "query": "What is the attention mechanism and how does the Transformer architecture use it?",
            "expected_paper": "attention_is_all_you_need",
        },
        {
            "query": "How does Retrieval-Augmented Generation combine retrieval with a language model?",
            "expected_paper": "rag_paper",
        },
        {
            "query": "What is Low-Rank Adaptation (LoRA) and how does it reduce the number of trainable parameters?",
            "expected_paper": "lora",
        },
        {
            "query": "What 4-bit quantization technique does QLoRA use and what is NormalFloat?",
            "expected_paper": "qlora",
        },
        {
            "query": "How was Llama 2 fine-tuned for chat and what safety measures were applied?",
            "expected_paper": "llama2",
        },
    ]

    # ---- Initialize LLM Client ----
    if use_groq:
        try:
            llm_client = get_groq_client()
        except ValueError as e:
            print(f"  [WARNING] {e}")
            print("  [FALLBACK] Cannot run LLM queries — please set GROQ_API_KEY.")
            print("  Showing retrieval results only (no LLM generation)...\n")
            _run_retrieval_only_demo(stores, demo_queries)
            return
    else:
        llm_client = get_huggingface_pipeline()

    # ---- Run each demo query against the default store ----
    # Use faiss_set_a as the default demo store
    demo_store_name = "faiss_set_a"
    if demo_store_name not in stores:
        demo_store_name = list(stores.keys())[0]

    print(f"  Running {len(demo_queries)} demo queries against '{demo_store_name}'...\n")

    for i, q in enumerate(demo_queries, 1):
        print(f"\n  Demo Query {i}/{len(demo_queries)}: {q['query']}")

        response = run_rag_query(
            query=q["query"],
            vector_store=stores[demo_store_name],
            store_name=demo_store_name,
            llm_client=llm_client,
            embedding_key=embedding_key,
            use_groq=use_groq,
            verbose=False,
        )

        display_response(response)

        # Small delay between API calls to avoid rate limiting
        if use_groq and i < len(demo_queries):
            time.sleep(1.5)

    print_success("All demo queries completed!")


def _run_retrieval_only_demo(stores: dict, demo_queries: list) -> None:
    """
    Runs retrieval ONLY (no LLM generation) — useful when no API key is set.
    Shows which documents are retrieved for each query.
    """
    from embeddings_db import query_vector_store

    demo_store_name = list(stores.keys())[0]
    print(f"  Retrieval-only demo using store: '{demo_store_name}'\n")

    for i, q in enumerate(demo_queries, 1):
        print(f"  [{i}] Query: {q['query']}")
        results = query_vector_store(stores[demo_store_name], q["query"], k=3)
        for j, doc in enumerate(results, 1):
            paper = doc.metadata.get("paper_name", "?")
            page  = doc.metadata.get("page_number", "?")
            snippet = doc.page_content[:150].replace("\n", " ")
            print(f"       {j}. [{paper}, p.{page}] {snippet}...")
        print()


# ===========================================================================
# SECTION 3: Main Orchestration
# ===========================================================================

def run_all(embedding_key: str = "fast", use_groq: bool = True) -> None:
    """
    Runs the complete RAG system pipeline end-to-end.

    Steps executed:
        1. Download 5 papers from ArXiv
        2. Parse PDFs with PyPDFLoader + clean text
        3. Apply dual chunking (Set A: 512, Set B: 1024)
        4. Initialize dual embedding models
        5. Build 4 vector store indices (FAISS×2 + ChromaDB×2)
        6. Run demo queries to demonstrate the full RAG pipeline

    Args:
        embedding_key (str): "fast" or "accurate"
        use_groq      (bool): Whether to use Groq API for LLM generation
    """
    overall_start = time.time()

    print_banner()

    # ---- Step 1: Download ----
    download_results = run_step_1_download()
    if not any(p for p in download_results.values()):
        print_error("No papers were downloaded. Check your internet connection.")
        sys.exit(1)

    # ---- Steps 2 & 3: Parse + Chunk ----
    chunk_sets = run_step_2_and_3_parse_chunk()

    # ---- Steps 4 & 5: Embed + Index ----
    stores = run_step_4_and_5_build_indices(chunk_sets, embedding_key)

    # ---- Step 6: Demo Queries ----
    run_step_6_demo_queries(stores, embedding_key, use_groq)

    # ---- Final Summary ----
    total_elapsed = time.time() - overall_start
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE".center(65))
    print("=" * 65)
    print(f"\n  Total runtime : {total_elapsed:.1f}s")
    print(f"  Papers loaded : {len(download_results)}")
    print(f"  Chunk sets    : Set A ({len(chunk_sets['set_a'])} chunks) + Set B ({len(chunk_sets['set_b'])} chunks)")
    print(f"  Vector stores : {list(stores.keys())}")
    print(f"  Embedding     : {embedding_key} ({config.EMBEDDING_MODELS[embedding_key]})")
    print(f"  LLM backend   : {'Groq API (' + config.GROQ_MODEL + ')' if use_groq else 'local HuggingFace'}")
    print(f"\n  Vector stores persisted to: {config.VECTOR_STORE_DIR}")
    print(f"\n  To launch interactive chat:")
    print(f"    python rag_pipeline.py                     (Groq mode)")
    print(f"    python rag_pipeline.py --no-groq           (local mode)")
    print(f"    python rag_pipeline.py --store chroma_set_b")
    print("=" * 65 + "\n")


# ===========================================================================
# SECTION 4: Script Entry Point with CLI Arguments
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG Research Paper Assistant — Master Orchestration Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Run ALL steps end-to-end
  python main.py --steps download             # Only download papers
  python main.py --steps chunk                # Parse + chunk PDFs
  python main.py --steps build                # Build vector indices (needs chunked data)
  python main.py --steps demo                 # Run demo queries (needs built indices)
  python main.py --steps chat                 # Interactive chat session
  python main.py --embedding accurate         # Use BGE embedding model
  python main.py --no-groq                   # Use local HF pipeline (no API key needed)
        """,
    )
    parser.add_argument(
        "--steps", default="all",
        choices=["all", "download", "chunk", "build", "demo", "chat"],
        help="Which step(s) to run: all | download | chunk | build | demo | chat",
    )
    parser.add_argument(
        "--embedding", default="fast",
        choices=["fast", "accurate"],
        help="Embedding model: fast (MiniLM-L6) or accurate (BGE-Large). Default: fast",
    )
    parser.add_argument(
        "--store", default="faiss_set_a",
        help="Vector store for demo/chat mode. Default: faiss_set_a",
    )
    parser.add_argument(
        "--no-groq", action="store_true",
        help="Use local HuggingFace pipeline instead of Groq API",
    )
    args = parser.parse_args()

    use_groq = not args.no_groq

    # ---- Route to requested step(s) ----

    if args.steps == "all":
        run_all(embedding_key=args.embedding, use_groq=use_groq)

    elif args.steps == "download":
        run_step_1_download()

    elif args.steps == "chunk":
        chunk_sets = run_step_2_and_3_parse_chunk()
        print(f"  Set A: {len(chunk_sets['set_a'])} chunks")
        print(f"  Set B: {len(chunk_sets['set_b'])} chunks")

    elif args.steps == "build":
        chunk_sets = run_step_2_and_3_parse_chunk()
        stores     = run_step_4_and_5_build_indices(chunk_sets, args.embedding)

    elif args.steps == "demo":
        from embeddings_db import load_all_indices
        stores = load_all_indices(embedding_key=args.embedding)
        if not stores:
            print_error("No indices found. Run: python main.py --steps build")
            sys.exit(1)
        run_step_6_demo_queries(stores, args.embedding, use_groq)

    elif args.steps == "chat":
        from embeddings_db import load_all_indices
        from rag_pipeline import (
            get_groq_client, get_huggingface_pipeline, run_interactive_cli
        )

        stores = load_all_indices(embedding_key=args.embedding)
        if not stores:
            print_error("No indices found. Run: python main.py --steps build")
            sys.exit(1)

        if use_groq:
            try:
                llm_client = get_groq_client()
            except ValueError as e:
                print(f"  [WARNING] {e}")
                print("  Switching to local HuggingFace pipeline...")
                llm_client = get_huggingface_pipeline()
                use_groq   = False
        else:
            llm_client = get_huggingface_pipeline()

        run_interactive_cli(
            stores=stores,
            llm_client=llm_client,
            embedding_key=args.embedding,
            use_groq=use_groq,
            default_store=args.store,
        )
