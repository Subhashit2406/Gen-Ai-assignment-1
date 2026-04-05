"""
chunking.py
===========
Steps 2 & 3: PDF Parsing + Dual Chunking Strategy
---------------------------------------------------
This module handles:
  1. Loading raw text from PDF files using LangChain's PyPDFLoader.
  2. Cleaning the extracted text (removing excessive newlines, fixing artifacts).
  3. Splitting documents into chunks using TWO different chunk size configurations
     as required by the rubric (Dual Chunking Strategy).

Key Design Decisions:
  - Each loader/splitter is encapsulated in its own function → easy to test/swap.
  - Text cleaning is a separate step so it can be reused independently.
  - Chunk metadata (source, page, chunk_size) is preserved for source attribution
    during RAG retrieval.
  - The `get_all_chunk_sets()` function returns a dict with both chunk sets,
    making it trivial to pass them downstream to embedding/vector store code.

Usage:
    python chunking.py
    (or import functions from other modules)
"""

import os
import re
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


# ===========================================================================
# SECTION 1: Text Cleaning Utilities
# ===========================================================================

def clean_text(text: str) -> str:
    """
    Cleans raw PDF-extracted text by removing common PDF parsing artifacts.

    PDF parsers often introduce:
      - Multiple consecutive blank lines (from line-by-line PDF rendering)
      - Excessive whitespace within lines (from column layout detection)
      - Hyphenated line breaks (e.g., "trans-\nformer" → "transformer")

    Args:
        text (str): Raw text extracted from a PDF page.

    Returns:
        str: Cleaned text suitable for embedding and retrieval.
    """
    if not text:
        return ""

    # Step 1: Normalize line endings (handle \r\n on Windows, \r on old Mac)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Step 2: Fix hyphenated word breaks common in academic PDF layouts
    # e.g., "trans-\nformer" → "transformer"
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Step 3: Collapse runs of more than N consecutive newlines into exactly N
    # This preserves paragraph breaks while removing excessive blank lines
    max_nl = "\n" * config.MAX_CONSECUTIVE_NEWLINES
    pattern = r"\n{" + str(config.MAX_CONSECUTIVE_NEWLINES + 1) + r",}"
    text = re.sub(pattern, max_nl, text)

    # Step 4: Strip leading/trailing whitespace from each line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Step 5: Remove null bytes and other non-printable characters
    # (some PDF encodings leak these into the extracted text)
    text = text.replace("\x00", "").replace("\x0c", "\n")

    # Step 6: Final strip of leading/trailing whitespace
    return text.strip()


# ===========================================================================
# SECTION 2: Single PDF Loader
# ===========================================================================

def load_pdf(filepath: str) -> list[Document]:
    """
    Loads a single PDF file and returns a list of LangChain Document objects —
    one Document per page, with cleaned page content and enriched metadata.

    Uses `PyPDFLoader` from `langchain_community`, which handles:
      - Reading binary PDF format
      - Extracting text per page
      - Attaching basic metadata (source, page number)

    We then augment each document with:
      - Paper name (derived from filename)
      - Total page count
      - Cleaned text

    Args:
        filepath (str): Absolute or relative path to the PDF file.

    Returns:
        list[Document]: Cleaned LangChain Document objects, one per page.

    Raises:
        FileNotFoundError: If the PDF file does not exist at the given path.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"PDF not found: {filepath}")

    print(f"  [↓] Loading: {os.path.basename(filepath)}")

    # PyPDFLoader splits the PDF into one Document per page automatically
    loader = PyPDFLoader(filepath)
    raw_pages: list[Document] = loader.load()

    # Derive a human-readable paper name from the filename
    paper_name = os.path.splitext(os.path.basename(filepath))[0]
    total_pages = len(raw_pages)

    # Clean and enrich each page document
    cleaned_pages = []
    for page_doc in raw_pages:
        # Apply our text cleaning pipeline to the page content
        cleaned_content = clean_text(page_doc.page_content)

        # Skip pages that are effectively empty after cleaning (e.g., figures-only pages)
        if len(cleaned_content.strip()) < 50:
            continue

        # Build enriched metadata — this is critical for source attribution in RAG
        enriched_metadata = {
            **page_doc.metadata,          # Keep original metadata (source, page)
            "paper_name": paper_name,     # Logical name of the paper
            "total_pages": total_pages,   # For context on document size
            "page_number": page_doc.metadata.get("page", 0) + 1,  # 1-indexed page number
        }

        cleaned_pages.append(
            Document(page_content=cleaned_content, metadata=enriched_metadata)
        )

    print(f"       → Loaded {total_pages} pages, kept {len(cleaned_pages)} non-empty pages")
    return cleaned_pages


# ===========================================================================
# SECTION 3: Bulk PDF Loader (All Papers)
# ===========================================================================

def load_all_pdfs(data_dir: str = config.DATA_DIR) -> list[Document]:
    """
    Loads and parses ALL PDF files found in the specified data directory.

    Iterates over every `.pdf` file in `data_dir`, calls `load_pdf()` on each,
    and concatenates the results into a single flat list of Documents.

    This flat list is then passed to the chunking functions in Section 4.

    Args:
        data_dir (str): Directory containing downloaded PDF files.
                        Defaults to config.DATA_DIR.

    Returns:
        list[Document]: All cleaned pages from all PDFs as a flat list.

    Raises:
        ValueError: If no PDF files are found in the directory.
    """
    print("\n" + "=" * 60)
    print("  STEP 2: LOADING AND PARSING PDF DOCUMENTS")
    print("=" * 60)

    # Find all .pdf files in the data directory
    pdf_files = sorted([
        os.path.join(data_dir, fname)
        for fname in os.listdir(data_dir)
        if fname.lower().endswith(".pdf")
    ])

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in '{data_dir}'. "
            "Please run download_data.py first."
        )

    print(f"\n  Found {len(pdf_files)} PDF file(s) in '{data_dir}':\n")

    all_documents: list[Document] = []

    for pdf_path in pdf_files:
        try:
            pages = load_pdf(pdf_path)
            all_documents.extend(pages)
        except Exception as e:
            print(f"  [ERROR] Failed to load '{pdf_path}': {e}")
            continue

    print(f"\n  Total pages loaded across all papers: {len(all_documents)}")
    print("=" * 60 + "\n")

    return all_documents


# ===========================================================================
# SECTION 4: Chunking Functions (Dual Strategy — Rubric Requirement)
# ===========================================================================

def chunk_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
    chunk_set_label: str = "",
) -> list[Document]:
    """
    Splits a list of LangChain Documents into smaller, overlapping text chunks
    using `RecursiveCharacterTextSplitter`.

    About RecursiveCharacterTextSplitter:
      - Tries to split on paragraph separators first (\n\n), then sentences (\n),
        then words (" "), then characters — preserving semantic boundaries.
      - `chunk_overlap` creates a sliding window so context isn't lost at
        chunk boundaries during retrieval.

    Metadata enrichment:
      - Every chunk inherits the parent document's metadata (paper_name, page_number, etc.)
      - We add `chunk_size_config` and `chunk_index` for traceability.

    Args:
        documents       (list[Document]): Input documents (pages) to split.
        chunk_size      (int):            Max characters per chunk.
        chunk_overlap   (int):            Overlap between consecutive chunks.
        chunk_set_label (str):            Label added to metadata (e.g. "set_a").

    Returns:
        list[Document]: List of chunk Documents, each with enriched metadata.
    """
    print(f"  Chunking with size={chunk_size}, overlap={chunk_overlap} [{chunk_set_label}]")

    # Initialize the splitter with our parameters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # These separators are tried in order — prefer semantic boundaries
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,               # Measure in characters (not tokens)
        is_separator_regex=False,
    )

    # Split all documents at once — LangChain handles metadata propagation
    raw_chunks: list[Document] = splitter.split_documents(documents)

    # Enrich each chunk with additional metadata for downstream traceability
    enriched_chunks = []
    for idx, chunk in enumerate(raw_chunks):
        chunk.metadata["chunk_set"]         = chunk_set_label
        chunk.metadata["chunk_size_config"] = chunk_size
        chunk.metadata["chunk_overlap"]     = chunk_overlap
        chunk.metadata["chunk_index"]       = idx           # Global index across all chunks
        enriched_chunks.append(chunk)

    print(f"       → Generated {len(enriched_chunks)} chunks")
    return enriched_chunks


def get_all_chunk_sets(documents: list[Document]) -> dict[str, list[Document]]:
    """
    Applies BOTH chunking configurations to the input documents and returns
    a dictionary containing both chunk sets.

    This is the core "Dual Chunking Strategy" required by the rubric.

    Set A (chunk_size=512,  overlap=50):
      - Produces shorter, more focused chunks.
      - Better for question answering requiring precise factual lookup.
      - Results in MORE chunks overall.

    Set B (chunk_size=1024, overlap=100):
      - Produces longer chunks with more surrounding context.
      - Better for questions requiring broad understanding.
      - Results in FEWER chunks overall.

    Args:
        documents (list[Document]): Full corpus of cleaned page Documents.

    Returns:
        dict[str, list[Document]]: {
            "set_a": [...],  # 512-token chunks
            "set_b": [...],  # 1024-token chunks
        }
    """
    print("\n" + "=" * 60)
    print("  STEP 3: DUAL CHUNKING STRATEGY")
    print("=" * 60)
    print(f"\n  Input: {len(documents)} pages total\n")

    chunk_sets = {}

    for set_key, cfg in config.CHUNK_CONFIGS.items():
        chunks = chunk_documents(
            documents=documents,
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
            chunk_set_label=set_key,
        )
        chunk_sets[set_key] = chunks

    # Print a comparison summary
    print("\n  Chunking Summary:")
    print(f"  {'Set':<10} {'Chunk Size':>12} {'Overlap':>10} {'# Chunks':>10}")
    print(f"  {'-'*44}")
    for set_key, chunks in chunk_sets.items():
        cfg = config.CHUNK_CONFIGS[set_key]
        print(
            f"  {set_key:<10} {cfg['chunk_size']:>12} "
            f"{cfg['chunk_overlap']:>10} {len(chunks):>10}"
        )

    print("=" * 60 + "\n")
    return chunk_sets


# ===========================================================================
# SECTION 5: Inspection Utilities
# ===========================================================================

def inspect_chunks(
    chunks: list[Document],
    n_samples: int = 3,
    label: str = "",
) -> None:
    """
    Prints a few sample chunks to the console for manual inspection.

    Useful during development to verify that chunking is working correctly —
    check that chunk boundaries fall at sensible places and metadata is correct.

    Args:
        chunks    (list[Document]): The chunks to inspect.
        n_samples (int):            Number of sample chunks to display.
        label     (str):            Label for the printout header.
    """
    print(f"\n--- Sample Chunks [{label}] ---")
    for i, chunk in enumerate(chunks[:n_samples]):
        print(f"\n  Chunk {i + 1}:")
        print(f"  Metadata : {chunk.metadata}")
        print(f"  Length   : {len(chunk.page_content)} chars")
        preview = chunk.page_content[:300].replace("\n", "↵")
        print(f"  Content  : {preview}...")
    print("-" * 40)


# ===========================================================================
# SECTION 6: Script Entry Point
# ===========================================================================

if __name__ == "__main__":
    """
    Run this script directly to test PDF loading and chunking:
        python chunking.py
    """
    # Load all PDFs from the data directory
    all_docs = load_all_pdfs(data_dir=config.DATA_DIR)

    # Generate both chunk sets
    chunk_sets = get_all_chunk_sets(all_docs)

    # Inspect a few samples from each set for manual verification
    inspect_chunks(chunk_sets["set_a"], n_samples=2, label="Set A — 512 chars")
    inspect_chunks(chunk_sets["set_b"], n_samples=2, label="Set B — 1024 chars")

    print("\n[✓] Chunking complete. Ready for embedding.")
