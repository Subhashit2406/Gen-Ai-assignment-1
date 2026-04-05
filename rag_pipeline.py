"""
rag_pipeline.py
===============
Step 6: LLM Integration and Prompt Engineering
-----------------------------------------------
This module implements the full Retrieval-Augmented Generation (RAG) pipeline:

  1. USER QUERY comes in as a natural language question.

  2. RETRIEVAL: The query is embedded and the top-k most similar document chunks
     are fetched from whichever vector store(s) you choose to query.

  3. CONTEXT FORMATTING: Retrieved chunks are assembled into a structured context
     block with clear source attribution (paper name, page number).

  4. PROMPT CONSTRUCTION: The system prompt + context + query are combined into
     a single prompt. The system prompt STRICTLY instructs the LLM to answer
     ONLY from the provided context (no hallucination).

  5. LLM GENERATION: The prompt is sent to the Groq API (LLaMA-3.1) for
     response generation.

  6. The final answer is returned with source metadata for transparency.

Supported LLM Backends:
  - PRIMARY:  Groq API (free, fast, supports LLaMA-3.1 — recommended)
  - FALLBACK: HuggingFace Transformers local pipeline (no API key needed)

Getting a Groq API Key (FREE):
  1. Go to https://console.groq.com/keys
  2. Sign up for free
  3. Create an API key
  4. Set environment variable: $env:GROQ_API_KEY = "your_key"

Usage:
    # Interactive CLI mode
    python rag_pipeline.py

    # With a specific store
    python rag_pipeline.py --store faiss_set_a --model fast
"""

import os
import argparse
import textwrap
from typing import Any
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

import config
from embeddings_db import (
    get_embedding_model,
    load_all_indices,
    build_all_indices,
    query_vector_store,
    query_with_scores,
)
from chunking import load_all_pdfs, get_all_chunk_sets


# ===========================================================================
# SECTION 1: Response Data Container
# ===========================================================================

@dataclass
class RAGResponse:
    """
    Structured container for a complete RAG pipeline response.

    Keeping the answer, sources, and metadata together makes it easy to
    display results in a consistent way across CLI, web, or notebook contexts.

    Attributes:
        query         : The original user question.
        answer        : The LLM-generated answer grounded in retrieved context.
        sources       : List of retrieved Document chunks used as context.
        store_name    : Name of the vector store queried (e.g., "faiss_set_a").
        embedding_key : Embedding model used (e.g., "fast" or "accurate").
        model_name    : LLM model used (e.g., "llama-3.1-8b-instant").
        num_chunks    : Number of context chunks retrieved.
    """
    query:         str
    answer:        str
    sources:       list[Document]
    store_name:    str
    embedding_key: str
    model_name:    str
    num_chunks:    int


# ===========================================================================
# SECTION 2: Context Formatting
# ===========================================================================

def format_context(
    retrieved_docs: list[Document],
    max_context_chars: int = 6000,
) -> str:
    """
    Formats a list of retrieved Document chunks into a structured context string
    that will be inserted into the LLM prompt.

    Each chunk is labeled with its source paper and page number for attribution.
    The formatted context is truncated if it exceeds `max_context_chars` to
    avoid exceeding the LLM's context window.

    Example output:
        [SOURCE 1] Paper: attention_is_all_you_need | Page: 3
        -------------------------------------------------------
        We propose a new simple network architecture, the Transformer,
        based solely on attention mechanisms...

        [SOURCE 2] Paper: lora | Page: 7
        ...

    Args:
        retrieved_docs   (list[Document]): Chunks returned by the vector store.
        max_context_chars (int):           Max total characters in the context block.

    Returns:
        str: Formatted context string ready to be injected into the prompt.
    """
    if not retrieved_docs:
        return "No relevant context was found in the research papers."

    context_parts = []
    total_chars = 0

    for i, doc in enumerate(retrieved_docs, start=1):
        # Extract metadata for source attribution
        paper_name  = doc.metadata.get("paper_name",  "Unknown Paper")
        page_number = doc.metadata.get("page_number", "?")
        chunk_set   = doc.metadata.get("chunk_set",   "")

        # Build a labeled source block
        header = f"[SOURCE {i}] Paper: {paper_name} | Page: {page_number}"
        separator = "-" * len(header)
        block = f"{header}\n{separator}\n{doc.page_content.strip()}"

        # Check if adding this block would exceed our character budget
        if total_chars + len(block) > max_context_chars:
            # Add a truncation notice and stop
            context_parts.append(
                f"[... {len(retrieved_docs) - i + 1} more source(s) omitted due to length ...]"
            )
            break

        context_parts.append(block)
        total_chars += len(block)

    return "\n\n".join(context_parts)


# ===========================================================================
# SECTION 3: Prompt Construction (Prompt Engineering — Rubric Requirement)
# ===========================================================================

def build_prompt(
    user_query: str,
    formatted_context: str,
    system_prompt: str = config.SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """
    Assembles the final prompt in OpenAI chat format (list of message dicts).

    This format is compatible with Groq, OpenAI, and most modern LLM APIs.

    The prompt structure:
      [0] SYSTEM  — Strict instructions (from config.SYSTEM_PROMPT)
      [1] USER    — Retrieved context + question

    The context is injected in the USER message (not the SYSTEM message) because:
      - It varies per query and should be treated as "user-provided" data.
      - Some API providers give SYSTEM messages special handling.
      - Putting variable content in the USER message is more portable.

    Args:
        user_query         (str):  The original user question.
        formatted_context  (str):  The pre-formatted context from `format_context()`.
        system_prompt      (str):  System-level instructions. Defaults to config.SYSTEM_PROMPT.

    Returns:
        list[dict[str, str]]: Chat messages ready for the LLM API.
    """
    # Build the full user message with context injected
    user_message = f"""[RETRIEVED CONTEXT]
{formatted_context}

---

[USER QUESTION]
{user_query}

---

Please answer the above question using ONLY the information from the [RETRIEVED CONTEXT] above.
If no relevant information is found, say so explicitly."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_message},
    ]
    return messages


# ===========================================================================
# SECTION 4: LLM Client Setup
# ===========================================================================

def get_groq_client():
    """
    Returns an initialized Groq API client for LLaMA-3.1 inference.

    Groq provides free, high-throughput inference for open-source models.
    It supports the OpenAI-compatible chat completions API.

    Setup:
      1. Get a free API key at https://console.groq.com/keys
      2. Set it as environment variable GROQ_API_KEY

    Returns:
        groq.Groq: Initialized Groq client.

    Raises:
        ImportError:  If the `groq` package is not installed.
        ValueError:   If no valid API key is found.
    """
    try:
        from groq import Groq
    except ImportError:
        raise ImportError(
            "The 'groq' package is not installed. "
            "Run: pip install groq"
        )

    api_key = config.GROQ_API_KEY

    if not api_key:
        raise ValueError(
            "Groq API key not configured!\n"
            "Please either:\n"
            "  1. Set environment variable: $env:GROQ_API_KEY = 'your_key_here'\n"
            "Get a free key at: https://console.groq.com/keys"
        )

    client = Groq(api_key=api_key)
    print(f"  [✓] Groq client initialized (model: {config.GROQ_MODEL})")
    return client


def get_huggingface_pipeline(
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
    max_new_tokens: int = 512,
):
    """
    FALLBACK: Returns a local HuggingFace text-generation pipeline.

    Use this if you don't have a Groq API key or want fully offline operation.
    Note: Requires downloading the model (~6GB for 3B, ~13GB for 7B).

    Requires a HuggingFace token for gated models like LLaMA:
      - huggingface-cli login

    Args:
        model_name     (str): HuggingFace model ID.
        max_new_tokens (int): Max tokens to generate.

    Returns:
        transformers.Pipeline: A text-generation pipeline.
    """
    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        import torch
    except ImportError:
        raise ImportError("Install transformers and torch: pip install transformers torch")

    print(f"  [↓] Loading local HuggingFace model: '{model_name}'")
    print(f"      (This will download ~3-13GB on first run)")

    # Determine device — use GPU if available for dramatically faster inference
    device = 0 if torch.cuda.is_available() else -1  # 0=GPU, -1=CPU
    device_str = "GPU" if device == 0 else "CPU"
    print(f"      Running on: {device_str}")

    hf_pipeline = pipeline(
        task="text-generation",
        model=model_name,
        device=device,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.1,    # Low temperature for more factual/deterministic answers
        repetition_penalty=1.05,
    )

    print(f"  [✓] Local HuggingFace pipeline ready")
    return hf_pipeline


# ===========================================================================
# SECTION 5: LLM Response Generation
# ===========================================================================

def generate_response_groq(
    messages: list[dict[str, str]],
    client: Any,
    model: str = config.GROQ_MODEL,
    max_tokens: int = config.LLM_MAX_TOKENS,
    temperature: float = 0.1,
) -> str:
    """
    Sends messages to the Groq API and returns the LLM's text response.

    Uses the OpenAI-compatible chat completions API format.
    Temperature is set low (0.1) for more deterministic, factual answers —
    appropriate for RAG over academic papers.

    Args:
        messages    (list[dict]): Chat messages (system + user).
        client                  : Groq client instance.
        model       (str):        Groq model name.
        max_tokens  (int):        Maximum tokens in the response.
        temperature (float):      Controls randomness (0 = deterministic, 1 = creative).

    Returns:
        str: The raw text response from the LLM.
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,          # Nucleus sampling — keeps coherent output
            stream=False,       # Set to True for streaming output
        )
        # Extract the text content from the first completion choice
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"[LLM ERROR] Failed to generate response: {str(e)}"


def generate_response_hf(
    messages: list[dict[str, str]],
    hf_pipeline: Any,
) -> str:
    """
    Generates a response using a local HuggingFace pipeline.

    Formats the chat messages as a single text prompt using the chat template.

    Args:
        messages (list[dict]): Chat messages (system + user).
        hf_pipeline          : HuggingFace text-generation pipeline.

    Returns:
        str: The raw text response from the local LLM.
    """
    try:
        # Use the tokenizer's chat template to format messages correctly
        # This handles the [INST] / <<SYS>> formatting for LLaMA-style models
        full_prompt = hf_pipeline.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        outputs = hf_pipeline(full_prompt)
        generated = outputs[0]["generated_text"]

        # Strip the input prompt from the output (the pipeline includes it)
        answer = generated[len(full_prompt):].strip()
        return answer

    except Exception as e:
        return f"[LLM ERROR] Failed to generate response with local model: {str(e)}"


# ===========================================================================
# SECTION 6: Full RAG Pipeline
# ===========================================================================

def run_rag_query(
    query: str,
    vector_store: VectorStore,
    store_name: str,
    llm_client: Any,
    embedding_key: str = "fast",
    k: int = config.RETRIEVAL_TOP_K,
    use_groq: bool = True,
    verbose: bool = True,
) -> RAGResponse:
    """
    Executes the complete RAG pipeline for a given query.

    Full pipeline:
      1. RETRIEVE  → Query vector store for top-k relevant chunks.
      2. FORMAT    → Assemble retrieved chunks into structured context string.
      3. PROMPT    → Build chat messages with system prompt + context + query.
      4. GENERATE  → Send to LLM (Groq or HF local), get answer.
      5. RETURN    → Wrap everything in a RAGResponse for structured output.

    Args:
        query         (str):          User's natural language question.
        vector_store  (VectorStore):  Pre-built FAISS or ChromaDB store.
        store_name    (str):          Descriptive label for the store (for logging).
        llm_client                  : Groq client or HF pipeline.
        embedding_key (str):          Embedding model key used to build the store.
        k             (int):          Number of context chunks to retrieve.
        use_groq      (bool):         If True, use Groq API; else use HF pipeline.
        verbose       (bool):         If True, print intermediate steps.

    Returns:
        RAGResponse: Full structured response with answer + sources + metadata.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  RAG QUERY")
        print(f"{'='*60}")
        print(f"  Store     : {store_name}")
        print(f"  Model     : {config.GROQ_MODEL if use_groq else 'local-hf'}")
        print(f"  Query     : {query}")
        print(f"  Top-k     : {k}")
        print(f"{'='*60}\n")

    # Step 1: RETRIEVE — find relevant chunks from the vector store
    if verbose:
        print("  [1/4] Retrieving relevant chunks...")

    retrieved_docs = query_vector_store(vector_store, query, k=k)

    if verbose:
        print(f"        Retrieved {len(retrieved_docs)} chunks")
        for i, doc in enumerate(retrieved_docs, 1):
            paper = doc.metadata.get("paper_name", "unknown")
            page  = doc.metadata.get("page_number", "?")
            print(f"        {i}. {paper} (page {page})")

    # Step 2: FORMAT — structure retrieved docs into readable context
    if verbose:
        print("\n  [2/4] Formatting retrieved context...")

    formatted_context = format_context(retrieved_docs)

    # Step 3: PROMPT — build the structured prompt with system instructions
    if verbose:
        print("  [3/4] Building prompt with system instructions...")

    messages = build_prompt(
        user_query=query,
        formatted_context=formatted_context,
        system_prompt=config.SYSTEM_PROMPT,
    )

    # Step 4: GENERATE — send to LLM and get response
    if verbose:
        print("  [4/4] Generating LLM response...\n")

    if use_groq:
        answer = generate_response_groq(messages, llm_client)
        model_label = config.GROQ_MODEL
    else:
        answer = generate_response_hf(messages, llm_client)
        model_label = "local-huggingface"

    # Wrap everything in a structured response object
    response = RAGResponse(
        query=query,
        answer=answer,
        sources=retrieved_docs,
        store_name=store_name,
        embedding_key=embedding_key,
        model_name=model_label,
        num_chunks=len(retrieved_docs),
    )

    return response


# ===========================================================================
# SECTION 7: Result Display
# ===========================================================================

def display_response(response: RAGResponse) -> None:
    """
    Pretty-prints a RAGResponse to the console with formatted sections.

    Shows: answer, source attribution, and pipeline metadata.

    Args:
        response (RAGResponse): The completed RAG response.
    """
    width = 65

    print("\n" + "╔" + "═" * width + "╗")
    print("║" + "  RAG ANSWER".center(width) + "║")
    print("╠" + "═" * width + "╣")

    # Wrap the answer text for readable console output
    answer_lines = textwrap.wrap(response.answer, width=width - 2)
    for line in answer_lines:
        print("║  " + line.ljust(width - 2) + "║")

    print("╠" + "═" * width + "╣")
    print("║" + "  SOURCES".center(width) + "║")
    print("╠" + "═" * width + "╣")

    for i, doc in enumerate(response.sources, 1):
        paper   = doc.metadata.get("paper_name",  "Unknown")
        page    = doc.metadata.get("page_number", "?")
        chunk_s = doc.metadata.get("chunk_size_config", "?")
        line    = f"  [{i}] {paper} | Page {page} | Chunk size: {chunk_s}"
        print("║" + line.ljust(width) + "║")

    print("╠" + "═" * width + "╣")
    print("║" + "  METADATA".center(width) + "║")
    print("╠" + "═" * width + "╣")
    meta_lines = [
        f"  Store      : {response.store_name}",
        f"  Embeddings : {response.embedding_key}",
        f"  LLM Model  : {response.model_name}",
        f"  Chunks Used: {response.num_chunks}",
    ]
    for line in meta_lines:
        print("║" + line.ljust(width) + "║")

    print("╚" + "═" * width + "╝\n")


# ===========================================================================
# SECTION 8: Interactive CLI Mode
# ===========================================================================

def run_interactive_cli(
    stores: dict[str, VectorStore],
    llm_client: Any,
    embedding_key: str,
    use_groq: bool,
    default_store: str = "faiss_set_a",
) -> None:
    """
    Launches an interactive command-line interface for querying the RAG system.

    Users can:
      - Type questions and get RAG-grounded answers.
      - Switch between vector stores mid-session.
      - Type 'stores' to list available stores.
      - Type 'quit' or 'exit' to exit.

    Args:
        stores        (dict[str, VectorStore]): All available vector stores.
        llm_client                            : Groq or HF pipeline client.
        embedding_key (str):                   Embedding model key used.
        use_groq      (bool):                  Whether to use Groq API.
        default_store (str):                   Default store to query.
    """
    print("\n" + "=" * 65)
    print("  RESEARCH PAPER RAG ASSISTANT — Interactive Mode")
    print("=" * 65)
    print(f"  Available stores: {list(stores.keys())}")
    print(f"  Current store   : {default_store}")
    print(f"  Commands        : 'stores' | 'switch <name>' | 'quit'")
    print("=" * 65 + "\n")
    print("READY! Type your query below:\n")

    current_store_name = default_store

    while True:
        try:
            user_input = input("  You → ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  [Exiting RAG Assistant. Goodbye!]")
            break

        if not user_input:
            continue

        # Handle special commands
        if user_input.lower() in ("quit", "exit", "q"):
            print("\n  [Exiting RAG Assistant. Goodbye!]")
            break

        elif user_input.lower() == "stores":
            print(f"\n  Available stores: {list(stores.keys())}")
            print(f"  Current store   : {current_store_name}\n")
            continue

        elif user_input.lower().startswith("switch "):
            new_store = user_input.split(" ", 1)[1].strip()
            if new_store in stores:
                current_store_name = new_store
                print(f"\n  [Switched to store: '{current_store_name}']\n")
            else:
                print(f"\n  [Store '{new_store}' not found. Available: {list(stores.keys())}]\n")
            continue

        # It's a regular query — run the RAG pipeline
        if current_store_name not in stores:
            print(f"\n  [ERROR] Store '{current_store_name}' not loaded.\n")
            continue

        response = run_rag_query(
            query=user_input,
            vector_store=stores[current_store_name],
            store_name=current_store_name,
            llm_client=llm_client,
            embedding_key=embedding_key,
            use_groq=use_groq,
            verbose=False,  # Cleaner output in interactive mode
        )

        display_response(response)


# ===========================================================================
# SECTION 9: Script Entry Point
# ===========================================================================

if __name__ == "__main__":
    """
    Run the full RAG pipeline interactively:
        python rag_pipeline.py

    Options:
        --store    <name>       : Vector store to use (default: faiss_set_a)
        --model    fast|accurate: Embedding model key (default: fast)
        --no-groq               : Use local HF pipeline instead of Groq API
        --build                 : Rebuild indices before querying (skip if already built)
    """
    parser = argparse.ArgumentParser(description="RAG Pipeline for Research Paper Assistant.")
    parser.add_argument("--store", default="faiss_set_a",
                        help="Vector store to query (e.g., faiss_set_a, chroma_set_b)")
    parser.add_argument("--model", choices=["fast", "accurate"], default="fast",
                        help="Embedding model key (fast=MiniLM, accurate=BGE)")
    parser.add_argument("--no-groq", action="store_true",
                        help="Use local HuggingFace pipeline instead of Groq API")
    parser.add_argument("--build", action="store_true",
                        help="Rebuild all vector store indices before querying")
    args = parser.parse_args()

    use_groq = not args.no_groq

    # ---- Step 1: Load or Build Vector Stores ----
    if args.build:
        print("\n[BUILD MODE] Rebuilding all indices...")
        all_docs   = load_all_pdfs(config.DATA_DIR)
        chunk_sets = get_all_chunk_sets(all_docs)
        stores     = build_all_indices(
            chunks_a=chunk_sets["set_a"],
            chunks_b=chunk_sets["set_b"],
            embedding_key=args.model,
        )
    else:
        print("\n[LOAD MODE] Loading existing indices...")
        stores = load_all_indices(embedding_key=args.model)

        if not stores:
            print("[ERROR] No vector stores found!")
            print("        Run: python embeddings_db.py  (to build indices)")
            print("        Or:  python rag_pipeline.py --build  (build + query)")
            exit(1)

    # ---- Step 2: Initialize LLM Client ----
    if use_groq:
        try:
            llm_client = get_groq_client()
        except ValueError as e:
            print(f"\n[WARNING] {e}")
            print("[FALLBACK] Switching to local HuggingFace pipeline...\n")
            llm_client = get_huggingface_pipeline()
            use_groq   = False
    else:
        print("\n[LOCAL MODE] Using local HuggingFace pipeline...")
        llm_client = get_huggingface_pipeline()

    # ---- Step 3: Launch Interactive CLI ----
    run_interactive_cli(
        stores=stores,
        llm_client=llm_client,
        embedding_key=args.model,
        use_groq=use_groq,
        default_store=args.store,
    )
