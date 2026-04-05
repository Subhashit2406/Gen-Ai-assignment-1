"""
config.py
=========
Centralized configuration for the Research Paper RAG System.

All paths, model names, and hyperparameters live here.
Importing this module in any other script gives a single source of truth,
making the system easy to tweak without hunting through multiple files.
"""

import os

# ---------------------------------------------------------------------------
# BASE DIRECTORIES
# ---------------------------------------------------------------------------

# Root of the project (directory that contains this config.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Where downloaded PDFs will be stored
DATA_DIR = os.path.join(BASE_DIR, "data")

# Where persisted vector stores will be stored
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_stores")

# ---------------------------------------------------------------------------
# RESEARCH PAPERS — Name → ArXiv PDF URL
# ---------------------------------------------------------------------------

PAPERS = {
    "attention_is_all_you_need": "https://arxiv.org/pdf/1706.03762.pdf",
    "rag_paper":                 "https://arxiv.org/pdf/2005.11401.pdf",
    "lora":                      "https://arxiv.org/pdf/2106.09685.pdf",
    "qlora":                     "https://arxiv.org/pdf/2305.14314.pdf",
    "llama2":                    "https://arxiv.org/pdf/2307.09288.pdf",
}

# ---------------------------------------------------------------------------
# CHUNKING STRATEGY — Dual chunk configurations (Rubric Requirement)
#
#   Set A  → smaller chunks  → better for pinpoint retrieval
#   Set B  → larger chunks   → better for broad context retrieval
# ---------------------------------------------------------------------------

CHUNK_CONFIGS = {
    "set_a": {"chunk_size": 512,  "chunk_overlap": 50},   # Set A: fine-grained
    "set_b": {"chunk_size": 1024, "chunk_overlap": 100},  # Set B: coarse-grained
}

# ---------------------------------------------------------------------------
# EMBEDDING MODELS — Dual model strategy (Rubric Requirement)
#
#   fast    → lightweight, quick inference (good for prototyping)
#   accurate → heavier, higher quality embeddings (good for production)
# ---------------------------------------------------------------------------

EMBEDDING_MODELS = {
    "fast":     "all-MiniLM-L6-v2",       # 22M params — small & fast
    # Temporarily disabled per user request to save time:
    # "accurate": "BAAI/bge-large-en-v1.5", # 335M params — SOTA retrieval
}

# ---------------------------------------------------------------------------
# VECTOR STORE PATHS
# Each combination of (chunk_set × vector_db) gets its own persistent folder.
#
# Naming convention:  <db>_<chunk_set>
#   e.g. faiss_set_a  →  FAISS index built from Set A chunks
# ---------------------------------------------------------------------------

FAISS_PATHS = {
    "set_a": os.path.join(VECTOR_STORE_DIR, "faiss_set_a"),
    "set_b": os.path.join(VECTOR_STORE_DIR, "faiss_set_b"),
}

# CHROMA_PATHS = {
#     "set_a": os.path.join(VECTOR_STORE_DIR, "chroma_set_a"),
#     "set_b": os.path.join(VECTOR_STORE_DIR, "chroma_set_b"),
# }

# ChromaDB collection names (must be unique per collection)
# CHROMA_COLLECTIONS = {
#     "set_a": "research_papers_512",
#     "set_b": "research_papers_1024",
# }

# ---------------------------------------------------------------------------
# RETRIEVAL SETTINGS
# ---------------------------------------------------------------------------

# Number of documents to retrieve for each query (top-k)
RETRIEVAL_TOP_K = 5

# ---------------------------------------------------------------------------
# LLM SETTINGS — Groq API (free tier) with LLaMA-3.1
#
# Get your free API key at: https://console.groq.com/keys
# Set GROQ_API_KEY as an environment variable before running the app.
# Do not hardcode API keys in tracked source files.
# ---------------------------------------------------------------------------

# Primary: Read from environment variable (recommended for security)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")


# Model to use via Groq API — LLaMA-3.1 8B (fast) or 70B (slower, smarter)
GROQ_MODEL = "llama-3.1-8b-instant" # Alternative valid models: "llama-3.1-8b-instant", "qwen/qwen3-32b", "openai/gpt-oss-120b"

# Maximum tokens the LLM should generate in its response
LLM_MAX_TOKENS = 1024

# ---------------------------------------------------------------------------
# SYSTEM PROMPT — Forces the LLM to only use retrieved context
# This is the core "Prompt Engineering" requirement of the rubric.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a precise and rigorous Research Paper Assistant specializing in AI and machine learning literature.

## STRICT RULES YOU MUST FOLLOW:

1. **CONTEXT ONLY**: Answer EXCLUSIVELY using the information provided in the [RETRIEVED CONTEXT] section below. Do NOT use any external knowledge, pre-training data, or assumptions beyond what is explicitly stated in the context.

2. **NO HALLUCINATION**: If the answer to a question cannot be found in the provided context, you MUST respond with:
   "I cannot answer this question based on the provided research paper excerpts."

3. **CITE YOUR SOURCES**: Always reference which paper or section your answer comes from, using the source metadata provided.

4. **BE PRECISE**: Provide structured, academic-quality answers. Use bullet points or numbered lists where appropriate.

5. **SCOPE**: You are only an assistant for the following research papers:
   - "Attention Is All You Need" (Transformers)
   - "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (RAG)
   - "LoRA: Low-Rank Adaptation of Large Language Models"
   - "QLoRA: Efficient Finetuning of Quantized LLMs"
   - "Llama 2: Open Foundation and Fine-Tuned Chat Models"

Do not answer questions outside this scope."""

# ---------------------------------------------------------------------------
# DOWNLOAD SETTINGS
# ---------------------------------------------------------------------------

# Request headers to mimic a browser (some ArXiv mirrors require this)
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Timeout in seconds for HTTP requests
DOWNLOAD_TIMEOUT = 120

# ---------------------------------------------------------------------------
# TEXT CLEANING
# ---------------------------------------------------------------------------

# Maximum consecutive newlines before they get collapsed to 2
MAX_CONSECUTIVE_NEWLINES = 2
