# 📚 Research Paper RAG Assistant

A **Retrieval-Augmented Generation (RAG)** system for querying 5 foundational AI research papers using dual chunking, dual embedding models, dual vector databases, and LLaMA-3.1 via Groq API.

> **Gen AI Final Assignment** — Highly modular, heavily commented Python codebase.

---

## 🗂 Project Structure

```
Gen Ai Final Assignment/
│
├── config.py           # ⚙️  Centralized config (URLs, paths, model names, prompts)
├── download_data.py    # 📥 Step 1: Download 5 ArXiv papers with retry logic
├── chunking.py         # ✂️  Steps 2+3: PDF parsing + Dual Chunking Strategy
├── embeddings_db.py    # 🧠 Steps 4+5: Dual Embeddings + Dual Vector DBs
├── rag_pipeline.py     # 🤖 Step 6: LLM + Prompt Engineering + RAG pipeline
├── main.py             # 🎯 Master orchestration script
├── requirements.txt    # 📦 All Python dependencies
│
├── data/               # Downloaded PDFs (auto-created)
└── vector_stores/      # Persisted indices (auto-created)
    ├── faiss_set_a/
    ├── faiss_set_b/
    ├── chroma_set_a/
    └── chroma_set_b/
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Set Your Groq API Key

Get a **free** API key from https://console.groq.com/keys

```powershell
# Set in current PowerShell session
$env:GROQ_API_KEY = "your_key_here"
```

### 3. Run the Full Pipeline

```powershell
# Run everything end-to-end (all 6 steps)
python main.py

# Or run steps individually:
python main.py --steps download     # Step 1 only
python main.py --steps chunk        # Steps 2+3 only
python main.py --steps build        # Steps 4+5 only
python main.py --steps demo         # Step 6 demo queries
python main.py --steps chat         # Interactive chat
```

### 4. Interactive Chat Session

```powershell
python rag_pipeline.py
```

---

## 📋 Step-by-Step Guide

### Step 1: Download Papers

```powershell
python download_data.py
```

Downloads to `data/`:
| File | Paper |
|------|-------|
| `attention_is_all_you_need.pdf` | Attention Is All You Need (Transformers) |
| `rag_paper.pdf` | Retrieval-Augmented Generation |
| `lora.pdf` | LoRA: Low-Rank Adaptation |
| `qlora.pdf` | QLoRA: Efficient Finetuning of Quantized LLMs |
| `llama2.pdf` | Llama 2: Open Foundation and Fine-Tuned Chat Models |

---

### Steps 2+3: Parse & Chunk

```powershell
python chunking.py
```

**Dual Chunking Strategy:**
| Set | chunk_size | chunk_overlap | Description |
|-----|-----------|---------------|-------------|
| Set A | `512` | `50` | Shorter chunks — precise factual lookup |
| Set B | `1024` | `100` | Longer chunks — broader context |

---

### Steps 4+5: Embed & Index

```powershell
# Fast mode (MiniLM — ~80MB download, recommended for first run)
python embeddings_db.py

# Accurate mode (BGE-Large — ~1.3GB download, better retrieval quality)
python embeddings_db.py --model accurate

# Query existing indices
python embeddings_db.py --query
```

**Dual Embedding Models:**
| Key | Model | Params | Dim | Speed |
|-----|-------|--------|-----|-------|
| `fast` | `all-MiniLM-L6-v2` | 22M | 384 | ⚡ Fast |
| `accurate` | `BAAI/bge-large-en-v1.5` | 335M | 1024 | 🎯 High Quality |

**All 4 Vector Store Combinations Built:**
| Index | DB | Chunk Set |
|-------|----|-----------|
| `faiss_set_a` | FAISS | 512-char chunks |
| `faiss_set_b` | FAISS | 1024-char chunks |
| `chroma_set_a` | ChromaDB | 512-char chunks |
| `chroma_set_b` | ChromaDB | 1024-char chunks |

---

### Step 6: RAG Pipeline

```powershell
# Interactive chat (Groq API)
python rag_pipeline.py

# Specific store
python rag_pipeline.py --store chroma_set_b

# Accurate embedding model
python rag_pipeline.py --model accurate

# Local HuggingFace pipeline (no API key needed, requires ~6GB download)
python rag_pipeline.py --no-groq

# Build + query in one step
python rag_pipeline.py --build
```

---

## 🔑 Groq API Key (FREE)

1. Go to **https://console.groq.com/keys**
2. Sign up for free (no credit card required)
3. Create an API key
4. Set it in your environment (recommended):
   ```powershell
   $env:GROQ_API_KEY = "<your_groq_api_key>"
   ```

**Model Used**: `llama-3.1-8b-instant` (free tier, very fast)

---

## 📐 Architecture

```
User Query
    │
    ▼
[Query Embedding]   ← HuggingFaceEmbeddings (MiniLM or BGE)
    │
    ▼
[Vector Store]      ← FAISS or ChromaDB
    │  top-k similar chunks
    ▼
[Context Formatter] ← Labeled by paper + page number
    │
    ▼
[Prompt Builder]    ← System Prompt (NO hallucination rule) + Context + Query
    │
    ▼
[LLM Generator]     ← Groq API (LLaMA-3.1-8b) or local HF pipeline
    │
    ▼
[RAGResponse]       ← answer + sources + metadata
```

---

## 🛡️ System Prompt (Anti-Hallucination)

The LLM is given strict instructions:
- Answer **ONLY** from the retrieved paper context
- **Refuse** out-of-scope questions
- **Cite** which paper each fact comes from
- Use structured, academic-quality responses

---

## 💬 Example Queries

```
What is the attention mechanism in Transformers?
How does RAG combine retrieval with language models?
What is Low-Rank Adaptation (LoRA)?
How does QLoRA use 4-bit quantization?
How was Llama 2 fine-tuned for safety?
```

---

## ⚙️ Configuration (config.py)

All key settings are centralized in `config.py`:

```python
CHUNK_CONFIGS = {
    "set_a": {"chunk_size": 512,  "chunk_overlap": 50},
    "set_b": {"chunk_size": 1024, "chunk_overlap": 100},
}

EMBEDDING_MODELS = {
    "fast":     "all-MiniLM-L6-v2",
    "accurate": "BAAI/bge-large-en-v1.5",
}

GROQ_MODEL  = "llama-3.1-8b-instant"
RETRIEVAL_TOP_K = 5
```

---

## 📦 Key Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` | Core RAG framework |
| `langchain-community` | PyPDFLoader, FAISS |
| `langchain-huggingface` | Embedding models |
| `langchain-chroma` | ChromaDB integration |
| `faiss-cpu` | Vector similarity search |
| `chromadb` | Persistent vector store |
| `sentence-transformers` | HuggingFace embeddings |
| `groq` | Groq API client |
| `requests` | PDF downloading |
| `pypdf` | PDF parsing |

---

## 🤝 Troubleshooting

**Q: ChromaDB build fails with "Conflict" error?**  
A: Delete `vector_stores/chroma_*/` and rebuild: `python embeddings_db.py`

**Q: FAISS `allow_dangerous_deserialization` warning?**  
A: This is expected — we set this flag explicitly to load our own trusted index.

**Q: Groq rate limit errors?**  
A: The free tier is generous but has limits. Wait 60s or switch to `--no-groq`.

**Q: PyPDFLoader fails on a PDF?**  
A: Some ArXiv PDFs are scanned images. Try re-downloading with `python download_data.py`.
