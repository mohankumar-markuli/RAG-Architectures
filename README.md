# 🚀 RAG Architectures: Production Engineering & Master Technical Guide

Welcome to the **RAG Architectures** repository! This repository is an end-to-end technical research, implementation, and learning hub for **Retrieval-Augmented Generation (RAG)** systems — ranging from foundational **Native RAG** to cutting-edge **Agentic & Modular RAG** patterns.

---

## 🗺️ RAG Architecture Evolution Roadmap

This repository is structured progressively to guide developers and architects from basic vector search to enterprise multi-agent RAG systems:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           RAG ARCHITECTURE ROADMAP                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   [ 01_Native_RAG ]  ──►  [ 02_Advanced_RAG ]  ──►  [ 03_Modular_RAG ]      │
│   • Web & PDF Loaders     • Pre-Retrieval           • Routing & Intent      │
│   • Text Chunking         • Query Rewriting         • Graph RAG (Graphiti)  │
│   • FAISS Vector DB       • Post-Retrieval Rerank   • Self-Correction       │
│   • OpenRouter LLMs       • Hybrid Search (BM25)    • Multi-Vector Index    │
│           │                         │                         │             │
│           ▼                         ▼                         ▼             │
│   (Current Module)           (Upcoming)                (Upcoming)           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Index & Navigation

| Module Directory | Topic / Focus | Core Technologies | Module Manual |
|---|---|---|---|
| 📂 [`01_Native_RAG`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG) | **Native / Standard RAG** | LangChain, FAISS, HuggingFace, OpenRouter (`gpt-4o-mini`) | [📘 Master Guide](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/explain.md) |
| 📂 `02_Advanced_RAG` *(In Prep)* | **Advanced RAG Patterns** | Cross-Encoder Reranking, HyDE, Multi-Query Expansion, BM25 Hybrid | *Coming Soon* |
| 📂 `03_Modular_RAG` *(In Prep)* | **Modular & Graph RAG** | LangGraph, Semantic Router, Knowledge Graphs, Parent-Child Index | *Coming Soon* |

---

## ⚡ Quick Start & Environment Setup

### 1. Prerequisites
- Python 3.10+ installed
- OpenRouter API Key (or OpenAI / Groq API key)

### 2. Virtual Environment Setup
Create and activate your Python virtual environment:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create or update the `.env` file in the root directory:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
GROQ_API_KEY=your_groq_api_key_here
COHERE_API_KEY=your_cohere_api_key_here
```

---

## 🎯 Module 01 Spotlight: Native RAG

In [`01_Native_RAG`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG), you will find complete working implementations of standard RAG pipelines:

- 📓 [`Standard_RAG.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/Standard_RAG.ipynb): Full RAG pipeline (Document Ingestion $\rightarrow$ Chunking $\rightarrow$ FAISS Vector DB $\rightarrow$ OpenRouter LLM QA).
- 📓 [`OpenRouter_Langchain_chains.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/OpenRouter_Langchain_chains.ipynb): Prompt templates, output parsers (`StrOutputParser`), and OpenRouter LLM chain integration.
- 📓 [`OpenRouter_API_Testing.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/OpenRouter_API_Testing.ipynb): API connectivity and model response validation.
- 📄 [`Resume.pdf`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/Resume.pdf): Sample PDF document for document loader testing.
- 📘 [`explain.md`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/explain.md): Detailed 300+ line technical training manual & evaluation report.

---

## 📊 RAG Triad Evaluation Framework

All RAG architectures in this repository are benchmarked using the **RAG Triad**:

1. **Context Relevance**: Are the retrieved chunks strictly relevant to the user prompt?
2. **Groundedness / Faithfulness**: Is the LLM response generated strictly from the retrieved context (no hallucination)?
3. **Answer Relevance**: Does the response directly solve the user request?

---

## 🤝 Contributing & Research

Feel free to explore notebooks, test edge cases, and run evaluation benchmark scripts. For detailed architectural explanations, refer to the module-specific `explain.md` files.
