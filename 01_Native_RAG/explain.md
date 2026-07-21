# 🎓 Master Technical Manual: Native (Standard) RAG Architecture

> **Module Identifier**: `01_Native_RAG`  
> **Course / Repository**: [RAG Architectures Hub](file:///d:/GitHub/RAG-Architectures/README.md)  
> **Role / Persona**: Senior AI Solutions Architect & Technical Trainer  
> **Target Audience**: AI Developers, Data Scientists, and Software Engineers  

---

## 📌 Executive Summary

Welcome to **Module 01: Native RAG**! This module serves as the foundational cornerstone of the **RAG Architectures** repository. 

Before implementing complex hybrid search, query expansion, or agentic routing, every AI engineer must master **Native (Standard) RAG**. This manual provides a complete architectural breakdown, line-by-line implementation guide, mathematical foundations of vector search, evaluation benchmarks (the RAG Triad), and troubleshooting strategies.

---

## 📂 1. Directory Structure & File Map

Here is the blueprint of the `01_Native_RAG` directory and the exact purpose of each component:

```text
01_Native_RAG/
├── Standard_RAG.ipynb                # 🎯 Main Training Notebook: End-to-end Standard RAG implementation
├── OpenRouter_Langchain_chains.ipynb # 🔗 Auxiliary Notebook: OpenRouter LLM setup & LangChain chain patterns
├── OpenRouter_API_Testing.ipynb      # 🧪 Test Suite: OpenRouter API endpoint & model verification
├── Resume.pdf                        # 📄 Unstructured PDF Document: Used for document loading exercises
├── faiss_index/                      # 💾 Local Vector Database: Serialized FAISS index files (index.faiss & index.pkl)
└── explain.md                        # 📘 Technical Manual: Complete trainer documentation (This document)
```

### Component Analysis

| File / Asset | Technical Description | Primary Objective |
|---|---|---|
| [`Standard_RAG.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/Standard_RAG.ipynb) | End-to-end Native RAG notebook using `WebBaseLoader`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `FAISS`, and `create_retrieval_chain`. | Demonstrates full ingest-to-answer pipeline. |
| [`OpenRouter_Langchain_chains.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/OpenRouter_Langchain_chains.ipynb) | LangChain chain composition using `ChatOpenAI` pointed to OpenRouter endpoint (`openai/gpt-4o-mini`) and `StrOutputParser`. | Teaches LLM chain abstraction and prompt wiring. |
| [`OpenRouter_API_Testing.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/OpenRouter_API_Testing.ipynb) | API connectivity verification script. Validates API key authentication, model availability, and response latency. | Pre-flight validation before running RAG chains. |
| [`Resume.pdf`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/Resume.pdf) | Unstructured candidate resume file. | Hands-on exercise file for PDF loader experiments (`PyPDFLoader`). |
| [`faiss_index/`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/faiss_index) | Binary vector store containing 384-dimensional chunk embeddings indexed with FAISS. | Persistent local vector storage without re-embedding documents. |

---

## 💡 2. The "WHY": Business Rationale & Production Use Cases

### Why Do We Need Native RAG?

Standard LLMs face three major structural challenges in enterprise production:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                           LLM ENTERPRISE LIMITS                          │
├──────────────────────────┬───────────────────────┬───────────────────────┤
│    1. Hallucinations     │  2. Outdated Knowledge│   3. Data Privacy     │
│  Generating confident    │  Models are frozen at │ Proprietary data cannot│
│  yet incorrect facts.    │  training cut-off.    │ be leaked into models.│
└──────────────────────────┴───────────────────────┴───────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                            THE RAG SOLUTION                              │
│  1. Retrieve relevant knowledge dynamically from internal vector DB.    │
│  2. Inject retrieved context into the LLM prompt.                        │
│  3. Instruct model: "Answer ONLY based on the provided context."         │
└──────────────────────────────────────────────────────────────────────────┘
```

### Production Use Cases for Native RAG

1. **Enterprise Knowledge Base Q&A**: Internal assistants answering employee policy questions from Confluence pages or PDF handbooks.
2. **HR Resume Screening**: Automated matching of candidate qualifications in `Resume.pdf` against job descriptions.
3. **Product Technical Support**: Instant question-answering over official API documentation (e.g., LangSmith docs).
4. **Legal Contract QA**: Extracting specific clauses or compliance terms from unstructured legal contracts.

---

## 🏗️ 3. Architecture & Workflow Diagrams

Native RAG executes in **two distinct phases**:
1. **Indexing Phase (Offline Preparation Pipeline)**: Loading, splitting, embedding, and storing text chunks in vector DB.
2. **Retrieval & Generation Phase (Online Runtime Pipeline)**: Processing user input, searching vector DB, augmenting prompt context, and generating response.

### 3.1 Mermaid Workflow Flowchart

```mermaid
flowchart TD
    subgraph Indexing ["1. Indexing Phase (Document Preparation)"]
        nodeA["Web / PDF Source (docs.smith.langchain.com)"] -->|"1. Document Loader"| nodeB["Raw Text Content"]
        nodeB -->|"2. RecursiveCharacterTextSplitter (size=1000, overlap=200)"| nodeC["Document Chunks"]
        nodeC -->|"3. HuggingFaceEmbeddings (all-MiniLM-L6-v2)"| nodeD["Vector Embeddings (384-Dim)"]
        nodeD -->|"4. FAISS (Cosine Distance Strategy)"| nodeE[("FAISS Vector DB (faiss_index)")]
    end

    subgraph Retrieval ["2. Retrieval & Generation Phase (Query Runtime)"]
        nodeF["User Query (e.g., how to use langsmith?)" ] -->|"Embed Query"| nodeG["FAISS Similarity Retriever (k=3, threshold=0.4)"]
        nodeE -.->|"Search Index"| nodeG
        nodeG -->|"Top-k Relevant Chunks"| nodeH["Context Assembly"]
        nodeF --> nodeH
        nodeH -->|"Strict Grounding Prompt"| nodeI["ChatPromptTemplate"]
        nodeI -->|"Formatted Prompt"| nodeJ["OpenRouter LLM (gpt-4o-mini)"]
        nodeJ -->|"Output Parser"| nodeK["Final Answer"]
    end
```

### 3.2 ASCII Text Flowchart (Fallback Visual)

```text
==================================================================================
                       1. INDEXING PHASE (DOCUMENT INGESTION)
==================================================================================
 [ Web Document / PDF Source ] 
         │
         ▼  (WebBaseLoader / PyPDFLoader)
 [ Raw Text Content ] 
         │
         ▼  (RecursiveCharacterTextSplitter: chunk_size=1000, chunk_overlap=200)
 [ Document Chunks ] 
         │
         ▼  (HuggingFaceEmbeddings: sentence-transformers/all-MiniLM-L6-v2)
 [ Dense Vector Embeddings (384D) ] 
         │
         ▼  (FAISS Vector Store with Cosine Distance Strategy)
 [( Local FAISS Storage: faiss_index/ )]

==================================================================================
                    2. RETRIEVAL & GENERATION PHASE (RUNTIME)
==================================================================================
 [ User Question ] ───────────────┐
       │                        │
       ▼                        ▼
 [ FAISS Retriever ] ◄─── [( FAISS Vector DB )]
 (Cosine similarity search:     │
  k=3, score_threshold=0.4)     │
       │                        │
       ▼                        │
 [ Top Relevant Chunks ] ───────┴──► [ Context Assembly ]
                                            │
                                            ▼
                                   [ ChatPromptTemplate ]
                                   ("Answer ONLY based on context")
                                            │
                                            ▼
                                   [ OpenRouter LLM: gpt-4o-mini ]
                                            │
                                            ▼
                                    [ Grounded Answer ]
==================================================================================
```

---

## 🔬 4. Step-by-Step Code Implementation

Here is the exact implementation breakdown from [`Standard_RAG.ipynb`](file:///d:/GitHub/RAG-Architectures/01_Native_RAG/Standard_RAG.ipynb):

### Step 1: Environment Setup & OpenRouter LLM Initialization
We configure OpenRouter as our unified LLM gateway to access `openai/gpt-4o-mini` with zero temperature for deterministic output generation.

```python
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    temperature=0,
    max_tokens=150,
    openai_api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1"
)
```

---

### Step 2: Document Ingestion
Using `WebBaseLoader` to scrape HTML content from technical documentation:

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://docs.smith.langchain.com/")
docs = loader.load()
```

---

### Step 3: Text Splitting (Chunking Strategy)
Raw text must be chunked into manageable sizes. Small chunks preserve semantic focus, while chunk overlap ensures boundary context is retained across splits.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)
```

---

### Step 4: Embedding Generation & FAISS Cosine Indexing
Text chunks are embedded into 384-dimensional vectors using `all-MiniLM-L6-v2`. **Crucially**, we specify `DistanceStrategy.COSINE` to ensure similarity scores are normalized in the $[0.0, 1.0]$ range:

```python
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Build FAISS store using Cosine Distance Strategy
vector = FAISS.from_documents(
    chunks, 
    embeddings, 
    distance_strategy=DistanceStrategy.COSINE
)

# Save vector database locally
vector.save_local("faiss_index")
```

---

### Step 5: Retriever Setup & RAG Chain Assembly
We construct a retriever with a relevance score threshold and assemble the full retrieval-augmented generation chain:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

# 1. Define Prompt Template with Grounding Rules
prompt = ChatPromptTemplate.from_template("""
Answer the following question based only on the provided context. If no context, state 'No answer'.

Context:
{context}

Question: {input}
""")

# 2. Configure Similarity Threshold Retriever
retriever = vector.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.4}
)

# 3. Create RAG Chains
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# 4. Invoke RAG Pipeline
response = retrieval_chain.invoke({"input": "how can I use langsmith?"})
print(response["answer"])
```

---

## 🧮 5. Mathematical Foundation: Cosine Similarity vs. L2 Distance

Vector databases compute the mathematical similarity between query vector $\vec{q}$ and document chunk vector $\vec{d}$:

$$\text{Cosine Similarity} = \cos(\theta) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \|\vec{d}\|} = \frac{\sum_{i=1}^n q_i d_i}{\sqrt{\sum_{i=1}^n q_i^2} \sqrt{\sum_{i=1}^n d_i^2}}$$

- **Range**: $[-1.0, 1.0]$ (or $[0.0, 1.0]$ for normalized text embeddings).
- **Interpretation**: 
  - $1.0$: Identical semantic meaning.
  - $0.7 - 0.9$: High semantic relevance.
  - $< 0.4$: Low similarity or irrelevant text.

> ⚠️ **Why Euclidean ($L_2$) Distance Fails by Default in LangChain FAISS**:  
> By default, FAISS computes squared Euclidean distance $D_{L2} = \|\vec{q} - \vec{d}\|^2$. LangChain converts $D_{L2}$ to relevance scores using $S = 1 - D_{L2}$, which often outputs **negative relevance numbers** (`-0.24`, `-0.33`). Setting `score_threshold = 0.2` on negative scores causes FAISS to discard ALL chunks! Passing `distance_strategy=DistanceStrategy.COSINE` resolves this completely.

---

## 📊 6. Performance Evaluation & The RAG Triad

All RAG architectures in this repository are benchmarked using **The RAG Triad**:

```text
               ┌────────────────────────────────────────────────────────┐
               │                  THE RAG TRIAD METRICS                 │
               └────────────────────────────────────────────────────────┘
                                      ┌───────────┐
                                      │   Query   │
                                      └─────┬─────┘
                                            │
                     Context Relevance      │      Answer Relevance
                    ┌───────────────────────┼───────────────────────┐
                    ▼                       │                       ▼
          ┌───────────────────┐             │             ┌───────────────────┐
          │ Retrieved Context │             │             │ Generated Answer  │
          └─────────┬─────────┘             │             └───────────────────┘
                    │                       │                       ▲
                    └───────────────────────┴───────────────────────┘
                                       Faithfulness
                                      (Groundedness)
```

| Metric | Target Benchmark | Description | Evaluation Method |
|---|---|---|---|
| **Context Relevance** | $> 0.80$ | Measures if retrieved chunks are relevant to query without noise. | $\frac{|\text{Relevant Chunks}|}{|\text{Retrieved Chunks } K|}$ |
| **Faithfulness / Groundedness** | $> 0.90$ | Verifies answer is generated 100% from context (zero hallucination). | $\frac{|\text{Grounded Statements}|}{|\text{Total Statements in Answer}|}$ |
| **Answer Relevance** | $> 0.85$ | Evaluates if generated response directly answers user prompt. | Semantic Similarity (Query, Answer) |

### System Latency Profile

| Component | Average Latency | Bottleneck Level | Optimization Strategy |
|---|---|---|---|
| **Document Load & Split** | ~200 – 500 ms | Low (Run once) | Cache loaded docs |
| **Embedding Generation** | ~15 – 30 ms | Very Low | Run locally on GPU/CPU |
| **FAISS Vector Search** | ~1 – 5 ms | Negligible | In-memory C++ index |
| **OpenRouter LLM (`gpt-4o-mini`)** | ~600 – 1200 ms | **High (Primary)** | Stream tokens |
| **Total End-to-End Latency** | **~0.7s – 1.5s** | - | - |

---

## 🎓 7. Trainer's Troubleshooting & Optimization Guide

### 🚀 4 Steps to Boost Relevance Scores (0.40 $\rightarrow$ 0.80+)

1. **Explicit Cosine Distance**: Always use `distance_strategy=DistanceStrategy.COSINE` in FAISS.
2. **Increase Chunk Size**: Use `chunk_size = 1000` and `chunk_overlap = 200` to preserve complete sentences.
3. **Clean HTML Boilerplate**: Filter out short navigation/button lines (`len(line) > 30`) before chunking.
4. **Upgrade Embeddings**: Swap `all-MiniLM-L6-v2` for top-ranked `BAAI/bge-small-en-v1.5` or `BAAI/bge-base-en-v1.5`.

---

## 🏋️ 8. Student Exercises & Practical Homework

1. **Exercise 1: PDF Resume Ingestion**: Modify `Standard_RAG.ipynb` to load `Resume.pdf` using `PyPDFLoader` from `langchain_community.document_loaders`.
2. **Exercise 2: Relevance Threshold Experiment**: Test query performance with `score_threshold` set to `0.2`, `0.5`, and `0.8`. Observe where out-of-domain queries get correctly filtered out.
3. **Exercise 3: Vector Store Persistence**: Restart your Python kernel and verify that loading the saved index using `FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)` works without re-ingesting documents.
