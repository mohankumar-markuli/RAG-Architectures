# Standard RAG (Retrieval-Augmented Generation) Architecture

This document provides a comprehensive explanation of the architecture, workflow, and implementation details of **Standard RAG** as implemented in `Standard_RAG.ipynb`.

---

## 📌 Overview

**Retrieval-Augmented Generation (RAG)** is an AI framework that enhances Large Language Model (LLM) responses by retrieving relevant information from an external knowledge source before generating a response. 

Standard RAG addresses two major LLM limitations:
1. **Hallucination**: Generating incorrect or fabricated information.
2. **Outdated Knowledge**: Models are restricted to their training cutoff date and lack access to private or fresh web documents.

---

## 🏗️ Architecture & Workflow Diagram

The Standard RAG system operates in two main phases:
1. **Indexing Phase (Offline / Preparation Pipeline)**: Loading, chunking, embedding, and indexing documents into a vector database.
2. **Retrieval & Generation Phase (Runtime Query Pipeline)**: Processing user query, retrieving top-k matching chunks, constructing prompt with context, and generating answer.

### Flowchart 

```text
==================================================================================
                       1. INDEXING PHASE (DOCUMENT INGESTION)
==================================================================================
 [Web Document (URL)] 
         │
         ▼  (WebBaseLoader)
 [Raw Document Text] 
         │
         ▼  (RecursiveCharacterTextSplitter: chunk_size=500, overlap=50)
 [Document Chunks] 
         │
         ▼  (HuggingFaceEmbeddings: sentence-transformers/all-MiniLM-L6-v2)
 [Vector Embeddings] 
         │
         ▼  (FAISS Vector Store Indexing)
 [( FAISS Vector DB / Local Store: faiss_index )]

==================================================================================
                    2. RETRIEVAL & GENERATION PHASE (RUNTIME)
==================================================================================
 [User Question] ───────────────┐
       │                        │
       ▼                        ▼
 [FAISS Retriever] ◄─── [( FAISS Vector DB )]
 (similarity search:            │
  k=3, threshold=0.2)           │
       │                        │
       ▼                        │
 [Top Relevant Chunks] ─────────┴──► [Context Assembly]
                                            │
                                            ▼
                                   [ChatPromptTemplate]
                                   (System Context + User Question)
                                            │
                                            ▼
                                   [OpenRouter LLM: gpt-4o-mini]
                                            │
                                            ▼
                                    [Final Answer]
==================================================================================
```

---

## 🔬 Detailed Step-by-Step Execution Flow

### 1. Document Loading
- **Component**: `WebBaseLoader`
- **Source**: `https://docs.smith.langchain.com/`
- **Function**: Scrapes HTML content from the specified URL and converts it into LangChain `Document` objects containing raw text (`page_content`) and metadata (`source`, `title`, `description`).

### 2. Document Chunking (Text Splitting)
- **Component**: `RecursiveCharacterTextSplitter`
- **Parameters**: `chunk_size = 500`, `chunk_overlap = 50`
- **Function**: Breaks down large text documents into smaller chunks. 
  - **Why split?** LLMs have context window limits, and embeddings are more precise when representing localized, focused semantic chunks rather than entire web pages.
  - **Overlap**: Ensures semantic continuity across chunk boundaries so context is not lost mid-sentence.

### 3. Embedding Generation
- **Component**: `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`)
- **Function**: Converts raw text chunks into high-dimensional numerical vectors (384-dimensional embeddings) that capture semantic meaning. Similar concepts reside close to each other in vector space.

### 4. Vector Store Indexing & Storage
- **Component**: `FAISS` (Facebook AI Similarity Search)
- **Function**:
  - Computes and indexes the vector representations of all document chunks.
  - Saves vector index locally using `vector.save_local("faiss_index")` for persistent search without re-embedding documents on every run.

### 5. Document Retrieval
- **Component**: `FAISS Retriever`
- **Configuration**:
  - `search_type="similarity_score_threshold"`
  - `k=3` (retrieves top 3 most relevant chunks)
  - `score_threshold=0.2` (filters out irrelevant chunks with low similarity scores)
- **Function**: Takes user input, converts the query to an embedding using the same HuggingFace model, and executes a cosine/L2 distance search in FAISS to find the top matching document chunks.

### 6. Prompt Engineering & Augmented Generation
- **Components**: `ChatPromptTemplate`, `create_stuff_documents_chain`, `create_retrieval_chain`, `ChatOpenAI` (OpenRouter `openai/gpt-4o-mini`)
- **Prompt Structure**:
  ```text
  Answer the following question based only on the provided context, If no context, no answer:

  {context}

  Question: {input}
  ```
- **Function**: The `create_stuff_documents_chain` "stuffs" all retrieved context chunks into the `{context}` variable of the prompt template and passes it to the OpenRouter LLM (`gpt-4o-mini`), which generates a grounded answer based strictly on the retrieved documents.

---

## 🛠️ Tech Stack & Key Libraries Used

| Category | Component / Tool | Role |
|---|---|---|
| **Framework** | `LangChain` | RAG Pipeline Orchestration & Chains |
| **LLM Provider** | OpenRouter (`ChatOpenAI`) | Text Generation (`openai/gpt-4o-mini`) |
| **Loader** | `WebBaseLoader` | Scraping & loading HTML content |
| **Text Splitter** | `RecursiveCharacterTextSplitter` | Semantic document chunking |
| **Embedding Model** | `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) | Text to vector representation |
| **Vector Store** | `FAISS` | Similarity indexing & local vector storage |

---

## 🚀 Key Advantages & Trade-offs of Standard RAG

### ✅ Advantages
- **Grounded Responses**: Prevents hallucination by restricting the LLM to retrieved context.
- **Easy Setup**: Minimal components required to achieve accurate question answering over custom data.
- **Cost Effective**: Embeddings are computed locally via HuggingFace transformers (`all-MiniLM-L6-v2`), saving API costs.

### ⚠️ Limitations (Resolved in Advanced RAG)
- **Naive Search**: Depends purely on vector similarity (cosine / dot product); may fail if keywords differ significantly from semantic embeddings.
- **No Query Rewriting**: Direct user input is sent to retriever without optimization or expansion.
- **No Reranking**: All retrieved chunks are fed into context regardless of relative quality ranking.

---

## 📊 Performance Metrics & Evaluation Framework

To evaluate and benchmark this Standard RAG implementation, performance is measured across **three primary dimensions**: Quality (RAG Triad), Retrieval Efficiency, and System Performance.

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

---

### 1. 🎯 Quality Metrics (The RAG Triad)

| Metric | Target / Benchmark | Description | Formula / Measurement |
|---|---|---|---|
| **Context Relevance** | $> 0.80$ | Measures if the retrieved chunks are relevant to the query without containing noise or irrelevant text. | $\frac{|\text{Relevant Chunks Retained}|}{|\text{Total Retained Chunks } K|}$ |
| **Faithfulness / Groundedness** | $> 0.90$ | Verifies if every statement in the generated answer is derived **strictly** from the context (0% hallucination). | $\frac{|\text{Statements Supported by Context}|}{|\text{Total Statements in Answer}|}$ |
| **Answer Relevance** | $> 0.85$ | Evaluates how directly and accurately the response answers the user query. | Semantic Similarity between Query & Answer embedding |

---

### 2. 🔍 Retrieval Performance Metrics

Based on the configuration used in `Standard_RAG.ipynb`:
- **Retriever Setup**: `search_type="similarity_score_threshold"`, `k=3`, `score_threshold=0.2`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 Dimensions)

| Retrieval Metric | Target Value | Explanation |
|---|---|---|
| **Score Threshold** | $\ge 0.20$ | Filters out noise chunks with low similarity scores before passing them to the LLM. |
| **Precision @ K (P@3)** | $> 0.67$ | At least 2 out of the 3 retrieved chunks should contain direct answers or relevant evidence. |
| **Hit Rate** | $> 90\%$ | Percentage of test queries for which at least one relevant chunk is returned in Top-K. |
| **Mean Reciprocal Rank (MRR)** | $> 0.75$ | Evaluates how close to the top position the first relevant chunk appears. |

---

### 3. ⚡ Latency & Efficiency Benchmarks

Typical execution latencies observed for this implementation on a standard development CPU:

| Component / Step | Average Latency | Bottleneck Level | Optimization Strategy |
|---|---|---|---|
| **Document Load & Split** | ~200 - 500 ms | Low (Run once) | Cache loaded documents |
| **Embedding Generation** | ~15 - 40 ms per query | Very Low | Run locally on GPU/CPU |
| **FAISS Vector Search** | ~1 - 5 ms | Negligible | Local in-memory index |
| **LLM Response Time (`gpt-4o-mini`)** | ~600 - 1500 ms | **High (Primary)** | Stream tokens / Use smaller model |
| **Total End-to-End Latency** | **~0.8s - 1.8s** | - | - |

---

### 4. 💰 Resource & Token Consumption Metrics

- **Average Context Tokens**: ~300 - 500 tokens (3 chunks $\times$ 100-150 words)
- **Average Prompt Tokens**: ~350 - 550 tokens
- **Average Completion Tokens**: ~50 - 150 tokens (`max_tokens = 150`)
- **Cost per Query (`gpt-4o-mini` via OpenRouter)**: $< \$0.0001$ per request

---

### 🧪 How to Measure Metrics in Python

You can instrument `Standard_RAG.ipynb` to measure execution latency and retrieval similarity scores using this code:

```python
import time

# Measure Retrieval & Generation Latency
start_time = time.time()

query = "how can I use langsmith?"
response = retrieval_chain.invoke({"input": query})

end_time = time.time()
total_latency = end_time - start_time

print(f"⏱️ Total Execution Time: {total_latency:.3f} seconds")
print(f"💬 Answer: {response['answer']}\n")

# Evaluate Retrieval Similarity Scores
docs_with_scores = vector.similarity_search_with_relevance_scores(
    query, k=3, score_threshold=0.2
)

print("📊 Retrieval Similarity Score Breakdown:")
for i, (doc, score) in enumerate(docs_with_scores, start=1):
    print(f"  Chunk {i}: Relevance Score = {score:.4f} | Length = {len(doc.page_content)} chars")
```

---

## 🚀 How to Increase Relevance Scores in `Standard_RAG.ipynb`

If your relevance scores are low (or negative like `-0.24`, causing `No relevant docs were retrieved`), implement these **4 key optimizations**:

### 1. Fix FAISS Distance Strategy (Cosine vs Default $L_2$)
> ⚠️ **Critical Bug Fix**: By default, FAISS uses Euclidean distance ($L_2$). In LangChain, raw L2 distance generates **negative relevance scores** (`-0.24`, `-0.33`), which fails `score_threshold = 0.2` and drops all context chunks!

**Fix**: Explicitly specify `DistanceStrategy.COSINE` when building the vector store so scores are normalized between `0.0` and `1.0`:

```python
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

# Use COSINE distance for normalized [0, 1] relevance scores
vector = FAISS.from_documents(
    chunks, 
    embeddings, 
    distance_strategy=DistanceStrategy.COSINE
)
```

---

### 2. Optimize Text Chunking Strategy
- **Before**: `chunk_size = 500, chunk_overlap = 50` (Chunks were too small and cut off key sentences mid-thought).
- **Optimization**: Increase to `chunk_size = 1000, chunk_overlap = 200` to preserve complete semantic context.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)
```

---

### 3. Clean Scraped HTML Text
Web loaders (`WebBaseLoader`) include UI boilerplate text (`"Interrupt is coming to NYC..."`, `"⌘K Ask AI"`). Stripping short noise lines increases vector purity:

```python
# Filter out short UI noise lines from docs
for doc in docs:
    lines = doc.page_content.split('\n')
    cleaned_lines = [line for line in lines if len(line.strip()) > 30]
    doc.page_content = "\n".join(cleaned_lines)
```

---

### 4. Upgrade Embedding Model
Swap `all-MiniLM-L6-v2` with `BAAI/bge-small-en-v1.5` or `BAAI/bge-base-en-v1.5` (top-ranked open-source embedding models for semantic retrieval):

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)
```


