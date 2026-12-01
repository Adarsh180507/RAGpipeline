# End-to-End Local RAG Pipeline (PDF Knowledge Assistant)

A modular, from-scratch **Retrieval-Augmented Generation (RAG)** pipeline built in Python. This project ingests local PDF documents, splits them into context-preserving chunks, generates dense vector embeddings locally using HuggingFace Sentence Transformers, and persists them in a ChromaDB vector database for fast semantic retrieval and LLM-powered question answering.

---

## Architecture Overview

```text
PDF Directory (./pdf)
       │
       ▼
[1. Ingestion]        PyPDFLoader / PyMuPDFLoader + Custom Metadata Enrichment
       │
       ▼
[2. Chunking]         RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200)
       │
       ▼
[3. Embeddings]       EmbeddingManager (all-MiniLM-L6-v2 → 384-dim vectors)
       │
       ▼
[4. Vector Store]     VectorStore (ChromaDB PersistentClient + HNSW Index)
       │
       ▼
[5. Retrieval & LLM]  Semantic Top-k Search + Grounded LLM Generation (In Progress)
```

---

## Key Features

- **Recursive PDF Ingestion:** Automatically crawls target directories and subdirectories for `.pdf` files, extracting page-level text while attaching custom metadata (`source_file`, `file_type`, `page`) for accurate citations.
- **Structure-Aware Chunking:** Uses `RecursiveCharacterTextSplitter` (`\n\n` → `\n` → ` ` → `""`) with configurable overlap to preserve paragraph and sentence boundaries.
- **Modular Embedding Engine (`EmbeddingManager`):** Wraps `sentence-transformers` (`all-MiniLM-L6-v2`) to run local, privacy-friendly batch encoding into 384-dimensional NumPy arrays without relying on paid embedding APIs.
- **Persistent Vector Storage (`VectorStore`):** Encapsulates ChromaDB (`PersistentClient`) with automatic directory management, UUID-based record tracking, metadata storage, and disk persistence (`./vector_store`).
- **Retrieval & LLM Integration *(Roadmap)*:** Top-$k$ cosine similarity retrieval with metadata filtering, piped into an LLM prompt template for grounded, citation-backed answers.

---

## Tech Stack

- **Language:** Python 3.12
- **Document Processing:** LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`), `pypdf`, `PyMuPDF` (`fitz`)
- **Embeddings & ML:** `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch, NumPy, scikit-learn
- **Vector Database:** ChromaDB (HNSW indexing + SQLite persistence)
- **Environment:** JupyterLab, `venv`

---

## Project Structure

```text
RAG/
├── pdf/                  # Input PDF documents to be indexed
├── text_files/           # Sample text files for loader testing
├── vector_store/         # Persisted ChromaDB database (auto-generated)
├── RAG.ipynb             # Interactive pipeline notebook
├── requirements.txt      # Project dependencies
└── README.md
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Set Up a Python 3.12 Virtual Environment
```bash
python3.12 -m venv rag_env
source rag_env/bin/activate   # On Windows: rag_env\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install numpy sentence-transformers chromadb scikit-learn langchain langchain-community langchain-text-splitters pypdf pymupdf fonttools ipykernel ipywidgets
```

### 4. Register the Jupyter Kernel (Optional)
```bash
python -m ipykernel install --user --name=rag_env --display-name="Python 3.12 (RAG)"
```

### 5. Run the Pipeline
1. Place your PDF files inside the `pdf/` directory.
2. Launch JupyterLab (`jupyter lab`), open `RAG.ipynb`, and select the **Python 3.12 (RAG)** kernel.
3. Run the cells sequentially to ingest documents, generate embeddings, and populate `./vector_store`.

---

## Roadmap

- [x] Directory-level PDF ingestion with metadata enrichment
- [x] Recursive character text splitting with overlap
- [x] Local `EmbeddingManager` using `all-MiniLM-L6-v2`
- [x] Persistent ChromaDB `VectorStore` with UUID tracking
- [ ] Semantic `Retriever` class (Top-$k$ search + similarity score thresholding + metadata filtering)
- [ ] LLM integration for grounded Q&A with source/page citations
- [ ] Evaluation suite (retrieval recall & answer faithfulness)