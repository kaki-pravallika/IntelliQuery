---
title: IntelliQuery
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
license: mit
short_description: Chat with your PDF documents using RAG + FAISS + HuggingFace
---

# 🔍 IntelliQuery — AI-Powered Document Assistant

> Chat with your PDF documents using Retrieval-Augmented Generation (RAG), FAISS vector search, and HuggingFace LLMs — entirely open-source.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 🧠 What It Does

IntelliQuery lets you upload any PDF document and ask natural language questions about it. It uses a full RAG pipeline:

1. **Extracts** text from PDFs page by page
2. **Chunks** text into overlapping windows for better context coverage
3. **Embeds** chunks using `sentence-transformers/all-MiniLM-L6-v2`
4. **Indexes** embeddings with FAISS (cosine similarity via `IndexFlatIP`)
5. **Retrieves** the top-5 most relevant chunks for your query
6. **Generates** a context-aware answer using `google/flan-t5-base`
7. **Cites** the source documents in every response

---

## 🏗️ Architecture

```
PDF Upload → Text Extraction (pypdf) → Chunking (500 tokens, 50 overlap)
    → Embedding (Sentence-BERT) → FAISS Index
    → Query → Retrieve Top-5 → Flan-T5 Generation → Answer + Citations
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/kaki-pravallika/IntelliQuery.git
cd IntelliQuery
pip install -r requirements.txt
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
IntelliQuery/
├── app.py                  # Streamlit UI
├── src/
│   └── rag_pipeline.py     # Full RAG pipeline
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| PDF Parsing | pypdf |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Search | FAISS (faiss-cpu) |
| Answer Generation | google/flan-t5-base (HuggingFace) |
| Language | Python 3.10+ |

---

## 📊 Performance

| Metric | Value |
|---|---|
| Embedding model | all-MiniLM-L6-v2 (384-dim) |
| Chunk size | 500 tokens, 50 overlap |
| Retrieval | Top-5 FAISS cosine search |
| Avg. response time | ~2–4s (CPU) |

---

## 👩‍💻 Author

**Pravallika Kaki** — B.Tech AIML, SRKR Engineering College
[GitHub](https://github.com/kaki-pravallika) · [LinkedIn](https://www.linkedin.com/in/pravallika-kaki/)

---

## 📄 License

MIT License — free to use, modify, and distribute.
