import re
import numpy as np
from pathlib import Path

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ── Config (matches your original choices) ────────────────────
EMBED_MODEL  = "all-MiniLM-L6-v2"
GEN_MODEL    = "google/flan-t5-base"
CHUNK_SIZE   = 500
OVERLAP      = 100
TOP_K        = 3


class IntelliQueryRAG:
    """
    RAG pipeline faithful to your original code, wrapped for Streamlit UI.

    Your original flow:
        extract_text_from_pdf → chunk_text → encode → faiss.IndexFlatL2
        → embed query → index.search → build prompt → pipeline(text2text)

    Changes made to make it production-ready:
        - Wrapped in a class so Streamlit can hold one instance in session state
        - Flan-T5 uses text2text-generation (correct task) not text-generation
        - Added source-file tracking per chunk (for citations in UI)
        - Added get_stats() so sidebar shows live document info
    """

    def __init__(self):
        self.embed_model  = None
        self.generator    = None
        self.index        = None
        self.chunks       = []          # list of {"text": str, "source": str}
        self.doc_metadata = []          # list of {"filename": str, "num_chunks": int, "num_pages": int}
        self._load_models()

    # ── Load models (runs once at startup) ────────────────────
    def _load_models(self):
        self.embed_model = SentenceTransformer(EMBED_MODEL)

        # Flan-T5 is a seq2seq model → correct task is text2text-generation
        self.generator = pipeline(
            "text2text-generation",
            model=GEN_MODEL,
            tokenizer=GEN_MODEL,
            max_new_tokens=300,
        )

    # ── Your original extract function ────────────────────────
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t
        return text

    # ── Your original chunk function ──────────────────────────
    def chunk_text(self, text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - overlap
        return chunks

    # ── Build FAISS index from uploaded PDFs ──────────────────
    def build_index(self, pdf_paths: list[str]) -> dict:
        self.chunks = []
        self.doc_metadata = []
        all_text_chunks = []

        for pdf_path in pdf_paths:
            filename = Path(pdf_path).name
            raw_text = self.extract_text_from_pdf(pdf_path)
            doc_chunks = self.chunk_text(raw_text)

            for c in doc_chunks:
                self.chunks.append({"text": c, "source": filename})
                all_text_chunks.append(c)

            self.doc_metadata.append({
                "filename": filename,
                "num_chunks": len(doc_chunks),
                "num_pages": len(PdfReader(pdf_path).pages),
            })

        # Your original: encode → float32 → IndexFlatL2 → add
        embeddings = self.embed_model.encode(all_text_chunks)
        embeddings = np.array(embeddings).astype("float32")

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)   # your original index type
        self.index.add(embeddings)

        return {"total_chunks": len(self.chunks), "documents": self.doc_metadata}

    # ── Your original query loop, adapted for UI ──────────────
    def ask(self, query: str) -> dict:
        if self.index is None or len(self.chunks) == 0:
            return {
                "answer": "Please upload and process a PDF document first.",
                "sources": [],
            }

        # Your original: embed query → search top K
        query_embedding = self.embed_model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = self.index.search(query_embedding, TOP_K)
        retrieved_chunks   = [self.chunks[i]["text"]   for i in indices[0] if i >= 0]
        source_files       = [self.chunks[i]["source"] for i in indices[0] if i >= 0]

        context = "\n".join(retrieved_chunks)

        # Your original prompt — kept exactly
        prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}

Answer:"""

        # Your original generator call
        response = self.generator(prompt)
        answer   = response[0]["generated_text"].strip()

        return {
            "answer":  answer,
            "sources": list(dict.fromkeys(source_files)),   # unique, order-preserved
        }

    # ── Helpers for Streamlit sidebar ─────────────────────────
    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def get_stats(self) -> dict:
        return {
            "total_chunks": len(self.chunks),
            "documents":    self.doc_metadata,
            "index_ready":  self.index is not None,
        }
