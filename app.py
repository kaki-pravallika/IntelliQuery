import streamlit as st
import time
import os
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_pipeline import IntelliQueryRAG

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="IntelliQuery — Chat with your Documents",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; }

/* Brand header */
.brand-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.25rem;
}
.brand-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
}
.brand-subtitle {
    font-size: 0.85rem;
    color: #6b7280;
    font-weight: 300;
    letter-spacing: 0.04em;
}

/* Chat messages */
.chat-container {
    max-height: 540px;
    overflow-y: auto;
    padding: 0.5rem 0;
    scroll-behavior: smooth;
}
.msg-user {
    background: linear-gradient(135deg, #1e3a5f, #2d5a8e);
    color: #ffffff;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 20%;
    font-size: 0.9rem;
    line-height: 1.55;
    box-shadow: 0 2px 12px rgba(30,58,95,0.18);
}
.msg-bot {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    color: #1e293b;
    padding: 14px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 20% 8px 0;
    font-size: 0.9rem;
    line-height: 1.65;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.msg-bot-answer {
    font-weight: 400;
    color: #1e293b;
    margin-bottom: 10px;
}
.source-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid #e2e8f0;
}
.source-tag {
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.02em;
}

/* Sidebar */
.sidebar-section {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.sidebar-heading {
    font-family: 'Syne', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 10px;
}
.doc-pill {
    background: #e0f2fe;
    color: #0369a1;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    display: inline-block;
    margin: 3px 3px 3px 0;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-top: 8px;
}
.stat-box {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px 12px;
    text-align: center;
}
.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #1e3a5f;
}
.stat-label {
    font-size: 0.7rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Upload area */
.upload-prompt {
    text-align: center;
    padding: 2.5rem 1rem;
    border: 2px dashed #cbd5e1;
    border-radius: 16px;
    color: #94a3b8;
}
.upload-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
.upload-text { font-size: 0.88rem; line-height: 1.6; }

/* Sample questions */
.sample-q {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 0.82rem;
    color: #475569;
    cursor: pointer;
    margin: 4px 0;
    transition: all 0.15s;
}
.sample-q:hover { background: #e0f2fe; color: #0369a1; border-color: #7dd3fc; }

/* Input area */
.stTextInput > div > div > input {
    border-radius: 12px !important;
    border: 1.5px solid #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 10px 16px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #1e3a5f !important;
    box-shadow: 0 0 0 3px rgba(30,58,95,0.08) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1e3a5f, #2d5a8e) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 10px 24px !important;
    font-size: 0.9rem !important;
    width: 100% !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px);
}

/* Status badges */
.badge-ready { background: #dcfce7; color: #166534; border-radius: 20px; padding: 3px 12px; font-size: 0.78rem; font-weight: 600; }
.badge-notready { background: #fef3c7; color: #92400e; border-radius: 20px; padding: 3px 12px; font-size: 0.78rem; font-weight: 600; }

/* Thinking animation */
.thinking { color: #94a3b8; font-style: italic; font-size: 0.85rem; }

/* Welcome banner */
.welcome-banner {
    background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
    border: 1px solid #bae6fd;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 1.5rem;
}
.welcome-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #0c4a6e;
    margin-bottom: 6px;
}
.welcome-text { font-size: 0.85rem; color: #0369a1; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────
if "rag" not in st.session_state:
    with st.spinner("🔧 Loading AI models (first time may take ~30s)..."):
        st.session_state.rag = IntelliQueryRAG()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False
if "input_value" not in st.session_state:
    st.session_state.input_value = ""


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="brand-header">
        <div>
            <div class="brand-title">IntelliQuery</div>
            <div class="brand-subtitle">RAG · FAISS · HuggingFace</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Upload section
    st.markdown('<div class="sidebar-heading">📂 Upload Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⚡ Process Documents"):
            tmp_paths = []
            with tempfile.TemporaryDirectory() as tmpdir:
                for f in uploaded_files:
                    path = os.path.join(tmpdir, f.name)
                    with open(path, "wb") as fp:
                        fp.write(f.read())
                    tmp_paths.append(path)

                with st.spinner("🔍 Chunking & indexing..."):
                    stats = st.session_state.rag.build_index(tmp_paths)
                    st.session_state.docs_processed = True
                    st.session_state.messages = []

            st.success(f"✅ Ready! Indexed {stats['total_chunks']} chunks from {len(stats['documents'])} doc(s).")

    st.markdown("---")

    # Status
    st.markdown('<div class="sidebar-heading">📊 Status</div>', unsafe_allow_html=True)
    rag_stats = st.session_state.rag.get_stats()

    if st.session_state.docs_processed:
        st.markdown('<span class="badge-ready">● Ready to query</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-box"><div class="stat-num">{rag_stats['total_chunks']}</div><div class="stat-label">Chunks</div></div>
            <div class="stat-box"><div class="stat-num">{len(rag_stats['documents'])}</div><div class="stat-label">Docs</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div style="margin-top:10px">', unsafe_allow_html=True)
        for doc in rag_stats["documents"]:
            st.markdown(f'<span class="doc-pill">📄 {doc["filename"]}</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-notready">○ No documents loaded</span>', unsafe_allow_html=True)

    st.markdown("---")

    # Clear chat
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem; color:#94a3b8; line-height:1.7;">
        <b>Tech Stack</b><br>
        🔷 FAISS · cosine similarity<br>
        🔷 Sentence-BERT embeddings<br>
        🔷 Flan-T5 answer generation<br>
        🔷 Streamlit UI<br><br>
        Built by <b>Pravallika Kaki</b>
    </div>
    """, unsafe_allow_html=True)


# ── Main content ──────────────────────────────────────────────
col_main, col_pad = st.columns([1, 0.001])

with col_main:
    # Header
    st.markdown("""
    <div class="brand-header" style="margin-bottom:0.2rem">
        <div>
            <div class="brand-title" style="font-size:2.4rem">IntelliQuery</div>
            <div class="brand-subtitle" style="font-size:0.95rem">AI-powered document intelligence · Ask anything from your PDFs</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='margin-bottom:1.2rem'></div>", unsafe_allow_html=True)

    # Welcome or chat
    if not st.session_state.docs_processed:
        st.markdown("""
        <div class="welcome-banner">
            <div class="welcome-title">👋 Welcome to IntelliQuery</div>
            <div class="welcome-text">
                Upload one or more PDF documents from the sidebar, click <b>Process Documents</b>, 
                and start asking questions in plain English.<br><br>
                ✦ Semantic search over your documents using FAISS<br>
                ✦ Context-aware answers powered by Flan-T5<br>
                ✦ Source citations with every answer
            </div>
        </div>
        <div class="upload-prompt">
            <div class="upload-icon">📄</div>
            <div class="upload-text">No documents loaded yet.<br>Upload PDFs from the <b>sidebar</b> to get started.</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # Sample questions
        if len(st.session_state.messages) == 0:
            st.markdown("**💡 Try asking:**")
            sample_cols = st.columns(2)
            samples = [
                "What is the main topic of this document?",
                "Summarize the key points",
                "What are the conclusions?",
                "List the main findings",
            ]
            for i, q in enumerate(samples):
                with sample_cols[i % 2]:
                    if st.button(q, key=f"sample_{i}"):
                        st.session_state.input_value = q
                        st.rerun()

        # Chat history
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                chat_html += f'<div class="msg-user">🧑 {msg["content"]}</div>'
            else:
                sources_html = ""
                if msg.get("sources"):
                    tags = "".join([f'<span class="source-tag">📄 {s}</span>' for s in msg["sources"]])
                    sources_html = f'<div class="source-tags">{tags}</div>'
                chat_html += f'<div class="msg-bot"><div class="msg-bot-answer">🤖 {msg["content"]}</div>{sources_html}</div>'
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)

        # Input row
        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
        inp_col, btn_col = st.columns([5, 1])
        with inp_col:
            user_input = st.text_input(
                "Ask a question",
                value=st.session_state.input_value,
                placeholder="e.g. What are the key findings in this document?",
                label_visibility="collapsed",
                key="question_input",
            )
        with btn_col:
            ask_clicked = st.button("Ask →")

        if (ask_clicked or user_input) and user_input.strip():
            st.session_state.input_value = ""
            question = user_input.strip()
            st.session_state.messages.append({"role": "user", "content": question})

            with st.spinner("🔍 Searching & generating answer..."):
                result = st.session_state.rag.ask(question)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
            })
            st.rerun()
