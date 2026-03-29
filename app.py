import os
import re
import json
import datetime
from dotenv import load_dotenv
import streamlit as st
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────









st.set_page_config(
    page_title="DocMind – Chat with your PDFs",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"   
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
            
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

            button[data-testid="collapsedControl"] {
    display: none !important;
}
.stApp { background: #0d0f14; color: #e8eaf0; }

.main-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2rem;
    font-weight: 600;
    color: #7ee8a2;
    letter-spacing: -1px;
    margin-bottom: 0;
}
.sub-title {
    font-size: 0.85rem;
    color: #556;
    margin-top: 2px;
    margin-bottom: 1.5rem;
}

.doc-badge {
    display: inline-block;
    background: #1a1f2e;
    border: 1px solid #2a3050;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.75rem;
    color: #7ee8a2;
    margin: 2px;
    font-family: 'IBM Plex Mono', monospace;
}

.source-box {
    background: #111622;
    border-left: 3px solid #7ee8a2;
    padding: 8px 12px;
    font-size: 0.78rem;
    color: #8899bb;
    border-radius: 4px;
    margin-top: 6px;
    font-family: 'IBM Plex Mono', monospace;
}

.mode-info {
    font-size: 0.75rem;
    color: #445;
    font-style: italic;
}

div[data-testid="stChatMessage"] {
    background: #111520 !important;
    border-radius: 10px !important;
    margin-bottom: 8px !important;
    border: 1px solid #1e2535 !important;
}

.stChatInputContainer {
    background: #111520 !important;
    border-color: #2a3050 !important;
}

section[data-testid="stSidebar"] {
    background: #0a0c12 !important;
    border-right: 1px solid #1a2035 !important;
}

.stButton > button {
    background: #141927;
    color: #7ee8a2;
    border: 1px solid #2a3a2a;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: #1e2e1e;
    border-color: #7ee8a2;
}

.stat-card {
    background: #111622;
    border: 1px solid #1e2535;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 4px 0;
}
.stat-label { font-size: 0.7rem; color: #445566; font-family: 'IBM Plex Mono', monospace; }
.stat-value { font-size: 1.1rem; color: #7ee8a2; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  MODELS
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return embedding_model, groq_client, chroma_client

embedding_model, groq_client, chroma_client = load_models()


# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────
def chunk_text(text, chunk_size=400, overlap=60):
    """Chunk by words with overlap."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + chunk_size]))
        i += chunk_size - overlap
    return chunks


def index_pdf(pdf_bytes, doc_name):
    """Parse, chunk, embed and store a PDF. Returns (collection, num_chunks, page_count, preview_text)."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_count = len(doc)
    full_text = "".join(page.get_text() for page in doc)
    chunks = chunk_text(full_text)

    col_name = "doc_" + re.sub(r"[^a-z0-9]", "_", doc_name.lower())[:40]
    try:
        chroma_client.delete_collection(name=col_name)
    except:
        pass
    collection = chroma_client.create_collection(name=col_name)

    for idx, chunk in enumerate(chunks):
        emb = embedding_model.encode(chunk).tolist()
        collection.add(ids=[f"c{idx}"], embeddings=[emb], documents=[chunk])

    return collection, len(chunks), page_count, full_text[:3000]


def retrieve_chunks(collection, query, history, n=5):
    """Context-aware retrieval: blend recent history into query."""
    recent = " ".join(m["content"] for m in history[-4:] if m["role"] != "system")
    search_text = f"{recent} {query}".strip()
    emb = embedding_model.encode(search_text).tolist()
    results = collection.query(query_embeddings=[emb], n_results=n)
    return results["documents"][0]


def generate_summary(text_preview):
    """Ask Groq to summarise the document in 3-5 bullet points."""
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{
            "role": "user",
            "content": f"""Summarise this document in 4-6 concise bullet points. 
Focus on the main topics and key takeaways. Be specific.

Document excerpt:
{text_preview[:2500]}

Format: bullet points only, no preamble."""
        }],
        temperature=0.3,
        max_tokens=400
    )
    return resp.choices[0].message.content


def build_answer(question, chunks, history, mode, active_docs):
    """Call Groq with history + context + mode instructions."""
    context = "\n\n---\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(chunks))

    mode_instructions = {
        "💬 Conversational": "Answer naturally and conversationally. Be friendly and thorough.",
        "📋 Bullet Points":  "Always structure your answer as clear bullet points.",
        "⚡ Quick Answer":   "Be extremely concise — 2-3 sentences max.",
        "🎓 Explain Simply": "Explain like you're teaching a beginner. Use analogies and simple language.",
        "🔍 Deep Analysis":  "Provide a detailed, analytical answer. Explore nuances and implications.",
    }

    system = f"""You are DocMind, an expert document analyst assistant.
You are currently analysing: {', '.join(active_docs)}.

Response style: {mode_instructions.get(mode, '')}

Rules:
- Base your answers on the document context provided.
- For follow-ups like "explain more", "elaborate", "go deeper" — expand on the previous answer using the context.
- If context doesn't cover the topic, say so clearly but still try to be helpful.
- When quoting directly from the document, mention it naturally (e.g. "According to the document...").
- Never fabricate facts."""

    messages = [{"role": "system", "content": system}]

    # include prior conversation (cap at 10 turns to manage tokens)
    for msg in history[-20:]:
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    # inject retrieved context with current question
    messages.append({
        "role": "user",
        "content": f"""Relevant document context:
{context}

Question: {question}"""
    })

    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.4,
        max_tokens=1500
    )
    return resp.choices[0].message.content


def suggest_followups(question, answer):
    """Generate 3 smart follow-up questions."""
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{
            "role": "user",
            "content": f"""Based on this Q&A, suggest 3 short follow-up questions the user might want to ask.
Return ONLY a JSON array of 3 strings. No explanation.

Q: {question}
A: {answer[:500]}

Example format: ["Question 1?", "Question 2?", "Question 3?"]"""
        }],
        temperature=0.5,
        max_tokens=150
    )
    raw = resp.choices[0].message.content.strip()
    try:
        start = raw.index("[")
        end = raw.rindex("]") + 1
        return json.loads(raw[start:end])
    except:
        return []


def export_chat(messages, doc_names):
    """Format chat history as markdown string."""
    lines = [
        f"# DocMind Chat Export",
        f"**Documents:** {', '.join(doc_names)}",
        f"**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "---\n"
    ]
    for m in messages:
        if m["role"] == "user":
            lines.append(f"**You:** {m['content']}\n")
        elif m["role"] == "assistant":
            lines.append(f"**DocMind:** {m['content']}\n")
    return "\n".join(lines)


# ─────────────────────────────────────────
#  SESSION STATE INIT
# ─────────────────────────────────────────
for key, default in {
    "messages": [],
    "documents": {},       # {name: {collection, chunks, pages, summary}}
    "active_doc": None,
    "followups": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="main-title">🧠 DocMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Intelligent PDF Chat Assistant</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Upload
    st.markdown("#### 📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Drop PDFs here",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.documents:
                with st.spinner(f"Indexing {uf.name}..."):
                    col, n_chunks, pages, preview = index_pdf(uf.read(), uf.name)
                    summary = generate_summary(preview)
                    st.session_state.documents[uf.name] = {
                        "collection": col,
                        "chunks": n_chunks,
                        "pages": pages,
                        "summary": summary
                    }
                st.success(f"✅ {uf.name}")

    # Document list
    if st.session_state.documents:
        st.markdown("#### 📚 Loaded Documents")
        for doc_name, info in st.session_state.documents.items():
            is_active = st.session_state.active_doc == doc_name
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f'<div class="doc-badge">{"✓ " if is_active else ""}{doc_name[:28]}</div>',
                    unsafe_allow_html=True
                )
            with col2:
                if st.button("✕", key=f"del_{doc_name}", help="Remove"):
                    del st.session_state.documents[doc_name]
                    if st.session_state.active_doc == doc_name:
                        st.session_state.active_doc = None
                    st.rerun()

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="stat-card"><div class="stat-label">PAGES</div><div class="stat-value">{info["pages"]}</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="stat-card"><div class="stat-label">CHUNKS</div><div class="stat-value">{info["chunks"]}</div></div>', unsafe_allow_html=True)

            if len(st.session_state.documents) > 1:
                if st.button(f"{'🔵 Active' if is_active else '⚪ Select'}", key=f"sel_{doc_name}"):
                    st.session_state.active_doc = doc_name
                    st.rerun()
            else:
                st.session_state.active_doc = doc_name

        st.markdown("---")

    # Response mode
    st.markdown("#### ⚙️ Response Mode")
    mode = st.selectbox(
        "Mode",
        ["💬 Conversational", "📋 Bullet Points", "⚡ Quick Answer", "🎓 Explain Simply", "🔍 Deep Analysis"],
        label_visibility="collapsed"
    )
    st.markdown(f'<div class="mode-info">{mode}</div>', unsafe_allow_html=True)

    # Show sources toggle
    show_sources = st.toggle("Show source chunks", value=False)

    st.markdown("---")

    # Actions
    st.markdown("#### 🛠️ Actions")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.followups = []
            st.rerun()
    with col_b:
        if st.session_state.messages and st.session_state.documents:
            chat_md = export_chat(st.session_state.messages, list(st.session_state.documents.keys()))
            st.download_button(
                "💾 Export",
                data=chat_md,
                file_name=f"docmind_chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown"
            )


# ─────────────────────────────────────────
#  MAIN AREA
# ─────────────────────────────────────────
if not st.session_state.documents:
    # Empty state
    st.markdown("""
    <div style="text-align:center; margin-top: 80px;">
        <div style="font-size: 4rem;">🧠</div>
        <div style="font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; color: #7ee8a2; margin: 12px 0;">DocMind</div>
        <div style="color: #445566; font-size: 0.9rem; max-width: 400px; margin: auto;">
            Upload one or more PDFs from the sidebar to start chatting with your documents.
            <br><br>
            Supports multi-document search, follow-up conversations, export and more.
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    active = st.session_state.active_doc
    doc_info = st.session_state.documents.get(active)

    # Document Summary Panel
    if doc_info:
        with st.expander(f"📋 Document Summary — {active}", expanded=False):
            st.markdown(doc_info["summary"])

    # Chat messages
    for msg in st.session_state.messages:
        if msg["role"] in ("user", "assistant"):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if show_sources and msg["role"] == "assistant" and "sources" in msg:
                    for i, src in enumerate(msg["sources"]):
                        st.markdown(
                            f'<div class="source-box">📌 Source {i+1}: {src[:200]}{"..." if len(src) > 200 else ""}</div>',
                            unsafe_allow_html=True
                        )

    # Follow-up suggestions
    if st.session_state.followups:
        st.markdown('<div style="font-size:0.75rem; color:#445566; margin-bottom:4px;">💡 Suggested follow-ups:</div>', unsafe_allow_html=True)
        cols = st.columns(len(st.session_state.followups))
        for i, (col, q) in enumerate(zip(cols, st.session_state.followups)):
            with col:
                if st.button(q, key=f"followup_{i}", use_container_width=True):
                    st.session_state._inject_question = q
                    st.session_state.followups = []
                    st.rerun()

    # Handle injected follow-up question
    injected = st.session_state.pop("_inject_question", None)

    # Chat input
    question = st.chat_input("Ask anything about your document...") or injected

    if question and doc_info:
        collection = doc_info["collection"]
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                chunks = retrieve_chunks(
                    collection,
                    question,
                    st.session_state.messages,
                    n=5
                )
                answer = build_answer(
                    question,
                    chunks,
                    st.session_state.messages,
                    mode,
                    [active]
                )
                st.write(answer)

                if show_sources:
                    for i, src in enumerate(chunks):
                        st.markdown(
                            f'<div class="source-box">📌 Source {i+1}: {src[:200]}{"..." if len(src) > 200 else ""}</div>',
                            unsafe_allow_html=True
                        )

                # Generate follow-ups in background
                followups = suggest_followups(question, answer)
                st.session_state.followups = followups

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": chunks
        })
        st.rerun()

    elif question and not doc_info:
        st.warning("⚠️ Please select or upload a document first!")
