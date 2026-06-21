"""
app.py
Local web GUI for the PDF RAG assistant.

- Upload PDFs directly in the browser
- Builds/updates a local Chroma vector store using Ollama embeddings
- Chat with your PDFs using a local Ollama LLM (e.g. mistral)
- Renders LaTeX-style equations ($...$ and $$...$$) properly via MathJax

Run:
    streamlit run app.py
"""

import os
import re
import shutil
import streamlit as st
import streamlit.components.v1 as components

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PDF_DIR = "pdfs"
DB_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral"
TOP_K = 4

SYSTEM_INSTRUCTIONS = """You are a helpful assistant answering questions using ONLY the
context provided below, which comes from the user's own PDF documents.

If the answer is not contained in the context, say you don't know based on
the provided documents - do not make things up.

IMPORTANT formatting rule: the context below was extracted from a PDF and may
contain raw Unicode math symbols (such as ∂, ∆, √, ², ⃗x, fractions laid out
with line breaks, etc.) instead of proper LaTeX. You must NOT copy these
Unicode symbols as-is. Instead, REWRITE every equation using proper LaTeX
syntax wrapped in dollar signs:
- Use $...$ for inline math and $$...$$ for display/block equations.
- Convert Unicode symbols to LaTeX commands, for example:
  ∂ -> \\partial, ∆ -> \\Delta or \\nabla^2, √ -> \\sqrt{{}}, ⃗x -> \\vec{{x}},
  superscripts like x² -> x^2, subscripts like x_1 -> x_1.
- Write fractions as \\frac{{numerator}}{{denominator}} instead of laying
  them out with line breaks or spacing.
- Example: instead of "∂c/∂t = D 1/r² ∂/∂r (r² ∂c/∂r)", write:
  $$\\frac{{\\partial c}}{{\\partial t}} = D \\frac{{1}}{{r^2}} \\frac{{\\partial}}{{\\partial r}}\\left(r^2 \\frac{{\\partial c}}{{\\partial r}}\\right)$$

Context:
{context}

Question: {question}

Answer:"""

os.makedirs(PDF_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# MathJax rendering helper
# ---------------------------------------------------------------------------

# Common Unicode math symbols -> LaTeX, used as a safety net in case the
# model copies raw PDF text instead of writing proper LaTeX.
UNICODE_TO_LATEX = {
    "∂": r"\partial ",
    "∆": r"\Delta ",
    "∇": r"\nabla ",
    "√": r"\sqrt",
    "∞": r"\infty ",
    "≈": r"\approx ",
    "≠": r"\neq ",
    "≤": r"\leq ",
    "≥": r"\geq ",
    "±": r"\pm ",
    "×": r"\times ",
    "÷": r"\div ",
    "∑": r"\sum ",
    "∏": r"\prod ",
    "∫": r"\int ",
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ",
    "ε": r"\epsilon ", "θ": r"\theta ", "λ": r"\lambda ", "μ": r"\mu ",
    "π": r"\pi ", "σ": r"\sigma ", "τ": r"\tau ", "φ": r"\phi ",
    "ω": r"\omega ", "Γ": r"\Gamma ", "Σ": r"\Sigma ", "Ω": r"\Omega ",
    "²": r"^2", "³": r"^3",
    "⃗": "",  # combining arrow (vector) - drop, handled by superscript-style cleanup below
}


def unicode_math_fallback(text: str) -> str:
    """Replace common Unicode math symbols with LaTeX equivalents.
    Acts as a safety net for cases where the model passes through raw
    PDF text instead of rewriting it as LaTeX."""
    for sym, latex in UNICODE_TO_LATEX.items():
        text = text.replace(sym, latex)
    # collapse "\vec x" style leftovers from the dropped combining arrow into \vec{x}
    text = re.sub(r"\\vec\s*([a-zA-Z])", r"\\vec{\1}", text)
    return text


def render_math(text: str, height: int = 120):
    """Render a block of text containing $...$ / $$...$$ math via MathJax."""
    text = unicode_math_fallback(text)
    html = f"""
    <html>
    <head>
      <script>
        window.MathJax = {{
          tex: {{ inlineMath: [['$', '$']], displayMath: [['$$', '$$']] }},
          svg: {{ fontCache: 'global' }}
        }};
      </script>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-mml-chtml.js"></script>
      <style>
        body {{
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          font-size: 16px;
          line-height: 1.5;
          color: #1a1a1a;
          margin: 0;
          padding: 4px 0;
          white-space: pre-wrap;
        }}
      </style>
    </head>
    <body>
      <div id="content">{text}</div>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


# ---------------------------------------------------------------------------
# RAG backend
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0.1)


def save_uploaded_files(uploaded_files):
    saved_paths = []
    for f in uploaded_files:
        path = os.path.join(PDF_DIR, f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        saved_paths.append(path)
    return saved_paths


def build_index():
    """Load all PDFs in PDF_DIR, chunk them, embed them, and persist to DB_DIR."""
    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        return 0, 0

    all_docs = []
    for fname in pdf_files:
        loader = PyPDFLoader(os.path.join(PDF_DIR, fname))
        all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    # Rebuild fresh each time to avoid stale/duplicate chunks
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)

    embeddings = get_embeddings()
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)

    return len(pdf_files), len(chunks)


def get_retriever():
    embeddings = get_embeddings()
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": TOP_K})


def format_context(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")
        parts.append(f"[Chunk {i} | {source} | page {page}]\n{doc.page_content}")
    return "\n\n".join(parts)


def answer_question(question: str):
    retriever = get_retriever()
    docs = retriever.invoke(question)
    if not docs:
        return "No relevant content found in your PDFs.", []

    context = format_context(docs)
    prompt = SYSTEM_INSTRUCTIONS.format(context=context, question=question)
    llm = get_llm()
    response = llm.invoke(prompt)

    sources = sorted({
        (os.path.basename(d.metadata.get("source", "?")), d.metadata.get("page", "?"))
        for d in docs
    })
    return response.content, sources


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Local PDF RAG", page_icon="📄", layout="wide")
st.title("📄 Local PDF RAG Assistant")
st.caption("Runs fully locally via Ollama — your PDFs and questions never leave your machine.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (question, answer, sources)
if "index_built" not in st.session_state:
    st.session_state.index_built = os.path.isdir(DB_DIR) and len(os.listdir(DB_DIR)) > 0

# --- Sidebar: upload + index management ---
with st.sidebar:
    st.header("1. Upload PDFs")
    uploaded_files = st.file_uploader(
        "Drag and drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        saved = save_uploaded_files(uploaded_files)
        st.success(f"Saved {len(saved)} file(s) to '{PDF_DIR}/'.")

    existing_pdfs = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if existing_pdfs:
        st.write("**PDFs ready to index:**")
        for f in existing_pdfs:
            st.write(f"- {f}")
    else:
        st.info("No PDFs uploaded yet.")

    st.header("2. Build / rebuild index")
    if st.button("Build index", type="primary", disabled=not existing_pdfs):
        with st.spinner("Embedding your PDFs locally... this may take a minute."):
            n_files, n_chunks = build_index()
        st.session_state.index_built = True
        st.success(f"Indexed {n_files} PDF(s) into {n_chunks} chunks.")

    st.divider()
    st.caption(f"Embedding model: `{EMBED_MODEL}`")
    st.caption(f"Chat model: `{LLM_MODEL}`")

# --- Main: chat ---
if not st.session_state.index_built:
    st.warning("Upload PDFs and click **Build index** in the sidebar to get started.")
else:
    # Replay chat history
    for q, a, sources in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            render_math(a, height=max(100, 32 * (a.count("\n") + 4)))
            if sources:
                src_str = ", ".join(f"{s[0]} (p.{s[1]})" for s in sources)
                st.caption(f"Sources: {src_str}")

    question = st.chat_input("Ask a question about your PDFs...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking locally..."):
                answer, sources = answer_question(question)
            render_math(answer, height=max(100, 32 * (answer.count("\n") + 4)))
            if sources:
                src_str = ", ".join(f"{s[0]} (p.{s[1]})" for s in sources)
                st.caption(f"Sources: {src_str}")

        st.session_state.chat_history.append((question, answer, sources))
