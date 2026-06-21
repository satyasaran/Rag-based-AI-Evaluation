# Local PDF RAG (Ollama)

A local RAG (Retrieval-Augmented Generation) app that lets you ask questions
about your own PDF files — fully local, no API keys, no cost. Includes a
**web GUI** with drag-and-drop PDF upload and proper rendering of LaTeX-style
equations (e.g. from Overleaf-generated PDFs).

It uses:
- **[Ollama](https://ollama.com)** to run LLMs and embedding models locally
- **[Chroma](https://www.trychroma.com/)** as a local vector database
- **[LangChain](https://www.langchain.com/)** to glue retrieval + generation together
- **[Streamlit](https://streamlit.io/)** for the local web GUI
- **[MathJax](https://www.mathjax.org/)** to render math equations in the browser
- **[RAGAS](https://docs.ragas.io/)** (optional) to evaluate answer quality

## How it works

1. Upload PDFs in the browser (or drop them into `pdfs/` manually).
2. Click **Build index** — the app reads the PDFs, splits the text into
   chunks, embeds each chunk locally, and stores the embeddings in a Chroma
   vector database (`chroma_db/`).
3. Ask a question in the chat box. The app retrieves the most relevant
   chunks and asks a local LLM to answer using only that context. The model
   is instructed to wrap any equations in LaTeX (`$...$` / `$$...$$`), which
   the browser then renders as proper typeset math via MathJax.

Everything runs on your machine — your PDFs and questions never leave it.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- macOS, Linux, or Windows (WSL recommended on Windows)

## Installation

### 1. Clone this repo

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Pull the required Ollama models

```bash
ollama pull nomic-embed-text   # embedding model
ollama pull mistral            # generation model (or use any model you already have)
```

Check what you already have with:

```bash
ollama list
```

If you'd rather use a different model you already have locally (e.g.
`deepseek-r1:8b` or `gemma3:4b`), see [Configuration](#configuration) below.

## Usage

### Option A — Web GUI (recommended)

```bash
streamlit run app.py
```

This opens a browser tab (usually `http://localhost:8501`):

1. **Sidebar:** drag and drop your PDF file(s) — they're saved into `pdfs/`.
2. Click **Build index**. This embeds the PDFs locally and saves the vector
   store to `chroma_db/`. Re-click this any time you add or change PDFs.
3. Use the chat box at the bottom to ask questions. Equations in answers are
   rendered as proper math, not raw LaTeX text. Each answer also shows which
   PDF page(s) it was drawn from.

### Option B — Command line

If you prefer the terminal instead of the browser:

```bash
# 1. Add PDFs to the pdfs/ folder manually
cp /path/to/your/file.pdf pdfs/

# 2. Build the index
python3 ingest.py

# 3. Ask questions interactively
python3 ask.py
```

Type `exit` or `quit` to stop `ask.py`. Note: the CLI version does not
render LaTeX equations (it prints raw text); use the web GUI for that.

### Option C — Evaluate answer quality (RAGAS)

`evaluate.py` scores how well the pipeline is performing using two RAGAS
metrics that don't require a prepared reference answer:

- **Faithfulness** — does the answer only contain claims actually supported
  by the retrieved PDF chunks? (catches hallucination)
- **Answer Relevancy** — does the answer actually address the question
  asked?

RAGAS currently requires older LangChain package versions that conflict
with the ones `app.py` uses, so run it in a **separate virtual
environment**:

```bash
python3 -m venv venv_eval
source venv_eval/bin/activate        # macOS/Linux

pip install "ragas==0.3.9" "langchain==0.3.30" "langchain-community==0.3.27" \
            "langchain-core==0.3.86" "langchain-ollama==0.3.10" \
            "langchain-openai==0.3.35" "langchain-text-splitters==0.3.11" \
            chromadb pypdf

python3 evaluate.py
```

Make sure `chroma_db/` already exists (run `app.py` or `ingest.py` at least
once first) — `evaluate.py` reads the existing vector store, it doesn't
rebuild it.

Edit the `TEST_QUESTIONS` list near the top of `evaluate.py` to test
questions relevant to your own PDFs. Both metrics are scored by your local
`mistral` model acting as judge — no API calls.

**Interpreting the scores** (0–1, higher is better):
- High Faithfulness + high Answer Relevancy → the answer is accurate and on-topic.
- High Faithfulness + low (often exactly 0.0) Answer Relevancy → the answer
  was likely judged "noncommittal" — a hedge like *"I don't know based on
  the documents"*, or an answer too vague to be matched back to the
  question. This tends to happen on broad/interpretive questions (e.g.
  *"What is this document about?"*) when the strict PDF-only prompt (see
  [Notes & limitations](#notes--limitations)) makes the model reluctant to
  synthesize a summary rather than quote near-verbatim content. It does
  **not** mean the answer was wrong — just evasive or too thin to score as
  relevant.
- Low Faithfulness → the model is adding claims not actually present in
  the retrieved chunks; worth checking the raw answer against the source PDF.

Full results are also saved to `ragas_results.csv` for later inspection.

When done evaluating, switch back to your normal environment:

```bash
deactivate
source venv/bin/activate
```

## Configuration

Key variables near the top of `app.py` (also present in `ingest.py` /
`ask.py` for the CLI versions):

| Variable | Default | Description |
|---|---|---|
| `PDF_DIR` | `"pdfs"` | Folder PDFs are uploaded/read from |
| `DB_DIR` | `"chroma_db"` | Where the vector store is saved |
| `EMBED_MODEL` | `"nomic-embed-text"` | Ollama embedding model |
| `LLM_MODEL` | `"mistral"` | Ollama chat model used to generate answers |
| `TOP_K` | `4` | Number of chunks retrieved per question |

To switch the generation model, change `LLM_MODEL` to any model from
`ollama list`, e.g. `"deepseek-r1:8b"` or `"gemma3:4b"`.

## Project structure

```
.
├── app.py              # Streamlit web GUI (upload + chat + math rendering)
├── ingest.py           # CLI: builds the vector store from PDFs
├── ask.py              # CLI: interactive Q&A over the vector store
├── evaluate.py         # RAGAS evaluation of answer quality (separate venv)
├── requirements.txt    # Python dependencies
├── pdfs/                # Your PDF files (gitignored)
├── chroma_db/            # Generated vector store (gitignored)
├── venv_eval/             # Separate venv for evaluate.py (gitignored)
└── README.md
```

## Notes & limitations

- This app currently has **no conversation memory across questions in the
  underlying retrieval** — each question is retrieved independently, though
  the web GUI does display the full chat history visually in the session.
- **Answers are strictly grounded in your PDFs — nothing else.** The model
  is instructed to use ONLY the retrieved PDF chunks and to say it doesn't
  know if the answer isn't there. This means:
  - If your PDF states an equation but never derives or solves it, asking
    "what is the solution to this equation?" will currently get an
    "I don't know based on the documents" type of answer, even though the
    model could attempt a derivation using general math knowledge.
  - This is intentional, to prevent hallucinated answers being presented as
    if they came from your manuscript.
  - If you want the model to also reason beyond the PDF (e.g. attempt a
    derivation when the PDF doesn't contain one), the prompt in `app.py`
    (the `SYSTEM_INSTRUCTIONS` string) needs to be relaxed to allow general
    knowledge as a clearly labeled fallback — this is not enabled by default.
- Math rendering quality depends on how well the PDF's text layer preserves
  equation structure. PDFs generated from LaTeX/Overleaf typically extract
  well; scanned/image-based PDFs will not (would require OCR, not included).
- Embeddings and generation both run through Ollama, so response speed
  depends on your machine's CPU/GPU.
- Clicking **Build index** rebuilds the entire vector store from scratch
  each time (simple and avoids duplicate chunks, but means re-embedding
  all PDFs even if only one changed).

## License

Add a license of your choice (e.g. MIT) if you plan to make this repo public.

