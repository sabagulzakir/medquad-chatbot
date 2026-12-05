# Onco-Neuro Assistant (MedQuAD + WHO/NHS/MedlinePlus Medical RAG Chatbot)

An end-to-end bilingual (English, Urdu, and Roman Urdu) Retrieval-Augmented Generation (RAG) medical assistant focused on **Cancer & Oncology**, **Neurological Disorders**, and **Mental & Brain Health**, built on **WHO**, **NHS**, **MedlinePlus**, and NIH/NLM **MedQuAD** documents, **BAAI/bge-small-en-v1.5** embeddings, **ChromaDB**, **FastAPI**, **Anthropic Claude / Google Gemini**, and **Streamlit**.

## Project Structure

```text
medquad-rag-chatbot/
├── .streamlit/config.toml        # Green medical Streamlit theme
├── data/
│   └── sample/                   # Bundled MedQuAD sample XML files
├── frontend/
│   └── app.py                    # Streamlit chatbot UI with history & source cards
├── scripts/
│   ├── download_medquad.py       # Downloads full MedQuAD XML repository from GitHub
│   ├── ingest.py                 # Parses XMLs, cleans text, embeds & stores in ChromaDB
│   ├── ingest_trusted.py         # Fetches, chunks & indexes WHO, NHS, and MedlinePlus pages
│   └── run_local.ps1             # Launches FastAPI + Streamlit locally on Windows
├── src/
│   ├── config.py                 # Environment-backed Settings
│   ├── dataset.py                # MedQuAD XML parser, cleaner, chunker, deduplicator, JSONL I/O
│   ├── trusted_sources.py        # WHO, NHS, and MedlinePlus extractor & chunker
│   ├── language.py               # English, Urdu, and Roman Urdu detection & query prep
│   ├── safety.py                 # Input validation and rule-based emergency symptom detection
│   ├── embeddings.py             # BAAI BGE SentenceTransformer wrapper
│   ├── vector_store.py           # Persistent ChromaDB collection manager
│   ├── rag.py                    # Retrieval, cosine relevance filtering, source formatting
│   ├── llm.py                    # Claude & Gemini API clients + grounded prompt rules
│   └── api.py                    # FastAPI app (/health, /stats, /chat, /ingest)
├── tests/                        # Pytest suite covering dataset, RAG, API, and UI helpers
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

## Quick Start

### 1. Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment
```powershell
Copy-Item .env.example .env
# Edit .env and set ANTHROPIC_API_KEY
```

### 3. Ingest Data (Sample or Full MedQuAD)
Quick start with bundled sample XML files:
```powershell
python -m scripts.ingest --sample --reset
```
Or download and ingest the full MedQuAD dataset (~16,400+ QA pairs) plus curated WHO, NHS, and MedlinePlus oncology/neurology/mental-health sources:
```powershell
python -m scripts.download_medquad
python -m scripts.ingest --reset
python -m scripts.ingest_trusted
```

### 4. Run Backend and Frontend
Run both with one script:
```powershell
.\scripts\run_local.ps1
```
Or separately:
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
streamlit run frontend/app.py
```

## Running Tests
```powershell
pytest
```

## Docker Deployment
```bash
cp .env.example .env
# Set ANTHROPIC_API_KEY in .env
docker compose up --build
```
- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
