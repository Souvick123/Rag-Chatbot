# 🤖 RAG Chatbot — Google Drive + ChromaDB + Ollama (llama3)

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that lets you ask natural-language questions about documents stored in your **Google Drive**.

```
┌──────────────────────────────────────────────────────────────┐
│                        RAG Pipeline                          │
│                                                              │
│  Google Drive  ──►  Document Processor  ──►  ChromaDB        │
│  (PDF/DOCX/TXT)     (chunk + embed)          (vector store)  │
│                                                    │         │
│  User Question ──► Retriever ──► Context ──► Ollama llama3   │
│                                                    │         │
│                              Final Answer ◄────────┘         │
└──────────────────────────────────────────────────────────────┘
```

## Stack

| Layer | Technology |
|---|---|
| **Backend** | FastAPI + Uvicorn |
| **RAG Framework** | LangChain 0.2+ |
| **Vector Database** | ChromaDB (local persistent) |
| **LLM** | Ollama — `llama3` |
| **Embeddings** | SentenceTransformers — `all-MiniLM-L6-v2` |
| **Document Source** | Google Drive API v3 |

## Supported Document Types

| Format | MIME Type |
|---|---|
| PDF | `application/pdf` |
| Word Document | `application/vnd.openxmlformats-officedocument.wordprocessingml.document` |
| Plain Text | `text/plain` |
| Google Docs | Exported as PDF automatically |

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python **3.10+** | `python --version` |
| [Ollama](https://ollama.ai) | Must be installed and running |
| Google Cloud account | For Drive API credentials |

---

## Setup Guide

### Step 1 — Enable Google Drive API

1. Go to [Google Cloud Console](https://console.cloud.google.com/) and create (or select) a project.
2. Navigate to **APIs & Services → Library** and enable **Google Drive API**.
3. Go to **APIs & Services → Credentials** and click **Create Credentials → OAuth 2.0 Client ID**.
4. Set *Application type* to **Desktop app**.
5. Click **Download JSON**, rename the file to `credentials.json`, and place it in the `credentials/` folder.

> The first time the server starts (or you call `/documents/sync`), a browser window will open for you to authorise the app. A `token.json` file will be saved automatically for future runs.

### Step 2 — Install Ollama and pull the model

```bash
# Download Ollama from https://ollama.ai and install it, then:
ollama pull llama3
```

Verify Ollama is running:
```bash
ollama serve          # keep this terminal open
curl http://localhost:11434/api/tags
```

### Step 3 — Clone & install the project

```bash
cd c:\Users\souvi\Documents\python-projects\rag-chatbot

# Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# Install all dependencies
pip install -e .
```

### Step 4 — Configure environment

```bash
copy .env.example .env     # Windows
# cp .env.example .env     # macOS / Linux
```

Edit `.env` as needed:

```dotenv
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
GOOGLE_DRIVE_FOLDER_ID=          # optional: restrict to one folder
CHUNK_SIZE=1000
TOP_K_RESULTS=5
```

### Step 5 — Start the API server

```bash
uvicorn app.main:app --reload --port 8000
```

The interactive API docs are at → **http://localhost:8000/docs**

---

## API Reference

### `GET /health`
Health check — confirms the server is up.

---

### `POST /documents/sync`
Sync Google Drive documents into ChromaDB.

**Request body:**
```json
{
  "folder_id": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs"   // optional
}
```

**Response:**
```json
{
  "status": "completed",
  "files_processed": 12,
  "files_failed": 0,
  "message": "Sync complete: 12 file(s) indexed successfully, 0 failed."
}
```

> Omit `folder_id` to sync **all** supported files in your entire Drive.

---

### `POST /chat/`
Ask a question about your documents.

**Request body:**
```json
{
  "question": "What are the key findings in the Q4 financial report?",
  "conversation_id": "conv_001"    // optional
}
```

**Response:**
```json
{
  "answer": "According to the Q4 report, revenue grew by 18% year-over-year...",
  "source_documents": [
    {
      "content": "Q4 revenue reached $4.2B, representing 18% YoY growth...",
      "source": "Q4_Financial_Report_2025.pdf",
      "page": 3
    }
  ],
  "conversation_id": "conv_001"
}
```

---

### `GET /documents/`
List all documents currently indexed in ChromaDB.

---

### `GET /documents/stats`
Get chunk count, document count, and a full document list.

---

### `DELETE /documents/{file_id}`
Remove all chunks for a file from ChromaDB (does **not** delete from Drive).

---

## Quick Demo

```bash
# In a second terminal (server must be running)
python test_api.py
```

Or use `curl`:

```bash
# Sync all Drive files
curl -X POST http://localhost:8000/documents/sync \
     -H "Content-Type: application/json" \
     -d "{}"

# Ask a question
curl -X POST http://localhost:8000/chat/ \
     -H "Content-Type: application/json" \
     -d '{"question": "Summarise the main topics in my documents."}'
```

---

## Project Structure

```
rag-chatbot/
├── app/
│   ├── main.py                   # FastAPI app, middleware, router registration
│   ├── config.py                 # Pydantic settings (reads from .env)
│   ├── models.py                 # Request / Response Pydantic schemas
│   ├── dependencies.py           # @lru_cache singleton providers
│   ├── routers/
│   │   ├── chat.py               # POST /chat/
│   │   └── documents.py          # POST /documents/sync, GET, DELETE
│   └── services/
│       ├── google_drive.py       # OAuth2 auth + file listing/download
│       ├── document_processor.py # PDF/DOCX/TXT → chunked Documents
│       ├── vector_store.py       # ChromaDB wrapper (add/delete/search)
│       └── rag_chain.py          # Retriever + Ollama LLM pipeline
├── credentials/
│   └── README.txt                # Instructions for credentials.json
├── chroma_db/                    # Auto-created — ChromaDB persistent data
├── test_api.py                   # Interactive integration test script
├── pyproject.toml                # Project metadata + dependencies
├── .env.example                  # Environment variable template
├── .gitignore
└── README.md
```

---

## Architecture Deep Dive

### Ingestion Flow (`POST /documents/sync`)

```
GoogleDriveService.list_files()
        │
        ▼ (for each file)
GoogleDriveService.download_file()
        │
        ▼
DocumentProcessor.process_file()
   ├── _extract_pdf()       →  one Document per page
   ├── _extract_docx()      →  one Document per file
   └── _extract_txt()       →  one Document per file
        │
        ▼
RecursiveCharacterTextSplitter  (chunk_size=1000, overlap=200)
        │
        ▼
VectorStoreService.add_documents()
   └── HuggingFaceEmbeddings (all-MiniLM-L6-v2)
              │
              ▼
         ChromaDB (persistent local storage)
```

### Query Flow (`POST /chat/`)

```
User question
      │
      ▼
ChromaDB.similarity_search(k=5)    ← top-k relevant chunks
      │
      ▼
RAG Prompt Template
  [Context: chunk1 + chunk2 + ...]
  [Question: user question         ]
      │
      ▼
OllamaLLM.invoke()   (llama3)
      │
      ▼
Answer + source metadata  →  ChatResponse
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3` | Ollama model to use |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `CHROMA_PERSIST_DIR` | `chroma_db` | ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `rag_documents` | ChromaDB collection name |
| `GOOGLE_DRIVE_FOLDER_ID` | _(empty)_ | Restrict sync to a folder |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Character overlap between chunks |
| `TOP_K_RESULTS` | `5` | Number of chunks retrieved per query |
| `DEBUG` | `false` | Enable debug logging |

---

## Troubleshooting

**`FileNotFoundError: credentials/credentials.json`**
→ Download OAuth credentials from Google Cloud Console and place in `credentials/`.

**`503 Could not connect to Ollama`**
→ Run `ollama serve` in a separate terminal. Verify with `curl http://localhost:11434/api/tags`.

**`llama3` model not found**
→ Run `ollama pull llama3` first.

**Empty answers / "No relevant documents found"**
→ Call `POST /documents/sync` first to index your Drive files.

**Slow first response**
→ Normal — Ollama loads the model into memory on the first request (~10–30s).
