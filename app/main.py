import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routers import chat, documents

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## RAG Chatbot powered by Google Drive, ChromaDB & Ollama (llama3)

### Quick-Start Workflow
1. **Sync** your Google Drive documents → `POST /documents/sync`
2. **Ask questions** about them → `POST /chat/`
3. **Manage** indexed documents → `GET/DELETE /documents/`

### Stack
| Layer | Technology |
|---|---|
| LLM | Ollama — llama3 |
| Embeddings | SentenceTransformers — all-MiniLM-L6-v2 |
| Vector DB | ChromaDB (persistent local storage) |
| RAG Framework | LangChain |
| Document Source | Google Drive API v3 |
| Backend | FastAPI |

### Supported File Types
`PDF` · `DOCX` · `TXT` · `Google Docs` (exported as PDF)
""",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(chat.router)
app.include_router(documents.router)

# ── Static Files & UI ─────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ── Root Endpoints ────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"], summary="API info")
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "ui": "/ui",
    }


@app.get("/ui", tags=["Root"], summary="Chat UI", include_in_schema=False)
async def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Root"], summary="Health check")
async def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "llm": f"ollama/{settings.OLLAMA_MODEL}",
        "embeddings": settings.EMBEDDING_MODEL,
        "vector_db": "chromadb",
    }
