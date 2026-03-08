from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Application ───────────────────────────────────────────────────────────
    APP_NAME: str = "RAG Chatbot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── Google Drive ──────────────────────────────────────────────────────────
    GOOGLE_CREDENTIALS_FILE: str = "credentials/credentials.json"
    GOOGLE_TOKEN_FILE: str = "credentials/token.json"
    GOOGLE_DRIVE_FOLDER_ID: str = ""  # blank = entire Drive

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = "chroma_db"
    CHROMA_COLLECTION_NAME: str = "rag_documents"

    # ── Embeddings ────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # ── Ollama ────────────────────────────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3"

    # ── RAG Parameters ────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RESULTS: int = 5
    # MMR diversity factor: 1.0 = pure relevance, 0.0 = pure diversity
    MMR_LAMBDA_MULT: float = 0.5

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
    }


# Global settings singleton — import this everywhere
settings = Settings()
