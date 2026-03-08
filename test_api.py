"""
Integration test / demo script for the RAG Chatbot API.

Prerequisites:
  - API server must be running: uvicorn app.main:app --reload
  - Install httpx: pip install httpx

Usage:
  python test_api.py
"""

import json
import sys

try:
    import httpx
except ImportError:
    print("httpx is required: pip install httpx")
    sys.exit(1)

BASE_URL = "http://localhost:8000"
TIMEOUT = 180.0  # Ollama can be slow on first load


def divider(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def print_json(data: dict) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as client:

        # ── 1. Health check ───────────────────────────────────────────────────
        divider("1 — Health Check  GET /health")
        r = client.get("/health")
        print(f"Status: {r.status_code}")
        print_json(r.json())

        # ── 2. Vector store stats ─────────────────────────────────────────────
        divider("2 — Stats  GET /documents/stats")
        r = client.get("/documents/stats")
        print(f"Status: {r.status_code}")
        print_json(r.json())

        # ── 3. Optional: trigger a sync ───────────────────────────────────────
        run_sync = input(
            "\nSync documents from Google Drive now? (y/N): "
        ).strip().lower()
        if run_sync == "y":
            folder_id = input(
                "  Enter folder ID to restrict sync (leave blank for all): "
            ).strip()
            divider("3 — Sync  POST /documents/sync")
            payload = {"folder_id": folder_id or None}
            r = client.post("/documents/sync", json=payload, timeout=600.0)
            print(f"Status: {r.status_code}")
            print_json(r.json())

        # ── 4. List indexed documents ─────────────────────────────────────────
        divider("4 — List Documents  GET /documents/")
        r = client.get("/documents/")
        print(f"Status: {r.status_code}")
        docs = r.json()
        print_json(docs)

        # ── 5. Ask a question ─────────────────────────────────────────────────
        divider("5 — Chat  POST /chat/")
        question = input("\nEnter a question to ask the chatbot: ").strip()
        if not question:
            print("No question entered — skipping.")
            return

        r = client.post("/chat/", json={"question": question})
        print(f"\nStatus: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            print(f"\n🤖  Answer:\n{data['answer']}\n")
            print(f"📄  Sources used ({len(data['source_documents'])}):")
            for i, src in enumerate(data["source_documents"], 1):
                page = f", p.{src['page']}" if src.get("page") else ""
                print(f"  [{i}] {src['source']}{page}")
                print(f"      {src['content'][:200].strip()!r}")
        else:
            print_json(r.json())


if __name__ == "__main__":
    main()
