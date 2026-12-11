import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import settings
from core.vector_store import ping_qdrant
from fastapi import FastAPI
from routers.chat import router as chat_router

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Policy Q&A API", version="0.2.0")
app.include_router(chat_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health + cheap Qdrant round-trip (keep-alive for Qdrant Cloud free tier)."""
    qdrant_ok = ping_qdrant()
    if settings.demo_paused:
        status = "paused"
    elif qdrant_ok:
        status = "ok"
    else:
        status = "degraded"
    return {
        "status": status,
        "demo_paused": str(settings.demo_paused).lower(),
        "qdrant": "ok" if qdrant_ok else "error",
    }
