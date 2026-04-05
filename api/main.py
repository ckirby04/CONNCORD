"""
FastAPI entrypoint for the Transplant AI Platform.
"""

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

app = FastAPI(
    title="Transplant AI Platform",
    version="0.1.0",
    description="Precision transplant immunology AI platform with RAG-based immunosuppression advisor.",
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
from api.routers import rag, classifier, clonotype

app.include_router(rag.router, prefix="/v1/rag")
app.include_router(classifier.router, prefix="/v1/classify")
app.include_router(clonotype.router, prefix="/v1/clonotype")


@app.get("/health")
def health_check():
    has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return {
        "status": "ok",
        "version": "0.1.0",
        "anthropic_api_key_set": has_api_key,
    }


# Serve static frontend files
from pathlib import Path

static_dir = Path("frontend/static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
