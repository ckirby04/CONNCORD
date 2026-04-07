"""
FastAPI entrypoint for the AlloScan Platform.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

VERSION = "0.4.0"

app = FastAPI(
    title="AlloScan Platform",
    version=VERSION,
    description="AlloScan — Precision transplant immunology AI platform with TCR similarity database, rejection classifier, and RAG-based immunosuppression advisor.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.routers import rag, classifier, clonotype, tcr_db

app.include_router(rag.router, prefix="/v1/rag")
app.include_router(classifier.router, prefix="/v1/classify")
app.include_router(clonotype.router, prefix="/v1/clonotype")
app.include_router(tcr_db.router, prefix="/v1/tcr")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "version": VERSION,
        "anthropic_api_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "pinecone_api_key_set": bool(os.environ.get("PINECONE_API_KEY")),
    }


static_dir = Path("frontend/static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
