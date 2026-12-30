"""
FastAPI entrypoint for the CONNCORD Platform.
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
    title="CONNCORD Platform",
    version=VERSION,
    description="CONNCORD — Research prototype for transplant immunology with TCR similarity database, rejection classifier, and RAG-based immunosuppression advisor. Not for clinical use.",
)

ALLOWED_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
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
    }


static_dir = Path("frontend/static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
