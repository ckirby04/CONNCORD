# AlloScan

Precision transplant immunology AI platform. Identifies the ~20 CD8+ T cell clones driving kidney allograft rejection, tracks them longitudinally, and recommends evidence-based immunosuppression adjustments — without a biopsy.

Built on findings from Woodle, Hildeman et al. (JCI 2023): combined scRNA-Seq and TCR-a/b sequencing of kidney allograft biopsies under tacrolimus, belatacept, and iscalimab maintenance immunosuppression.

---

## Architecture

```
Layer 1 (Detection)      App 1: Rejection Classifier  |  App 2: Clonotype Detector
Layer 2 (Monitoring)     App 3: Urine Monitor         |  App 5: Longitudinal Tracker
Layer 3 (Decision)       App 4: RAG IS Advisor  <-- active
```

**Clinical workflow:** Patient provides urine sample -> scRNA-Seq/scTCR-Seq processing -> expanded alloreactive clone detection -> comparison to prior samples -> evidence-based IS adjustment report -> transplant nephrologist receives structured report.

---

## Current Status

**App 4 (RAG Immunosuppression Advisor)** is fully operational:

- Extracts CD8EXP gene signatures across 8 therapeutic pathway panels
- Retrieves relevant transplant immunology literature via FAISS/TF-IDF
- Generates structured IS recommendation reports via Claude API
- Returns drug-specific assessments with sensitivity/resistance markers, confidence scores, and cited evidence
- FastAPI endpoints + interactive web frontend

**Data pipeline** stubs are in place for all 5 apps (ingestion, QC, integration, annotation, TCR assembly).

---

## Quick Start

```bash
# Clone
git clone https://github.com/ckirby04/AlloScan.git
cd AlloScan

# Install dependencies
pip install -e ".[rag,api,dev]"

# Set up environment
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# Run demo (generates reports for 3 synthetic patients)
python scripts/demo.py

# Start API server
uvicorn api.main:app --reload
# Open http://localhost:8000/static/index.html
```

---

## Repository Structure

```
AlloScan/
├── pipeline/                    # Data processing pipeline
│   ├── ingestion/               # Cell Ranger -> AnnData
│   ├── qc/                      # Cell/sample quality control
│   ├── integration/             # Multi-sample integration (Harmony)
│   ├── annotation/              # Cell type + CD8 subset annotation
│   └── tcr_assembly/            # V(D)J clonotype calling
│
├── apps/
│   ├── app1_classifier/         # Rejection classifier (multi-scale DL)
│   ├── app2_clonotype/          # Clonotype expansion detector
│   ├── app3_urine/              # Urine-based rejection monitor
│   ├── app4_rag/                # IS advisor (RAG) <-- active
│   │   ├── extract_signature.py # CD8EXP gene panel extraction
│   │   ├── build_corpus.py      # Literature corpus construction
│   │   ├── index_corpus.py      # FAISS/TF-IDF indexing
│   │   ├── rag_engine.py        # Retrieval + Claude API + report gen
│   │   └── schemas.py           # ISReport, DrugAssessment, RiskFlag
│   └── app5_longitudinal/       # Longitudinal clone tracker
│
├── api/
│   ├── main.py                  # FastAPI entrypoint
│   ├── routers/rag.py           # App 4 endpoints
│   └── schemas/rag.py           # Request/response models
│
├── data/
│   └── drug_targets/            # Drug-gene mapping (5 IS drugs)
│
├── frontend/static/             # Demo web UI
├── scripts/demo.py              # CLI demo script
├── tests/                       # 18 passing tests
└── models/                      # Weights, configs, evaluation
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/rag/report` | Generate IS recommendation report |
| POST | `/v1/rag/report/from-signature` | Report from pre-extracted signature |
| GET | `/v1/rag/drug-map` | Drug-gene target mappings |
| GET | `/health` | Health check |

---

## App 4: RAG IS Advisor

Takes a patient's scRNA-Seq profile, extracts the CD8EXP gene signature across 8 pathway panels, retrieves relevant literature, and generates a structured clinical report via Claude.

**Gene panels analyzed:**
- mTOR pathway (MTOR, RPTOR, RICTOR, TSC1, TSC2)
- Exhaustion markers (TOX, PDCD1, HAVCR2, LAG3, TIGIT)
- Activation/cytotoxicity (PRF1, GZMB, IFNG)
- FKBP/calcineurin (FKBP1A, PPP3CA, NFATC1)
- Costimulation (CD28, CD80, CD86)
- CD40 pathway (CD40, CD40LG)
- TNF family (TNFSF10, TNFRSF9)
- Purine synthesis (IMPDH1, IMPDH2)

**Drug assessments** for: tacrolimus, belatacept, iscalimab, everolimus, MMF

**Output:** Structured ISReport with per-drug recommendations (continue/switch/add/reduce/avoid), sensitivity and resistance markers, risk flags, evidence citations, and calibrated confidence scores.

---

## Build Order

| Phase | Application | Status |
|-------|-------------|--------|
| 0 | Data pipeline | Stubs complete |
| 1 | App 4 - RAG IS Advisor | **Operational** |
| 2 | App 2 - Clonotype detector | Planned |
| 3 | App 1 - Rejection classifier | Planned |
| 4 | App 5 - Longitudinal tracker | Planned |
| 5 | App 3 - Urine monitor | Planned |

---

## Testing

```bash
pytest tests/ -v
# 18 tests passing (unit + integration)
```

---

## Data Compliance

- All development uses synthetic fixtures (no real patient data in repo)
- `.gitignore` excludes: `data/raw/`, `data/processed/`, `data/clinical/`, `*.h5ad`, `*.fastq.gz`, `.env`
- HIPAA Safe Harbor de-identification required before any real data integration
- IRB/DUA required before data transfer from collaborating institutions
