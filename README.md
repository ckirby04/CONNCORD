# CONNCORD

**Compatibility Neural Network for Cellular Organ Rejection Detection** · pronounced *"concord"* · formerly AlloScan

> **Research prototype. Not cleared or validated for clinical use, and not for making treatment decisions.** The cell encoder has been pretrained on a public kidney single-cell atlas (Lake et al. 2023); the rejection classifier has not yet been trained or evaluated on transplant samples.

An early-stage research platform for transplant immunology. It is designed to find the small set of expanded CD8+ T cell clones associated with kidney allograft rejection, follow them over time, and summarize the published evidence on immunosuppression options. A long-term goal is to reduce reliance on repeat biopsies.

Built on findings from Woodle, Hildeman et al. (JCI 2023): combined scRNA-Seq and TCR-a/b sequencing of kidney allograft biopsies under tacrolimus, belatacept, and iscalimab maintenance immunosuppression.

---

## Architecture

```
Layer 1 (Detection)      App 1: Rejection Classifier  |  App 2: Clonotype Detector
Layer 2 (Monitoring)     App 3: Urine Monitor         |  App 5: Longitudinal Tracker
Layer 3 (Decision)       App 4: RAG IS Advisor
```

**Intended workflow (not yet built end to end):** Patient provides urine sample -> scRNA-Seq/scTCR-Seq processing -> expanded alloreactive clone detection -> comparison to prior samples -> evidence-based IS adjustment report -> transplant nephrologist receives structured report.

---

## Current Status

| App | Component | Status |
|-----|-----------|--------|
| App 4 | RAG IS Advisor | **Working demo** — generates reports for synthetic patients via the Claude API |
| App 2 | Clonotype Expansion Detector | **Architecture complete** — 3-model ensemble, ready for data |
| App 1 | Rejection Classifier | **Architecture complete** — multi-scale DL, ready for data |
| App 5 | Longitudinal Tracker | Planned |
| App 3 | Urine Monitor | Planned |
| -- | TCR Similarity Database | **Architecture complete** — Pinecone integration, ESM-2 embeddings |
| -- | Training infrastructure | **Complete** — train/val split, early stopping, full metrics |
| -- | End-to-end pipeline | **Complete** — one command: ingest -> QC -> train |
| -- | Data pipeline | **In progress** — PRJNA974568 FASTQ download running |

**55 tests passing** across all components. Last audit: 2026-04-06.

---

## Quick Start

```bash
# Clone
git clone https://github.com/ckirby04/CONNCORD.git
cd CONNCORD

# Install dependencies
pip install -e ".[core,ml,rag,api,dev]"

# Set up environment
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# Run demo (generates IS reports for 3 synthetic patients)
python scripts/demo.py

# Run full training pipeline on synthetic data
python scripts/run_pipeline.py --synthetic

# Start API server
uvicorn api.main:app --reload
# Open http://localhost:8000/static/index.html
```

---

## Training on Real Data

When Cell Ranger outputs and clinical metadata are available, one command trains everything:

```bash
# Install bioinformatics dependencies
pip install scanpy scirpy "harmonypy<0.1" scrublet

# Run the full pipeline
python scripts/run_pipeline.py \
  --data-dir /path/to/cellranger/outputs \
  --clinical /path/to/clinical.csv \
  --vdj-dir /path/to/vdj/outputs \
  --epochs 50
```

This automatically runs: **Ingestion** (Cell Ranger H5 + V(D)J + clinical metadata) -> **QC** (cell/sample filtering, doublet detection) -> **Integration** (normalize, HVG, Harmony batch correction, UMAP, Leiden) -> **Annotation** (cell types + 9 CD8 subsets) -> **TCR** (clonotype calling, expansion) -> **Train App 2** (expansion detector) -> **Train App 1** (rejection classifier)

**Required data:**

| Data | Format | Description |
|------|--------|-------------|
| Gene expression | `filtered_feature_bc_matrix.h5` per sample | Cell Ranger GEX output |
| TCR sequences | `filtered_contig_annotations.csv` per sample | Cell Ranger V(D)J output |
| Clinical metadata | CSV | One row per sample with: sample_id, patient_id, banff_class, rejection_type, is_regimen, creatinine, egfr, etc. |

**Minimum data for each app:**

| App | Minimum | Ideal | Notes |
|-----|---------|-------|-------|
| App 4 (RAG) | 0 biopsies | N/A | Works now with literature only |
| App 2 (Clonotype) | 5-10 samples | 50+ | Operates at clonotype level, many per biopsy |
| App 1 (Classifier) | 13 biopsies (POC) | 100-200+ | Needs rejection + no-rejection samples |
| App 5 (Longitudinal) | 4 patients with serial biopsies | 30-50 patients | Needs 3+ timepoints per patient |
| App 3 (Urine) | 1 paired sample (POC) | 100+ paired | Needs urine + biopsy within 72hrs |

All results log to timestamped directories in `models/evaluation/` with configs, per-epoch metrics, predictions, and calibration data. Previous runs are never overwritten.

---

## Repository Structure

```
CONNCORD/
├── pipeline/                        # Data processing pipeline
│   ├── ingestion/                   # Cell Ranger -> AnnData
│   ├── qc/                          # Cell/sample QC + doublet detection
│   ├── integration/                 # Multi-sample Harmony integration
│   ├── annotation/                  # Cell type + CD8 subset annotation
│   └── tcr_assembly/                # V(D)J clonotype calling
│
├── apps/
│   ├── app1_classifier/             # Multi-scale rejection classifier
│   │   ├── cell_level_model.py      # Cell encoder + attention MIL aggregation
│   │   ├── pathway_model.py         # 10 pathway gene set scores
│   │   ├── tcr_features.py          # TCR/Pinecone alloreactivity features
│   │   ├── fusion.py                # Fusion + multi-task heads + Tversky loss
│   │   ├── data_prep.py             # AnnData -> tensor conversion
│   │   └── schemas.py               # RejectionPrediction
│   │
│   ├── app2_clonotype/              # Clonotype expansion detector
│   │   ├── features.py              # Frequency, CDR3 sequence, expression features
│   │   ├── detector.py              # IsolationForest + RF + Autoencoder ensemble
│   │   ├── alloreactivity.py        # Alloreactivity prediction (Jurkat 76 MLR)
│   │   ├── enrichment.py            # Pinecone-enriched detection + auto-upsert
│   │   └── schemas.py               # ClonotypePrediction
│   │
│   ├── app3_urine/                  # Urine-based rejection monitor (planned)
│   ├── app4_rag/                    # RAG IS Advisor (operational)
│   │   ├── extract_signature.py     # CD8EXP gene panel extraction
│   │   ├── build_corpus.py          # Literature corpus construction
│   │   ├── index_corpus.py          # FAISS/TF-IDF indexing
│   │   ├── rag_engine.py            # Retrieval + Claude API + report gen
│   │   └── schemas.py               # ISReport, DrugAssessment, RiskFlag, LiteratureChunk
│   └── app5_longitudinal/           # Longitudinal clone tracker (planned)
│
├── models/
│   ├── training/                    # Training infrastructure
│   │   ├── metrics.py               # AUROC, sensitivity@spec, calibration, PPV
│   │   ├── logger.py                # Timestamped run logging
│   │   ├── trainer_app1.py          # App 1 train loop + early stopping
│   │   └── trainer_app2.py          # App 2 train loop + evaluation
│   ├── weights/                     # Saved checkpoints
│   ├── configs/                     # Hyperparameter configs
│   └── evaluation/                  # Metrics per training run
│
├── tcr_db/                          # TCR Similarity Database (Pinecone)
│   ├── embedder.py                  # CDR3 -> ESM-2 vector embedding
│   ├── indexer.py                   # Pinecone upsert with metadata
│   ├── query.py                     # ANN search + alloreactivity estimation
│   └── schemas.py                   # TCR record schema
│
├── api/
│   ├── main.py                      # FastAPI entrypoint
│   ├── routers/
│   │   ├── rag.py                   # POST /v1/rag/report
│   │   ├── classifier.py            # POST /v1/classify/predict
│   │   ├── clonotype.py             # POST /v1/clonotype/detect
│   │   └── tcr_db.py                # POST /v1/tcr/upsert, GET /v1/tcr/query
│   └── schemas/                     # Request/response models
│
├── scripts/
│   ├── demo.py                      # RAG demo for 3 patients
│   └── run_pipeline.py              # End-to-end pipeline runner
│
├── data/drug_targets/               # Drug-gene mapping (5 IS drugs)
├── frontend/static/                 # Demo web UI
└── tests/                           # 55 tests (unit + integration)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/rag/report` | Generate IS recommendation report |
| POST | `/v1/rag/report/from-signature` | Report from pre-extracted signature |
| GET | `/v1/rag/drug-map` | Drug-gene target mappings |
| POST | `/v1/classify/predict` | Run rejection classifier on a sample |
| POST | `/v1/clonotype/detect` | Run clonotype expansion detector |
| GET | `/health` | Health check |

---

## Model Details

### App 4: RAG IS Advisor

Takes a patient's scRNA-Seq profile, extracts the CD8EXP gene signature across 8 pathway panels (mTOR, exhaustion, activation, FKBP/calcineurin, costimulation, CD40, TNF, purine synthesis), retrieves relevant literature, and generates a structured clinical report via Claude.

**Output:** Per-drug recommendations (continue/switch/add/reduce/avoid) for tacrolimus, belatacept, iscalimab, everolimus, and MMF with sensitivity/resistance markers, risk flags, and evidence citations.

### App 2: Clonotype Expansion Detector

Three-model ensemble for identifying clonally expanded T cell clonotypes:
- **Isolation Forest** — frequency-based anomaly detection
- **Random Forest** — supervised classification (class weight 1:20 for imbalance)
- **CDR3 Autoencoder** — reconstruction error on sequence + expression features

Includes alloreactivity predictor trained on 5 Jurkat 76 MLR-confirmed TCRs.

### App 1: Rejection Classifier

Multi-scale deep learning model combining three biological resolutions:
- **Scale 1 (Cell):** Gene expression encoder + attention-based MIL aggregation
- **Scale 2 (Pathway):** 14 gene set enrichment scores + cell composition
- **Scale 3 (TCR/Pinecone):** Alloreactivity estimates from TCR Similarity Database

Multi-task output: binary rejection, 7-way Banff class, 3-way treatment response, calibrated confidence. Uses Asymmetric Tversky Loss (alpha=0.7) to maximize sensitivity for missed rejections.

---

## Evaluation Metrics

| App | Primary Metric | Target (not yet measured) |
|-----|---------------|-----------------|
| App 1 | AUROC, sensitivity@95% specificity | Sensitivity >= 90% for any rejection |
| App 2 | Sensitivity, PPV at operating threshold | Maximize detection of expanded clones |
| App 4 | Retrieval Recall@K, expert rating | Clinically accurate recommendations |

All training runs log to `models/evaluation/<app>_<timestamp>/` with:
- `config.json` — hyperparameters
- `metrics.jsonl` — per-epoch train/val losses
- `eval_train.json`, `eval_val.json` — full metric suites
- `predictions_*.json` — per-sample predictions
- `checkpoints/` — best + final model weights

---

## Testing

```bash
pytest tests/ -v
# 55 tests passing (unit + integration)
```

Tests cover: schemas, signature extraction, corpus indexing, feature engineering, CDR3 autoencoder, ensemble detector, alloreactivity predictor, cell encoder, attention aggregation, Tversky loss, pathway scores, TCR features, fusion model, training loop, API endpoints.

---

## Data Compliance

- All development uses synthetic fixtures — no real patient data in repo
- `.gitignore` excludes: `data/raw/`, `data/processed/`, `data/clinical/`, `*.h5ad`, `*.fastq.gz`, `.env`
- HIPAA Safe Harbor de-identification required before any real data integration
- IRB/DUA required before data transfer from collaborating institutions
