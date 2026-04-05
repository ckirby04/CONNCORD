# CLAUDE.md — Transplant Immunology AI Platform
### Based on Woodle, Hildeman et al. (JCI 2023)

---

## PROJECT OVERVIEW

You are building a precision transplant immunology AI platform with five integrated applications, grounded in single-cell RNA sequencing (scRNA-Seq) and TCR-α/β sequencing data from kidney allograft biopsies. The scientific foundation is a landmark JCI 2023 paper showing that only ~20 expanded CD8+ T cell clonotypes (CD8EXP) per biopsy drive rejection, that the immunosuppression regimen shapes the rejection phenotype at a molecular level, that alloreactive clones persist after treatment, and that urine reflects allograft immune activity.

The platform has five applications that form three layers:
- **Layer 1 (Detection):** App 1 (rejection classifier) + App 2 (clonotype detector)
- **Layer 2 (Monitoring):** App 3 (urine-based surveillance) + App 5 (longitudinal tracking)
- **Layer 3 (Decision Support):** App 4 (RAG immunosuppression advisor)

The overall clinical workflow: patient provides urine → platform processes scRNA-Seq/scTCR-Seq → detects expanded alloreactive clones → compares to prior samples → generates IS adjustment report → transplant nephrologist receives structured report before next appointment. No biopsy required for routine surveillance.

**Start with App 4 (RAG system) — it can be built now with existing data. All other apps require data scaling.**

---

## REPOSITORY STRUCTURE

```
transplant-ai/
├── CLAUDE.md                        # This file
├── README.md
├── pyproject.toml
├── .env.example
│
├── data/
│   ├── raw/                         # FASTQ files, Cell Ranger outputs — never committed to git
│   ├── processed/                   # H5AD/RDS objects, normalized matrices
│   ├── clinical/                    # De-identified CSVs (one row/patient, one row/biopsy)
│   ├── tcr/                         # filtered_contig_annotations.csv, clonotypes.csv
│   ├── literature/                  # PubMed corpus (~482 papers) for RAG
│   └── drug_targets/                # Drug-gene mapping tables
│
├── pipeline/
│   ├── ingestion/                   # Raw data → processed objects
│   ├── qc/                          # Cell-level and sample-level QC
│   ├── integration/                 # Multi-sample integration (Harmony/scVI)
│   ├── annotation/                  # Cell type and subset annotation
│   └── tcr_assembly/                # V(D)J assembly, clonotype calling
│
├── apps/
│   ├── app1_classifier/             # Rejection classifier
│   ├── app2_clonotype/              # Clonotype expansion detector
│   ├── app3_urine/                  # Urine-based rejection monitor
│   ├── app4_rag/                    # IS intelligence RAG system ← BUILD FIRST
│   └── app5_longitudinal/           # Longitudinal clone tracker
│
├── models/
│   ├── weights/                     # Saved model checkpoints
│   ├── configs/                     # Hyperparameter configs per model
│   └── evaluation/                  # Metrics, confusion matrices, calibration plots
│
├── api/
│   ├── main.py                      # FastAPI entrypoint
│   ├── routers/                     # One router per app
│   └── schemas/                     # Pydantic request/response models
│
├── frontend/
│   └── static/                      # Static HTML for institutional pitches
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/                    # Small synthetic data for CI
```

---

## PHASE 0 — DATA PIPELINE & INFRASTRUCTURE

**Build this before any application. All apps depend on it.**

### 0A. Environment Setup

```bash
# Python 3.11+, CUDA 12.x
pip install scanpy anndata scvi-tools scirpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers sentence-transformers faiss-gpu
pip install fastapi uvicorn pydantic
pip install pandas numpy scipy scikit-learn
pip install pytest pytest-cov
```

Create `.env`:
```
ANTHROPIC_API_KEY=your_key_here
DATA_ROOT=/path/to/data
MODEL_WEIGHTS=/path/to/models/weights
RAG_INDEX_PATH=/path/to/data/literature/faiss_index
```

### 0B. Data Ingestion Pipeline

Build `pipeline/ingestion/ingest.py`:

- Accept Cell Ranger output directories (filtered_feature_bc_matrix/ in HDF5 or MEX format)
- Load into AnnData objects using `scanpy.read_10x_h5()` or `scanpy.read_10x_mtx()`
- Attach clinical metadata from CSV (join on sample ID)
- Attach TCR data from `filtered_contig_annotations.csv` using scirpy (`ir.io.read_10x_vdj()`)
- Output: per-sample H5AD files with `.obs` fields populated from clinical metadata

Required `.obs` columns per cell:
```
sample_id, patient_id, biopsy_date, post_transplant_day,
banff_class, is_rejection, rejection_type (ACR/ABMR/borderline/none),
banff_t, banff_i, banff_v, banff_g, banff_ptc, c4d,
is_regimen (tacrolimus/belatacept/iscalimab),
tacrolimus_trough, creatinine, egfr, alc,
biopsy_type (protocol/for_cause), sample_source (biopsy/urine)
```

### 0C. Quality Control

Build `pipeline/qc/qc_filters.py`:

- Per-cell filters: min 200 genes, max 6000 genes, <20% mitochondrial reads
- Per-sample filters: min 200 cells recovered, >60% mapping rate
- Doublet detection: run Scrublet on each sample independently
- Output: filtered AnnData with `adata.obs['qc_pass']` boolean and per-metric columns
- Generate QC summary HTML report per sample (use Cell Ranger summary metrics)

### 0D. Integration & Annotation

Build `pipeline/integration/integrate.py`:

- Concatenate all passing samples into a single AnnData
- Normalize: `sc.pp.normalize_total()` → `sc.pp.log1p()`
- HVG selection: top 3000 highly variable genes
- Batch correction: run Harmony (`harmonypy`) on `sample_id`
- Dimensionality reduction: PCA → UMAP
- Clustering: Leiden at resolution 0.5 (produces ~16 clusters matching JCI paper Figure 1)
- Output: integrated H5AD with UMAP embeddings and cluster labels

Build `pipeline/annotation/annotate.py`:

- Map cluster IDs to cell type labels using canonical marker genes:
  - CD8+ T cells: CD8A, CD8B
  - CD4+ T cells: CD4, FOXP3 (Tregs)
  - NK cells: GNLY, NKG7
  - B cells: CD19, MS4A1
  - Monocytes/macrophages: CD14, LYZ
  - Dendritic cells: CLEC9A, CLEC4C
- CD8+ T cell subset annotation (9 clusters from JCI Figure 3):
  - CD8ACTIV: PRF1, GZMB, IFNG, HLA-DRA (high)
  - CD8EXP: clonally expanded (from TCR data), high GZMB
  - CD8EXH: TOX, PDCD1, HAVCR2, LAG3, TIGIT (high)
  - CD8RM: resident memory markers (ITGAE, CXCR6)
  - CD8NAIVE: CCR7, SELL, LEF1
  - CD8CM: central memory
  - CD8PROLIF: MKI67, TOP2A
  - CD8IEL: intraepithelial lymphocyte markers
  - CD8REG: regulatory features
- Store annotations in `adata.obs['cell_type']` and `adata.obs['cd8_subset']`

### 0E. TCR Assembly & Clonotype Calling

Build `pipeline/tcr_assembly/clonotype_calling.py` using scirpy:

```python
import scirpy as ir

# Load V(D)J data
ir.io.read_10x_vdj(vdj_dir, filtered=True)

# Define clonotypes by CDR3 amino acid sequence (both α and β chains)
ir.tl.define_clonotypes(adata, receptor_arms="all", dual_ir="primary_only")

# Clonotype expansion
ir.tl.clonal_expansion(adata)
# Marks clonotypes with >2 cells as 'expanded'

# Cross-sample clonotype overlap
ir.tl.clonotype_network(adata, sequence="aa", metric="identity")
```

Required output columns in `adata.obs`:
```
clone_id, clone_id_size, is_expanded (bool, >2 cells),
TRA_cdr3, TRB_cdr3, TRA_v_gene, TRA_j_gene, TRB_v_gene, TRB_d_gene, TRB_j_gene,
dual_TRA (bool)
```

Build cross-sample overlap tables: for each patient with multiple biopsies, compute the Jaccard overlap of clonotypes between all pairs of time points. Store as `data/tcr/overlap_matrices/{patient_id}.csv`.

---

## PHASE 1 — APPLICATION 4: RAG IMMUNOSUPPRESSION ADVISOR

**Build this first. It is an engineering problem, not a data problem — the existing JCI dataset is sufficient.**

### Architecture

```
Patient scRNA-Seq profile
        ↓
CD8EXP gene signature extraction
        ↓
Query vector (embedding)
        ↓
FAISS retrieval → top-k literature chunks
        ↓
Claude API (claude-sonnet-4-20250514) with retrieved context
        ↓
Structured clinical report
```

### 1A. Literature Corpus Construction

Build `apps/app4_rag/build_corpus.py`:

**Sources to index:**
- All ~50 references cited in the JCI 2023 paper
- Broader transplant immunology literature on IS mechanisms
- PubMed search strategy: `("kidney transplant" OR "renal allograft") AND ("rejection" OR "immunosuppression") AND ("single-cell" OR "T cell" OR "TCR")`
- Target: ~482 papers (abstracts + full text where available)

**Chunking strategy:**
- Chunk size: 512 tokens, overlap 64 tokens
- Preserve section boundaries (Methods, Results, Discussion separate)
- Tag each chunk with: `paper_id, title, year, journal, section, topic_tags`

**Topic tags to assign:**
```
drug_mechanism, tacrolimus, belatacept, iscalimab, everolimus, sirolimus, MMF,
mTOR_pathway, FKBP1A, calcineurin, CD80_CD86, CD40_CD40L, IMPDH2,
rejection_ACR, rejection_ABMR, rejection_borderline,
CD8_exhaustion, clonal_expansion, resident_memory,
biomarker, clinical_outcome, treatment_response
```

**Drug-target mapping** (build `data/drug_targets/drug_gene_map.json`):
```json
{
  "tacrolimus": {
    "primary_targets": ["FKBP1A", "PPP3CA", "PPP3CB"],
    "pathway": "calcineurin/NFAT",
    "resistance_markers": ["FKBP1A_low", "calcineurin_bypass"],
    "sensitivity_markers": ["FKBP1A_high"]
  },
  "belatacept": {
    "primary_targets": ["CD80", "CD86"],
    "pathway": "CD28_costimulation",
    "resistance_markers": ["RPTOR_high", "RICTOR_high", "TSC1_low", "TSC2_low"],
    "sensitivity_markers": ["CD28_high", "mTOR_low"]
  },
  "iscalimab": {
    "primary_targets": ["CD40"],
    "pathway": "CD40_CD40L",
    "resistance_markers": ["FKBP1A_high"],
    "sensitivity_markers": ["CD40_high", "CD40L_high"]
  },
  "everolimus": {
    "primary_targets": ["MTOR", "RPTOR", "RICTOR"],
    "pathway": "mTOR",
    "resistance_markers": [],
    "sensitivity_markers": ["RPTOR_high", "RICTOR_high", "TSC1_low"]
  },
  "MMF": {
    "primary_targets": ["IMPDH1", "IMPDH2"],
    "pathway": "purine_synthesis",
    "resistance_markers": ["IMPDH2_low"],
    "sensitivity_markers": ["IMPDH2_high"]
  }
}
```

### 1B. Embedding & Indexing

Build `apps/app4_rag/index_corpus.py`:

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Use BiomedBERT or PubMedBERT for domain-specific embeddings
model = SentenceTransformer("pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb")

# Encode all chunks
embeddings = model.encode(chunks, batch_size=64, show_progress_bar=True)

# Build FAISS index (use IVFFlat for >10k chunks, Flat for smaller corpus)
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity on normalized vectors
faiss.normalize_L2(embeddings)
index.add(embeddings)

faiss.write_index(index, RAG_INDEX_PATH)
```

### 1C. Gene Signature Extraction

Build `apps/app4_rag/extract_signature.py`:

Given a patient's AnnData object, extract CD8EXP gene signature:

```python
def extract_cd8exp_signature(adata, patient_id):
    # Filter to CD8EXP cells for this patient
    cd8exp = adata[(adata.obs['patient_id'] == patient_id) & 
                   (adata.obs['cd8_subset'] == 'CD8EXP')]
    
    # Mean expression across CD8EXP cells
    mean_expr = cd8exp.X.mean(axis=0)
    
    # Key gene panels to extract
    gene_panels = {
        'mtor_pathway': ['MTOR', 'RPTOR', 'RICTOR', 'TSC1', 'TSC2', 'EIF4EBP1', 'RPS6KB1'],
        'exhaustion': ['TOX', 'PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'CTLA4'],
        'activation': ['PRF1', 'GZMB', 'GZMK', 'IFNG', 'TNF', 'HLA-DRA'],
        'fkbp_calcineurin': ['FKBP1A', 'PPP3CA', 'NFATC1', 'NFATC2'],
        'costimulation': ['CD28', 'CD80', 'CD86', 'ICOS'],
        'cd40_pathway': ['CD40', 'CD40LG', 'TRAF2', 'TRAF6'],
        'tnf_family': ['TNFSF10', 'TNFSF4', 'TNFSF14', 'TNFRSF9'],
        'purine_synthesis': ['IMPDH1', 'IMPDH2', 'GMPS']
    }
    
    signature = {}
    for panel_name, genes in gene_panels.items():
        available_genes = [g for g in genes if g in adata.var_names]
        gene_idx = [adata.var_names.get_loc(g) for g in available_genes]
        signature[panel_name] = {
            gene: float(mean_expr[0, idx]) 
            for gene, idx in zip(available_genes, gene_idx)
        }
    
    # Current IS regimen
    signature['is_regimen'] = adata.obs[adata.obs['patient_id'] == patient_id]['is_regimen'].iloc[0]
    signature['patient_id'] = patient_id
    
    return signature
```

### 1D. RAG Query & Report Generation

Build `apps/app4_rag/rag_engine.py`:

```python
import anthropic
import faiss
import json
from sentence_transformers import SentenceTransformer

client = anthropic.Anthropic()

SYSTEM_PROMPT = """You are a precision transplant immunology clinical decision support system. 
You generate evidence-based immunosuppression adjustment recommendations grounded in published literature.

Your reports must:
1. Identify which drug targets are expressed by the patient's CD8EXP clones
2. Flag resistance or sensitivity markers for each IS drug
3. Recommend specific IS adjustments with cited supporting evidence
4. Flag any gene expression patterns associated with treatment-refractory rejection
5. Compare the patient's molecular profile to published cohorts where relevant

Format all output as structured JSON matching the ReportSchema.
Cite specific papers by title and year. Never make recommendations without grounding in retrieved evidence.
Always acknowledge uncertainty when evidence is limited."""

def query_rag(signature: dict, top_k: int = 8) -> dict:
    # Build query from signature
    query_text = build_query_text(signature)
    
    # Embed query
    embedder = SentenceTransformer("pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb")
    query_vec = embedder.encode([query_text])
    faiss.normalize_L2(query_vec)
    
    # Retrieve top-k chunks
    index = faiss.read_index(RAG_INDEX_PATH)
    distances, indices = index.search(query_vec, top_k)
    retrieved_chunks = [corpus[i] for i in indices[0]]
    
    # Build context string
    context = "\n\n---\n\n".join([
        f"[{chunk['title']} ({chunk['year']})]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])
    
    # Call Claude API
    user_message = f"""
Patient Molecular Profile:
{json.dumps(signature, indent=2)}

Drug-Target Mapping Reference:
{json.dumps(drug_gene_map, indent=2)}

Retrieved Literature:
{context}

Generate a structured immunosuppression recommendation report for this patient.
"""
    
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}]
    )
    
    return parse_report(response.content[0].text)
```

**Report schema** (`apps/app4_rag/schemas.py`):

```python
from pydantic import BaseModel
from typing import List, Optional

class DrugAssessment(BaseModel):
    drug: str
    current_regimen: bool
    sensitivity_markers_present: List[str]
    resistance_markers_present: List[str]
    recommendation: str  # "continue" | "switch_to" | "add" | "reduce" | "avoid"
    evidence_citations: List[str]
    confidence: str  # "high" | "moderate" | "low"

class RiskFlag(BaseModel):
    flag: str
    supporting_genes: List[str]
    clinical_implication: str

class ISReport(BaseModel):
    patient_id: str
    generated_at: str
    is_regimen_current: str
    cd8exp_dominant_phenotype: str  # "activated" | "exhausted" | "resident_memory" | "mixed"
    drug_assessments: List[DrugAssessment]
    primary_recommendation: str
    risk_flags: List[RiskFlag]
    comparator_cohorts: List[str]
    confidence_overall: str
    limitations: str
```

---

## PHASE 2 — APPLICATION 2: CLONOTYPE EXPANSION DETECTOR

**Build second — existing TCR data has ground truth labels.**

### Architecture

Anomaly detection ensemble with three complementary feature representations, analogous to multi-scale lesion detection in medical imaging.

### 2A. Feature Engineering

Build `apps/app2_clonotype/features.py`:

**Feature set 1 — Frequency features:**
```python
def frequency_features(clone_df):
    return {
        'clone_size': clone_df['clone_id_size'],
        'clone_frequency': clone_df['clone_id_size'] / clone_df['total_cells_in_sample'],
        'log_clone_size': np.log1p(clone_df['clone_id_size']),
        'rank_in_sample': clone_df['clone_id_size'].rank(ascending=False)
    }
```

**Feature set 2 — CDR3 sequence features:**
```python
def sequence_features(clone_df):
    # CDR3 length
    tra_len = clone_df['TRA_cdr3'].str.len()
    trb_len = clone_df['TRB_cdr3'].str.len()
    
    # V/J gene usage (one-hot or embedding)
    v_gene_embedding = encode_vj_genes(clone_df['TRB_v_gene'])
    
    # CDR3 physicochemical properties (charge, hydrophobicity)
    trb_charge = clone_df['TRB_cdr3'].apply(compute_charge)
    trb_hydrophobicity = clone_df['TRB_cdr3'].apply(compute_hydrophobicity)
    
    return pd.DataFrame({
        'TRA_cdr3_len': tra_len, 'TRB_cdr3_len': trb_len,
        'TRB_charge': trb_charge, 'TRB_hydrophobicity': trb_hydrophobicity,
        **v_gene_embedding
    })
```

**Feature set 3 — Gene expression context:**
```python
def expression_context_features(adata, clone_ids):
    # For each clonotype, mean expression of key marker genes
    marker_genes = ['GZMB', 'PRF1', 'TOX', 'PDCD1', 'HAVCR2', 
                    'LAG3', 'TIGIT', 'MKI67', 'IFNG', 'TNF',
                    'ITGAE', 'CXCR6', 'FKBP1A', 'MTOR']
    
    features = {}
    for clone_id in clone_ids:
        clone_cells = adata[adata.obs['clone_id'] == clone_id]
        features[clone_id] = {
            gene: float(clone_cells[:, gene].X.mean()) 
            for gene in marker_genes if gene in adata.var_names
        }
    return pd.DataFrame(features).T
```

### 2B. Model Ensemble

Build `apps/app2_clonotype/detector.py`:

```python
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

class ClonotypExpansionDetector:
    def __init__(self):
        # Model 1: Isolation Forest on frequency features
        self.iso_forest = IsolationForest(contamination=0.05, n_estimators=200)
        
        # Model 2: Random Forest classifier (if ground truth labels available)
        self.rf_classifier = RandomForestClassifier(
            n_estimators=500, 
            class_weight={0: 1, 1: 20},  # Weight for class imbalance
            max_features='sqrt'
        )
        
        # Model 3: Autoencoder on CDR3 + expression features
        self.autoencoder = CDR3Autoencoder(input_dim=256, latent_dim=32)
        
    def predict(self, freq_features, seq_features, expr_features):
        # Each model outputs an anomaly score [0, 1]
        score_1 = self.iso_forest_score(freq_features)
        score_2 = self.rf_score(seq_features)
        score_3 = self.autoencoder_reconstruction_error(expr_features)
        
        # Ensemble: weighted average (tune weights on held-out data)
        ensemble_score = 0.3 * score_1 + 0.4 * score_2 + 0.3 * score_3
        
        return {
            'expansion_score': ensemble_score,
            'is_expanded_predicted': ensemble_score > 0.5,
            'confidence': self.calibrate_confidence(ensemble_score),
            'component_scores': {
                'frequency_anomaly': score_1,
                'sequence_classifier': score_2,
                'expression_reconstruction': score_3
            }
        }

class CDR3Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z
```

### 2C. Alloreactivity Prediction

Build `apps/app2_clonotype/alloreactivity.py`:

Train on the 5 Jurkat 76 MLR-confirmed alloreactive TCR sequences from the JCI paper as positive examples. Use negative examples from unexpanded clonotypes. Features: TRB_v_gene, TRB_d_gene, TRB_j_gene, CDR3 length, CDR3 physicochemical properties. Output: alloreactivity probability [0, 1] per clonotype.

**Clinical output schema:**
```python
class ClonotypePrediction(BaseModel):
    clone_id: str
    TRA_cdr3: str
    TRB_cdr3: str
    clone_size: int
    expansion_score: float          # 0–1
    is_expanded_predicted: bool
    confidence: str                 # "high" | "moderate" | "low" | "borderline"
    alloreactivity_probability: float  # 0–1, requires MLR validation data
    phenotype_cluster: str          # CD8ACTIV, CD8EXH, CD8RM, etc.
    borderline_flag: bool           # True if borderline expansion warranting monitoring
```

---

## PHASE 3 — APPLICATION 1: REJECTION CLASSIFIER

**Requires 100–200+ biopsies. POC feasible on 13 JCI biopsies.**

### Architecture: Multi-Scale Deep Learning

The key insight: rejection signals exist simultaneously at the single-cell level (individual gene expression), the cell-population level (pathway activation signatures), the cell-interaction level (ligand-receptor networks), and the clonotype level (expansion patterns). Train separate models at each scale and combine through a learned fusion layer.

### 3A. Scale 1 — Cell-Level Model

Build `apps/app1_classifier/cell_level_model.py`:

```python
import torch
import torch.nn as nn

class CellLevelEncoder(nn.Module):
    """
    Input: normalized gene expression vector for a single cell (dim = n_HVGs ~ 3000)
    Output: cell embedding (dim = 256)
    """
    def __init__(self, n_genes=3000, embedding_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, embedding_dim)
        )
    
    def forward(self, x):
        return self.encoder(x)

class SampleLevelAggregator(nn.Module):
    """
    Aggregate variable-length set of cell embeddings into a single biopsy embedding.
    Uses attention-based aggregation (analogous to MIL in pathology).
    """
    def __init__(self, embedding_dim=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, 128), nn.Tanh(),
            nn.Linear(128, 1)
        )
    
    def forward(self, cell_embeddings):
        # cell_embeddings: (n_cells, embedding_dim)
        attn_weights = torch.softmax(self.attention(cell_embeddings), dim=0)
        biopsy_embedding = (attn_weights * cell_embeddings).sum(dim=0)
        return biopsy_embedding, attn_weights
```

### 3B. Scale 2 — Pathway-Level Model

Build `apps/app1_classifier/pathway_model.py`:

Use gene set scores as features (via `scanpy.tl.score_genes()`):

```python
PATHWAY_GENE_SETS = {
    'mtor_activation': ['MTOR', 'RPTOR', 'RICTOR', 'RPS6KB1', 'EIF4EBP1'],
    'calcineurin_nfat': ['PPP3CA', 'NFATC1', 'NFATC2', 'FKBP1A'],
    'cd28_costimulation': ['CD28', 'CD80', 'CD86', 'ICOS', 'ICOSLG'],
    'cd40_pathway': ['CD40', 'CD40LG', 'TRAF2', 'TRAF6'],
    'exhaustion': ['TOX', 'PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'CTLA4'],
    'cytotoxicity': ['PRF1', 'GZMB', 'GZMK', 'GNLY', 'FASLG'],
    'ifn_gamma': ['IFNG', 'STAT1', 'IRF1', 'CXCL9', 'CXCL10'],
    'tnf_signaling': ['TNF', 'TNFRSF9', 'TRAF1', 'BIRC3'],
    'resident_memory': ['ITGAE', 'CXCR6', 'HOBIT', 'BLIMP1'],
    'proliferation': ['MKI67', 'TOP2A', 'CDK1', 'PCNA']
}

# Per-sample pathway scores become tabular features for a gradient boosting model
# XGBoost or LightGBM on these ~30 pathway scores + clonotype expansion metrics
```

### 3C. Scale 3 — Cell-Cell Interaction Model

Build `apps/app1_classifier/interaction_model.py`:

```python
# Use CellChat or LIANA for ligand-receptor interaction inference
# Run per sample, output: interaction probability matrix (cell_type × cell_type × LR_pair)
# Flatten and use as features for rejection prediction

# Key interactions to track:
ALLOIMMUNE_INTERACTIONS = {
    'CD8_to_tubular': ['PRF1-TNFRSF10A', 'GZMB-CASP3', 'FASLG-FAS'],
    'CD4_to_CD8': ['IL2-IL2RA', 'IFNG-IFNGR1'],
    'macrophage_activation': ['TNF-TNFRSF1A', 'IL1B-IL1R1', 'CCL2-CCR2'],
    'B_cell_DSA': ['CD40-CD40LG', 'IGHG1-FCGR3A']
}
```

### 3D. Fusion Layer & Loss Function

Build `apps/app1_classifier/fusion.py`:

```python
class RejectionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell_encoder = CellLevelEncoder()
        self.aggregator = SampleLevelAggregator()
        
        # Fusion: concatenate embeddings from all scales
        self.fusion = nn.Sequential(
            nn.Linear(256 + 30 + 50, 256),  # cell + pathway + interaction dims
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        # Multi-task output heads
        self.rejection_head = nn.Linear(128, 1)          # binary: rejection vs. no rejection
        self.banff_head = nn.Linear(128, 7)              # Banff class (1A,1B,2A,2B,3,borderline,none)
        self.response_head = nn.Linear(128, 3)           # treatment response (responds/escalation/refractory)
        self.confidence_head = nn.Linear(128, 1)         # calibrated confidence

# Loss function: Asymmetric Tversky Loss for extreme class imbalance
# Heavily penalize false negatives (missed rejections)
class AsymmetricTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3):
        # alpha: weight for false negatives (set high to maximize sensitivity)
        # beta: weight for false positives
        super().__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, pred, target):
        TP = (pred * target).sum()
        FP = (pred * (1 - target)).sum()
        FN = ((1 - pred) * target).sum()
        tversky = TP / (TP + self.alpha * FN + self.beta * FP + 1e-8)
        return 1 - tversky
```

### 3E. Clinical Outputs

```python
class RejectionPrediction(BaseModel):
    sample_id: str
    rejection_probability: float          # 0–1
    rejection_predicted: bool
    banff_class_predicted: str            # "1A" | "1B" | "2A" | "2B" | "3" | "borderline" | "none"
    banff_class_probabilities: dict       # {class: probability}
    treatment_response_predicted: str    # "first_line" | "escalation_required" | "refractory"
    confidence_score: float              # 0–1; <0.7 → flag for expert review
    attention_weights: dict              # which cells drove the prediction
    key_features: List[str]              # top pathway/gene features
    recommended_action: str             # "routine_followup" | "repeat_in_2wk" | "for_cause_biopsy"
```

---

## PHASE 4 — APPLICATION 5: LONGITUDINAL CLONE TRACKER

**Requires serial biopsies. POC feasible on 4 JCI patients.**

### Architecture: Temporal Graph Neural Network

Model the patient's immune state as a graph evolving over time. Nodes = clonotypes. Edges = shared CDR3 sequences or shared V/J gene usage. Node features = gene expression profile at that time point. Track node persistence, appearance, and disappearance across time.

### 4A. Clonotype Matching Across Time Points

Build `apps/app5_longitudinal/clone_matcher.py`:

```python
def match_clonotypes_across_timepoints(patient_biopsies: List[AnnData]) -> pd.DataFrame:
    """
    Match clonotypes across serial biopsies for a single patient.
    Returns a tracking table: one row per (clone_id, timepoint) pair.
    """
    all_clones = {}
    
    for adata in patient_biopsies:
        timepoint = adata.obs['post_transplant_day'].iloc[0]
        for clone_id in adata.obs['clone_id'].unique():
            if clone_id == 'nan': continue
            clone_cells = adata[adata.obs['clone_id'] == clone_id]
            
            all_clones[(clone_id, timepoint)] = {
                'TRB_cdr3': clone_cells.obs['TRB_cdr3'].iloc[0],
                'TRA_cdr3': clone_cells.obs['TRA_cdr3'].iloc[0],
                'size': len(clone_cells),
                'phenotype': clone_cells.obs['cd8_subset'].mode()[0],
                'mean_GZMB': float(clone_cells[:, 'GZMB'].X.mean()) if 'GZMB' in adata.var_names else None,
                'mean_TOX': float(clone_cells[:, 'TOX'].X.mean()) if 'TOX' in adata.var_names else None,
                'mean_ITGAE': float(clone_cells[:, 'ITGAE'].X.mean()) if 'ITGAE' in adata.var_names else None,
            }
    
    tracking_df = pd.DataFrame(all_clones).T
    tracking_df.index.names = ['clone_id', 'post_transplant_day']
    return tracking_df
```

### 4B. Phenotype Transition Modeling

Build `apps/app5_longitudinal/phenotype_transitions.py`:

Track phenotype transitions for each persistent clonotype. Example transitions from JCI paper:
- CD8ACTIV → CD8EXH (treatment response, exhaustion)
- CD8EXH → CD8RM (persistent, adapted to immune pressure)
- CD8RM → CD8ACTIV (reactivation — danger signal)

```python
# Build transition matrix per patient
# Rows: phenotype at time T
# Columns: phenotype at time T+1
# Values: count of clonotypes making each transition

PHENOTYPE_TRANSITION_RISK = {
    ('CD8RM', 'CD8ACTIV'): 'HIGH',      # Reactivation of resident memory → escalate IS
    ('CD8EXH', 'CD8ACTIV'): 'HIGH',     # Re-emergence from exhaustion
    ('CD8ACTIV', 'CD8EXH'): 'LOW',      # Exhaustion = treatment working
    ('CD8ACTIV', 'CD8RM'): 'MODERATE',  # Persistent but adapting
    ('CD8EXP', 'CD8EXP'): 'HIGH',       # Persistent expansion
}
```

### 4C. Graft Health Score

Build `apps/app5_longitudinal/health_score.py`:

```python
def compute_graft_health_score(tracking_df, clinical_df, timepoint):
    """
    Composite score integrating clonotype dynamics + gene expression + clinical markers.
    Scale: 0 (active rejection) to 100 (stable graft)
    Analogous to RECIST response criteria in oncology.
    """
    components = {}
    
    # Component 1: Clonotype expansion trajectory (40% weight)
    current_expanded = tracking_df.xs(timepoint)['is_expanded'].sum()
    prior_expanded = tracking_df.xs(prior_timepoint)['is_expanded'].sum() if prior_timepoint else current_expanded
    expansion_delta = current_expanded - prior_expanded
    components['clonotype_score'] = 100 - min(100, current_expanded * 5 + expansion_delta * 10)
    
    # Component 2: Phenotype danger signals (30% weight)
    dangerous_transitions = count_dangerous_transitions(tracking_df, timepoint)
    components['phenotype_score'] = 100 - min(100, dangerous_transitions * 20)
    
    # Component 3: Clinical markers (30% weight)
    creatinine = clinical_df.loc[timepoint, 'creatinine']
    baseline_creatinine = clinical_df['creatinine'].iloc[0]
    cr_ratio = creatinine / baseline_creatinine
    components['clinical_score'] = 100 - min(100, (cr_ratio - 1) * 100)
    
    weights = {'clonotype_score': 0.4, 'phenotype_score': 0.3, 'clinical_score': 0.3}
    composite = sum(components[k] * weights[k] for k in components)
    
    return {'composite_score': composite, 'components': components}
```

### 4D. Clinical Outputs

```python
class LongitudinalReport(BaseModel):
    patient_id: str
    timepoint: int                          # Post-transplant day
    n_expanded_clones: int
    n_persistent_clones: int               # Present at this AND prior timepoint
    n_new_clones: int                      # First appearance at this timepoint
    n_disappeared_clones: int              # Present prior, absent now
    dominant_phenotype: str
    dangerous_transitions_detected: List[dict]
    graft_health_score: float              # 0–100
    trajectory: str                        # "improving" | "stable" | "worsening"
    early_warning: Optional[str]           # Populated if a concerning pattern detected
    recommended_action: str
```

---

## PHASE 5 — APPLICATION 3: URINE-BASED MONITOR

**Requires paired urine + biopsy data. POC on 1 JCI patient. Needs prospective collection.**

### Architecture

Same as App 1 (rejection classifier) but trained on urine-derived cells instead of biopsy cells. Key challenge: noise correction for urine-specific artifacts.

### 5A. Urine-Specific Preprocessing

Build `apps/app3_urine/urine_preprocess.py`:

Urine noise sources and corrections:
- **Variable cellularity:** normalize by total T cells recovered, not total cells
- **Bladder epithelium contamination:** filter out UROTHELIUM+ cells (KRT7, KRT20, UPK1A, UPK2)
- **Dilution effects:** use cell fractions rather than absolute counts
- **Cell viability:** filter cells with >30% mitochondrial reads (higher threshold than biopsy)

```python
BLADDER_EPITHELIUM_MARKERS = ['KRT7', 'KRT20', 'UPK1A', 'UPK2', 'UPK3A', 'EPCAM']
TUBULAR_EPITHELIUM_MARKERS = ['LCN2', 'HAVCR1', 'SLC34A1', 'CUBN']  # Kidney origin — keep these

def filter_urine_artifacts(adata):
    # Remove bladder-origin cells
    bladder_score = score_gene_set(adata, BLADDER_EPITHELIUM_MARKERS)
    adata = adata[bladder_score < 0.3]
    
    # Higher MT threshold for urine
    adata = adata[adata.obs['pct_counts_mt'] < 30]
    
    return adata
```

### 5B. Urine-Biopsy Mapping Model

```python
class UrineBiopsyMapper(nn.Module):
    """
    Learns the mapping: urine cell composition → biopsy rejection probability
    Trained on paired urine-biopsy samples (≤72 hours apart)
    """
    def __init__(self):
        super().__init__()
        # Input: urine-derived features (clonotype expansion, T cell fraction, phenotype distribution)
        # Target: biopsy-confirmed rejection status
        
        self.feature_encoder = nn.Sequential(
            nn.Linear(50, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU()
        )
        self.rejection_head = nn.Linear(64, 1)     # sigmoid → rejection probability
        self.confidence_head = nn.Linear(64, 1)    # confidence calibration
```

---

## API LAYER

Build `api/main.py` using FastAPI:

```python
from fastapi import FastAPI, UploadFile, BackgroundTasks
from api.routers import classifier, clonotype, urine, rag, longitudinal

app = FastAPI(title="Transplant AI Platform", version="0.1.0")

app.include_router(classifier.router, prefix="/v1/classify")
app.include_router(clonotype.router, prefix="/v1/clonotype")
app.include_router(urine.router, prefix="/v1/urine")
app.include_router(rag.router, prefix="/v1/rag")
app.include_router(longitudinal.router, prefix="/v1/longitudinal")
```

**Core endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/classify/predict` | Run rejection classifier on H5AD file |
| POST | `/v1/clonotype/detect` | Run clonotype expansion detector |
| POST | `/v1/urine/predict` | Run urine rejection monitor |
| POST | `/v1/rag/report` | Generate IS recommendation report |
| POST | `/v1/longitudinal/track` | Run longitudinal clone tracker |
| GET | `/v1/patient/{patient_id}/timeline` | Full patient timeline across all apps |
| GET | `/health` | Health check |

---

## DATA COMPLIANCE & SECURITY

**Never commit to git:**
- Any files in `data/raw/`, `data/processed/`, `data/clinical/`
- Any `.h5ad`, `.rds`, `.fastq`, `.bam` files
- Any file containing patient IDs or clinical data

**Add to `.gitignore`:**
```
data/raw/
data/processed/
data/clinical/
data/tcr/
*.h5ad
*.rds
*.fastq.gz
*.bam
*.h5
.env
models/weights/
```

**De-identification requirements (HIPAA Safe Harbor):**
- Patient IDs → study codes (e.g., `TXP-001`)
- Dates → shifted by random offset per patient (preserve intervals)
- No MRN, SSN, name, address, or any of the 18 HIPAA identifiers
- Validate de-identification before any data transfer: `pipeline/deidentification/validate_deident.py`

**IRB checklist before starting:**
- Verify existing IRB protocol permits external collaborators
- Verify protocol permits AI/ML model development
- Execute Data Use Agreement (DUA) before any data transfer
- If company entity formed: DUA between entity and UC Cincinnati / Stanford / UCSF

---

## EVALUATION METRICS

### App 1 (Rejection Classifier)
- Primary: AUROC, sensitivity at 95% specificity
- Secondary: macro-averaged F1 across Banff classes
- Clinical target: sensitivity ≥ 90% for any rejection vs. sensitivity ≥ 85% for Banff class

### App 2 (Clonotype Detector)
- Primary: sensitivity and PPV at operating threshold
- Secondary: calibration curve (predicted vs. observed expansion probability)
- Alloreactivity prediction: compared against Jurkat 76 MLR ground truth

### App 3 (Urine Monitor)
- Primary: AUROC for rejection prediction from urine vs. paired biopsy ground truth
- Secondary: false negative rate (missed rejections are the critical failure mode)

### App 4 (RAG System)
- Retrieval: Recall@K (does the relevant paper appear in top-K retrieved chunks?)
- Generation: Clinical expert rating of recommendation quality (Likert 1–5)
- Factual accuracy: citation verification against source documents

### App 5 (Longitudinal Tracker)
- Clonotype matching accuracy: % of true persistent clones correctly identified
- Trajectory classification: accuracy of improving/stable/worsening vs. clinical ground truth
- Early warning lead time: how many days before clinical rejection does the system alert?

---

## BUILD ORDER & MILESTONES

| Phase | Application | Blocker | POC Target |
|-------|-------------|---------|------------|
| 0 | Data pipeline | Access to Cell Ranger outputs + clinical metadata | Week 2 |
| 1 | App 4 — RAG | None (engineering only) | **Week 3** |
| 2 | App 2 — Clonotype detector | TCR data with expansion labels | Week 5 |
| 3 | App 1 — Rejection classifier | 100+ biopsies (POC on 13) | Week 8 |
| 4 | App 5 — Longitudinal tracker | Serial biopsy data (POC on 4 patients) | Week 10 |
| 5 | App 3 — Urine monitor | Paired urine + biopsy data | Week 14 |
| 6 | API layer | All app modules complete | Week 12 |
| 7 | Frontend | API complete | Week 14 |

**Critical path: Phase 0 → Phase 1 → Phase 6 (API) → Phase 7 (Frontend)**

App 4 (RAG) can be demoed at the UAMS Symposium (April 21) with the existing JCI dataset and literature corpus. That is the immediate milestone.

---

## NOTES FOR CLAUDE CODE

- Always write tests alongside implementation. Fixture data in `tests/fixtures/` should be small synthetic AnnData objects (50 cells, 100 genes) that do not contain real patient data.
- When working with AnnData objects, never call `.X.toarray()` on the full matrix — always subset first. These matrices are large and sparse.
- All model training should log to `models/evaluation/` with timestamp-stamped directories. Never overwrite prior evaluation runs.
- The RAG system is the highest-priority deliverable. If in doubt about build order, do App 4 first.
- When the literature corpus is not yet available, mock the retrieval step with 5–10 hardcoded JCI paper excerpts so the generation pipeline can be developed and tested independently.
- Clinical output schemas are contracts. Once defined, do not change field names without updating all downstream consumers.
- Every prediction endpoint must return a `confidence_score`. Predictions with confidence < 0.7 must include a `flag_for_expert_review: true` field.
