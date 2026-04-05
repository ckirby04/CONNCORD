# CLAUDE.md — AlloScan: Precision Transplant Immunology AI Platform
### Based on Woodle, Hildeman et al. (JCI 2023) | v2

---

## PROJECT OVERVIEW

You are building AlloScan — a precision transplant immunology AI platform with five integrated applications plus a sixth foundational component (TCR similarity database), grounded in single-cell RNA sequencing (scRNA-Seq) and TCR-α/β sequencing data from kidney allograft biopsies and urine samples.

**The core clinical problem:** After a kidney transplant, the recipient's immune system may recognize the donor kidney as foreign ("allo" = from another individual) and mount an attack against it. This alloimmune response is driven by a surprisingly small number of clonally expanded, alloreactive CD8+ T cells — only ~20 unique expanded clonotypes (CD8EXP) per biopsy. AlloScan detects these clones, tracks them over time, and tells clinicians what to do about them — without requiring an invasive biopsy for routine surveillance.

**Two distinct sample sources:**
- **Biopsy:** Needle inserted directly into the transplanted kidney to extract tissue. Invasive, gold standard, highest signal quality. Used for Apps 1, 2, 5.
- **Urine:** The same alloreactive CD8+ T cell clones attacking the kidney are shed into urine. Non-invasive, collectable at every clinic visit. Used for App 3. The long-term vision is urine replacing the biopsy for routine surveillance.

All samples are collected **post-transplant**. The question being answered at every collection is: *right now, is the recipient's immune system actively attacking the donor kidney?*

**The commercial context:** The kit company processing these urine samples needs a black box that ingests the molecular output of their assay and outputs "rejection" or "no rejection" with confidence and severity. **The rejection classifier (App 1) is the core product** — it is what gets embedded into the kit workflow and what gets FDA cleared. The RAG system (App 4) is a high-value layer on top. Both matter; the classifier is the primary deliverable.

**The data moat:** Dr. Woodle's team at University of Cincinnati / Cincinnati Children's holds one of the largest proprietary datasets of paired scRNA-Seq + scTCR-Seq biopsies with longitudinal follow-up, Banff scores, and treatment outcomes. This dataset cannot be replicated without years of IRB approvals, patient recruitment, and clinical annotation. Every patient processed adds to a compounding advantage. The platform gets smarter the more it is used, and no competitor without equivalent patient volume can replicate it.

The platform has five applications forming three layers, plus a sixth foundational database component:
- **Layer 1 (Detection):** App 1 (rejection classifier) + App 2 (clonotype detector)
- **Layer 2 (Monitoring):** App 3 (urine-based surveillance) + App 5 (longitudinal tracking)
- **Layer 3 (Decision Support):** App 4 (RAG immunosuppression advisor)
- **Foundation:** TCR Similarity Database (Pinecone) — feeds all five apps and compounds in value over time

---

## UPDATED REPOSITORY STRUCTURE

```
alloscan/
├── CLAUDE.md                          # This file
├── README.md
├── pyproject.toml
├── .env.example
│
├── data/
│   ├── raw/                           # FASTQ files, Cell Ranger outputs — never committed to git
│   ├── processed/                     # H5AD/RDS objects, normalized matrices
│   ├── clinical/                      # De-identified CSVs (one row/patient, one row/biopsy)
│   ├── tcr/                           # filtered_contig_annotations.csv, clonotypes.csv
│   ├── literature/                    # PubMed corpus (~482 papers) for RAG
│   └── drug_targets/                  # Drug-gene mapping tables
│
├── pipeline/
│   ├── ingestion/                     # Raw data → processed objects
│   ├── qc/                            # Cell-level and sample-level QC
│   ├── integration/                   # Multi-sample integration (Harmony/scVI)
│   ├── annotation/                    # Cell type and subset annotation
│   └── tcr_assembly/                  # V(D)J assembly, clonotype calling
│
├── tcr_db/                            # ← NEW: TCR Similarity Database (Pinecone)
│   ├── embedder.py                    # CDR3 sequence → vector embedding
│   ├── indexer.py                     # Upsert vectors to Pinecone with metadata
│   ├── query.py                       # ANN search with metadata filtering
│   └── schemas.py                     # TCR record schema
│
├── apps/
│   ├── app1_classifier/               # Rejection classifier ← CORE COMMERCIAL PRODUCT
│   ├── app2_clonotype/                # Clonotype expansion detector
│   ├── app3_urine/                    # Urine-based rejection monitor
│   ├── app4_rag/                      # IS intelligence RAG system
│   └── app5_longitudinal/             # Longitudinal clone tracker
│
├── models/
│   ├── weights/                       # Saved model checkpoints
│   ├── configs/                       # Hyperparameter configs per model
│   └── evaluation/                    # Metrics, confusion matrices, calibration plots
│
├── api/
│   ├── main.py                        # FastAPI entrypoint
│   ├── routers/                       # One router per app + one for TCR DB
│   └── schemas/                       # Pydantic request/response models
│
├── frontend/
│   └── static/                        # Static HTML for institutional pitches
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/                      # Small synthetic data for CI
```

---

## PHASE 0 — DATA PIPELINE & INFRASTRUCTURE

**Build this before any application. All apps depend on it.**

### 0A. Environment Setup

```bash
# Python 3.11+, CUDA 12.x
pip install scanpy anndata scvi-tools scirpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers sentence-transformers
pip install pinecone                   # replaces faiss for TCR DB; keep faiss-gpu for literature RAG
pip install faiss-gpu
pip install fastapi uvicorn pydantic
pip install pandas numpy scipy scikit-learn
pip install pytest pytest-cov
```

Create `.env`:
```
ANTHROPIC_API_KEY=your_key_here
PINECONE_API_KEY=your_pinecone_key_here
PINECONE_INDEX_NAME=alloscan-tcr-db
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
- Generate QC summary HTML report per sample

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

## PHASE 0F — TCR SIMILARITY DATABASE (PINECONE)

**Build this as part of Phase 0. It is foundational infrastructure that feeds Apps 1, 2, and 5.**

### Why Pinecone, not FAISS

The literature RAG (App 4) uses FAISS because the corpus is static — papers don't change after indexing. The TCR database is fundamentally different: it grows continuously with every new patient processed. Pinecone supports real-time upserts, metadata filtering, and approximate nearest-neighbor search at scale without reindexing. FAISS requires rebuilding the index to add new vectors. For a database that will grow from hundreds to tens of thousands of TCR vectors as the platform scales, Pinecone is the correct choice.

### What this database does

Every confirmed alloreactive CDR3 sequence gets embedded as a vector and stored in Pinecone with rich metadata. When a new patient's expanded clonotype arrives, the system queries: "find me all previously observed TCRs that are structurally similar to this one, filtered by HLA type and IS regimen." Structural similarity in CDR3 sequence space often implies shared antigen specificity — so a new clone that closely matches a previously confirmed alloreactive clone inherits a high alloreactivity probability without requiring wet lab validation.

This is the compounding flywheel: every patient processed makes future predictions more accurate. At 500+ patients with longitudinal samples, the database contains tens of thousands of TCR vectors with rich metadata — and no competitor without equivalent patient volume can replicate it.

### 0F-1. CDR3 Embedding

Build `tcr_db/embedder.py`:

```python
from transformers import AutoTokenizer, AutoModel
import torch

# Use a protein/TCR-specific language model
# Options in preference order:
# 1. ESM-2 (Meta) — general protein LM, strong CDR3 representations
# 2. TCR-BERT — fine-tuned specifically on TCR sequences if available
# 3. Amino acid k-mer embeddings as fallback

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"  # Lightweight ESM-2 variant

class CDR3Embedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME)
        self.model.eval()
    
    def embed(self, cdr3_sequence: str) -> list[float]:
        """
        Embed a single CDR3 amino acid sequence into a fixed-size vector.
        Input: string like "CASSLAPGATNEKLFF"
        Output: list of floats (embedding dimension depends on model)
        """
        inputs = self.tokenizer(
            cdr3_sequence,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=50  # CDR3s are short, 50 is generous
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Mean pool over sequence positions for fixed-size representation
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze().tolist()
        return embedding
    
    def embed_batch(self, sequences: list[str], batch_size: int = 64) -> list[list[float]]:
        """Batch embed for efficiency during bulk ingestion."""
        embeddings = []
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i:i + batch_size]
            # ... batch inference
            embeddings.extend(batch_embeddings)
        return embeddings
```

### 0F-2. Pinecone Index Setup & Upsert

Build `tcr_db/indexer.py`:

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key=PINECONE_API_KEY)

# Create index once
pc.create_index(
    name=PINECONE_INDEX_NAME,
    dimension=320,              # ESM-2 8M embedding dimension — adjust to match model
    metric="cosine",            # Cosine similarity for sequence comparison
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)

index = pc.Index(PINECONE_INDEX_NAME)

def upsert_tcr(clone_record: dict):
    """
    Store a TCR sequence and its metadata in Pinecone.
    Called automatically after each new patient is processed.
    """
    embedding = embedder.embed(clone_record['TRB_cdr3'])  # Use TRB as primary
    
    vector = {
        "id": f"{clone_record['patient_id']}_{clone_record['clone_id']}",
        "values": embedding,
        "metadata": {
            # Identity
            "patient_id": clone_record['patient_id'],
            "clone_id": clone_record['clone_id'],
            "TRA_cdr3": clone_record['TRA_cdr3'],
            "TRB_cdr3": clone_record['TRB_cdr3'],
            "TRB_v_gene": clone_record['TRB_v_gene'],
            "TRB_j_gene": clone_record['TRB_j_gene'],
            
            # HLA context — critical for filtering (alloreactivity is HLA-restricted)
            "hla_a": clone_record['hla_a'],
            "hla_b": clone_record['hla_b'],
            "hla_dr": clone_record['hla_dr'],
            "n_hla_mismatches": clone_record['n_hla_mismatches'],
            
            # Clinical context
            "is_regimen": clone_record['is_regimen'],         # tacrolimus/belatacept/iscalimab
            "rejection_type": clone_record['rejection_type'], # ACR/ABMR/borderline/none
            "banff_class": clone_record['banff_class'],
            "treatment_response": clone_record['treatment_response'],  # resolved/escalation/refractory
            
            # Ground truth (if available)
            "alloreactivity_confirmed": clone_record.get('alloreactivity_confirmed', False),
            "alloreactivity_method": clone_record.get('alloreactivity_method', None),  # "MLR" | "predicted"
            "alloreactivity_probability": clone_record.get('alloreactivity_probability', None),
            
            # Phenotype at time of collection
            "cd8_subset": clone_record['cd8_subset'],         # CD8ACTIV/CD8EXH/CD8RM/etc.
            "clone_size": clone_record['clone_id_size'],
            "post_transplant_day": clone_record['post_transplant_day'],
        }
    }
    
    index.upsert(vectors=[vector])
```

### 0F-3. Similarity Query

Build `tcr_db/query.py`:

```python
def query_similar_tcrs(
    cdr3_sequence: str,
    top_k: int = 20,
    hla_filter: dict = None,
    is_regimen: str = None,
    confirmed_only: bool = False
) -> list[dict]:
    """
    Find the most similar previously observed TCRs to a new query sequence.
    
    This answers: "Have we seen a clone like this before, 
    and if so, was it alloreactive and how did treatment go?"
    
    Args:
        cdr3_sequence: CDR3 amino acid sequence of the query clone
        top_k: number of nearest neighbors to return
        hla_filter: dict of HLA alleles to filter by (alloreactivity is HLA-restricted)
        is_regimen: filter to specific IS drug if desired
        confirmed_only: if True, return only MLR-confirmed alloreactive clones
    
    Returns:
        List of matching TCR records with similarity scores and metadata
    """
    query_vector = embedder.embed(cdr3_sequence)
    
    # Build metadata filter
    filter_dict = {}
    if confirmed_only:
        filter_dict["alloreactivity_confirmed"] = {"$eq": True}
    if is_regimen:
        filter_dict["is_regimen"] = {"$eq": is_regimen}
    if hla_filter:
        # Filter by shared HLA alleles — alloreactivity is antigen-specific
        filter_dict["hla_dr"] = {"$eq": hla_filter.get("hla_dr")}
    
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        filter=filter_dict if filter_dict else None,
        include_metadata=True
    )
    
    return [
        {
            "clone_id": match.metadata["clone_id"],
            "TRB_cdr3": match.metadata["TRB_cdr3"],
            "similarity_score": match.score,           # cosine similarity [0, 1]
            "alloreactivity_confirmed": match.metadata["alloreactivity_confirmed"],
            "alloreactivity_probability": match.metadata.get("alloreactivity_probability"),
            "rejection_type": match.metadata["rejection_type"],
            "treatment_response": match.metadata["treatment_response"],
            "is_regimen": match.metadata["is_regimen"],
            "cd8_subset": match.metadata["cd8_subset"],
        }
        for match in results.matches
    ]

def estimate_alloreactivity(cdr3_sequence: str, hla_context: dict = None) -> dict:
    """
    Given a new CDR3 sequence, estimate alloreactivity probability
    from nearest neighbors in the database.
    
    This is the key function that replaces Jurkat 76 wet lab validation
    for new clones — using database evidence instead of bench experiments.
    """
    neighbors = query_similar_tcrs(cdr3_sequence, top_k=10, hla_filter=hla_context)
    
    if not neighbors:
        return {"alloreactivity_probability": None, "confidence": "insufficient_data"}
    
    # Weight alloreactivity probability by similarity score
    confirmed_neighbors = [n for n in neighbors if n["alloreactivity_confirmed"]]
    weighted_score = sum(
        n["similarity_score"] * (1.0 if n["alloreactivity_confirmed"] else 0.0)
        for n in neighbors
    ) / sum(n["similarity_score"] for n in neighbors)
    
    n_evidence = len(confirmed_neighbors)
    confidence = "high" if n_evidence >= 5 else "moderate" if n_evidence >= 2 else "low"
    
    return {
        "alloreactivity_probability": weighted_score,
        "confidence": confidence,
        "n_supporting_clones": n_evidence,
        "top_match_similarity": neighbors[0]["similarity_score"] if neighbors else None,
        "top_match_cdr3": neighbors[0]["TRB_cdr3"] if neighbors else None,
    }
```

---

## PHASE 1 — APPLICATION 1: REJECTION CLASSIFIER (CORE PRODUCT)

**This is the primary commercial deliverable.** The kit company's value proposition is: send us a urine sample, we tell you if the kidney is being rejected. The classifier is what makes that possible. It is what gets embedded in the kit workflow and what gets FDA cleared.

### Why the architecture is not a standard MLP

A standard MLP requires a fixed-size flat input vector. The scRNA-Seq matrix is **(n_cells × 3,000 genes)** where n_cells varies per sample (typically 3,000–15,000 cells depending on tissue quality). You cannot feed a variable-size matrix directly into a fixed-input MLP. The solution is a two-stage architecture:

**Stage 1 — Per-cell MLP (fixed input: 3,000 floats)**

Each cell's gene expression vector is fed independently through a shared MLP. The input layer is fixed at 3,000. The output is a 256-dimensional cell embedding. An 8,000-cell biopsy runs 8,000 forward passes through the same weights.

```
(n_cells, 3000)  →  [Shared Cell MLP]  →  (n_cells, 256)
```

**Stage 2 — Attention aggregation (resolves variable length)**

An attention mechanism learns a scalar importance weight for each cell — essentially "how much does this cell contribute to the rejection prediction?" The weighted sum collapses the variable-length set into a single fixed-size biopsy embedding regardless of cell count.

```
(n_cells, 256)  →  [Attention aggregation]  →  (256,)
```

From here, the fixed-size embedding feeds into standard MLP layers for classification. This pattern is called **Multiple Instance Learning (MIL)** and is identical to how computational pathology models classify tumor slides from variable numbers of image patches.

**The matrix is extremely sparse.** Only ~10–15% of entries are nonzero. Always store as sparse and never call `.X.toarray()` on the full matrix. Always subset first.

### Classifier Architecture

Build `apps/app1_classifier/`:

```python
import torch
import torch.nn as nn

class CellLevelEncoder(nn.Module):
    """
    Stage 1: Encode each cell's 3,000-gene expression vector independently.
    Input:  (n_cells, n_genes=3000)  — fixed input size per cell
    Output: (n_cells, 256)           — variable number of cell embeddings
    """
    def __init__(self, n_genes=3000, embedding_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(1024, 512),     nn.BatchNorm1d(512),  nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, embedding_dim)
        )
    
    def forward(self, x):
        return self.encoder(x)


class AttentionAggregator(nn.Module):
    """
    Stage 2: Collapse variable-length cell embeddings into one biopsy embedding.
    The attention weights tell you which cells drove the prediction — 
    these are surfaced in the clinical output for interpretability.
    Input:  (n_cells, 256)
    Output: (256,), attention_weights (n_cells, 1)
    """
    def __init__(self, embedding_dim=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, 128), nn.Tanh(),
            nn.Linear(128, 1)
        )
    
    def forward(self, cell_embeddings):
        attn_weights = torch.softmax(self.attention(cell_embeddings), dim=0)
        biopsy_embedding = (attn_weights * cell_embeddings).sum(dim=0)
        return biopsy_embedding, attn_weights


class RejectionClassifier(nn.Module):
    """
    Full multi-scale classifier. Three input streams:
    1. Cell-level: per-cell gene expression (via CellLevelEncoder + AttentionAggregator)
    2. Pathway-level: pre-computed gene set scores (30 pathways)
    3. TCR-level: clonotype expansion features from Pinecone similarity queries
    
    All three are concatenated and fed into a fusion MLP with multi-task output heads.
    """
    def __init__(self):
        super().__init__()
        self.cell_encoder = CellLevelEncoder()
        self.aggregator = AttentionAggregator()
        
        # Fusion: concatenate all three streams
        # 256 (cell) + 30 (pathway) + 50 (TCR/clonotype features from Pinecone)
        self.fusion = nn.Sequential(
            nn.Linear(336, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU()
        )
        
        # Multi-task output heads
        self.rejection_head  = nn.Linear(128, 1)   # Binary: rejection vs. no rejection
        self.banff_head      = nn.Linear(128, 7)   # Banff class (1A/1B/2A/2B/3/borderline/none)
        self.response_head   = nn.Linear(128, 3)   # Treatment response (resolves/escalation/refractory)
        self.confidence_head = nn.Linear(128, 1)   # Calibrated confidence score


# Loss function: Asymmetric Tversky Loss
# CD8EXP cells are <5% of all biopsy cells — extreme class imbalance.
# Standard cross-entropy misses them. This loss heavily penalizes false negatives
# (missed rejections) which are the catastrophic failure mode clinically.
class AsymmetricTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3):
        # alpha=0.7: high weight on false negatives (missed rejections)
        # beta=0.3: lower weight on false positives (over-calling rejection)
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

### Pathway-Level Features (Scale 2)

```python
# Pre-computed per-sample using scanpy.tl.score_genes()
# These become the 30-dimensional pathway feature vector fed into the fusion layer
PATHWAY_GENE_SETS = {
    'mtor_activation':    ['MTOR', 'RPTOR', 'RICTOR', 'RPS6KB1', 'EIF4EBP1'],
    'calcineurin_nfat':   ['PPP3CA', 'NFATC1', 'NFATC2', 'FKBP1A'],
    'cd28_costimulation': ['CD28', 'CD80', 'CD86', 'ICOS', 'ICOSLG'],
    'cd40_pathway':       ['CD40', 'CD40LG', 'TRAF2', 'TRAF6'],
    'exhaustion':         ['TOX', 'PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'CTLA4'],
    'cytotoxicity':       ['PRF1', 'GZMB', 'GZMK', 'GNLY', 'FASLG'],
    'ifn_gamma':          ['IFNG', 'STAT1', 'IRF1', 'CXCL9', 'CXCL10'],
    'tnf_signaling':      ['TNF', 'TNFRSF9', 'TRAF1', 'BIRC3'],
    'resident_memory':    ['ITGAE', 'CXCR6', 'HOBIT', 'BLIMP1'],
    'proliferation':      ['MKI67', 'TOP2A', 'CDK1', 'PCNA'],
    # ... additional pathways to reach 30 total
}
```

### TCR/Clonotype Features from Pinecone (Scale 3)

```python
def extract_tcr_features(expanded_clones: list[dict]) -> torch.Tensor:
    """
    For each expanded clonotype in the sample, query Pinecone to get
    alloreactivity estimates from database neighbors.
    Aggregate into a fixed 50-dimensional feature vector for the classifier.
    """
    features = {
        'n_expanded_clones': len(expanded_clones),
        'mean_alloreactivity_probability': 0.0,
        'max_alloreactivity_probability': 0.0,
        'n_high_confidence_alloreactive': 0,        # probability > 0.8
        'n_database_confirmed_matches': 0,           # exact match to confirmed clone
        'mean_top_match_similarity': 0.0,
        'dominant_phenotype_cd8activ': 0.0,          # fraction in each phenotype
        'dominant_phenotype_cd8exh': 0.0,
        'dominant_phenotype_cd8rm': 0.0,
        # ... additional features to reach 50 total
    }
    
    for clone in expanded_clones:
        result = estimate_alloreactivity(clone['TRB_cdr3'])
        if result['alloreactivity_probability']:
            features['mean_alloreactivity_probability'] += result['alloreactivity_probability']
            features['max_alloreactivity_probability'] = max(
                features['max_alloreactivity_probability'],
                result['alloreactivity_probability']
            )
    
    # Normalize
    if expanded_clones:
        features['mean_alloreactivity_probability'] /= len(expanded_clones)
    
    return torch.tensor(list(features.values()), dtype=torch.float32)
```

### Classifier Output Schema

```python
from pydantic import BaseModel
from typing import List, Optional

class RejectionPrediction(BaseModel):
    sample_id: str
    sample_source: str                        # "biopsy" | "urine"
    rejection_probability: float             # 0–1
    rejection_predicted: bool
    banff_class_predicted: str               # "1A"|"1B"|"2A"|"2B"|"3"|"borderline"|"none"
    banff_class_probabilities: dict          # {class: probability} for all 7 classes
    treatment_response_predicted: str        # "first_line"|"escalation_required"|"refractory"
    confidence_score: float                  # 0–1
    flag_for_expert_review: bool             # True if confidence < 0.7
    n_expanded_clones_detected: int
    top_alloreactive_clones: List[dict]      # Top clones by alloreactivity probability
    key_pathway_activations: List[str]       # Top activated pathways driving prediction
    attention_top_cells: List[str]           # Cell barcodes with highest attention weights
    recommended_action: str                  # "routine_followup"|"repeat_in_2wk"|"for_cause_biopsy"
```

---

## PHASE 2 — APPLICATION 4: RAG IMMUNOSUPPRESSION ADVISOR

**Build second — engineering problem, not a data problem. The existing JCI dataset is sufficient.**

Note: The RAG is a high-value layer on top of the classifier, not the primary product. It answers the downstream question: *given that we've detected rejection, which drug should we use?* It ingests the CD8EXP gene signature, retrieves relevant literature via FAISS, and generates a structured IS adjustment report via the Claude API.

### Architecture

```
Patient CD8EXP gene signature
        ↓
Gene expression profile extraction
        ↓
PubMedBERT query embedding
        ↓
FAISS retrieval → top-k literature chunks (~482 paper corpus)
        ↓
Drug-target mapping lookup
        ↓
Claude API (claude-sonnet-4-20250514) with retrieved context
        ↓
Structured ISReport (Pydantic)
```

The drug-target logic grounded in the JCI paper:
- **Belatacept-resistant rejection:** elevated RPTOR, RICTOR + low TSC1, TSC2 → switch to everolimus (mTOR inhibitor)
- **Iscalimab-resistant rejection:** elevated FKBP1A → switch to tacrolimus (FKBP1A binds tacrolimus)
- **Tacrolimus-resistant rejection:** low FKBP1A expression → consider CD28/CD40 pathway targeting

Build `apps/app4_rag/` per the original CLAUDE.md specifications. Use FAISS (not Pinecone) for the literature index — the corpus is static and FAISS is sufficient for a fixed ~482-paper dataset.

---

## PHASE 3 — APPLICATION 2: CLONOTYPE EXPANSION DETECTOR

**Three-model anomaly detection ensemble. Pinecone alloreactivity estimates feed directly into this.**

The expansion detector now has a fourth signal it didn't have before: database evidence. When App 2 identifies a candidate expanded clonotype, it queries Pinecone and surfaces: "this CDR3 sequence is 94% similar to a confirmed alloreactive clone seen in 12 prior patients." That context transforms a statistical detection into a biologically grounded one.

Build `apps/app2_clonotype/` per the original CLAUDE.md specifications, with the following addition:

```python
def detect_and_enrich(adata, patient_id: str) -> list[ClonotypePrediction]:
    """
    Detect expanded clonotypes AND enrich each with Pinecone similarity evidence.
    """
    # Step 1: Run anomaly ensemble (Isolation Forest + RF + Autoencoder)
    candidates = run_expansion_ensemble(adata)
    
    # Step 2: Enrich each candidate with database evidence
    for clone in candidates:
        db_result = estimate_alloreactivity(
            clone.TRB_cdr3,
            hla_context=get_patient_hla(patient_id)
        )
        clone.alloreactivity_probability = db_result['alloreactivity_probability']
        clone.alloreactivity_confidence = db_result['confidence']
        clone.n_database_supporting_clones = db_result['n_supporting_clones']
        clone.top_database_match_cdr3 = db_result['top_match_cdr3']
        clone.top_database_match_similarity = db_result['top_match_similarity']
    
    # Step 3: After processing, upsert new confirmed clones to Pinecone
    # (Only upsert if alloreactivity is confirmed or high-confidence predicted)
    for clone in candidates:
        if clone.alloreactivity_probability and clone.alloreactivity_probability > 0.8:
            upsert_tcr(build_tcr_record(clone, patient_id, adata))
    
    return candidates
```

---

## PHASE 4 — APPLICATION 5: LONGITUDINAL CLONE TRACKER

**Temporal graph neural network. Pinecone enables cross-patient clone identity matching.**

Beyond tracking the same clone within one patient over time, Pinecone enables a new capability: identifying when a clone in a new patient is structurally similar to a clone from a prior patient that had a known trajectory. This is analogous to a radiologist saying "this lesion looks like the ones we saw in patients who later progressed" — now you have database evidence for that intuition.

Build `apps/app5_longitudinal/` per the original CLAUDE.md specifications.

Phenotype transition risk table (from JCI paper observations):
```python
PHENOTYPE_TRANSITION_RISK = {
    ('CD8RM', 'CD8ACTIV'):  'HIGH',      # Reactivation of resident memory → escalate IS
    ('CD8EXH', 'CD8ACTIV'): 'HIGH',      # Re-emergence from exhaustion — dangerous
    ('CD8ACTIV', 'CD8EXH'): 'LOW',       # Exhaustion = treatment working
    ('CD8ACTIV', 'CD8RM'):  'MODERATE',  # Persistent but adapting
    ('CD8EXP', 'CD8EXP'):   'HIGH',      # Persistent expansion despite treatment
}
```

---

## PHASE 5 — APPLICATION 3: URINE-BASED MONITOR

**Requires paired urine + biopsy data. Same classifier architecture as App 1, trained on urine-derived cells.**

The urine monitor shares the MIL architecture with App 1 but is trained on urine-derived cells rather than biopsy cells, with urine-specific preprocessing to handle noise artifacts.

**Urine-specific noise corrections:**
- Bladder epithelium contamination: filter KRT7, KRT20, UPK1A, UPK2, UPK3A, EPCAM+ cells
- Variable cellularity: normalize by total T cells recovered, not total cells
- Higher MT threshold: <30% mitochondrial reads (vs. <20% for biopsy)
- Use cell fractions rather than absolute counts

Build `apps/app3_urine/` per the original CLAUDE.md specifications.

---

## API LAYER

Build `api/main.py` using FastAPI:

```python
from fastapi import FastAPI
from api.routers import classifier, clonotype, urine, rag, longitudinal, tcr_db

app = FastAPI(title="AlloScan Platform", version="0.2.0")

app.include_router(classifier.router,   prefix="/v1/classify")
app.include_router(clonotype.router,    prefix="/v1/clonotype")
app.include_router(urine.router,        prefix="/v1/urine")
app.include_router(rag.router,          prefix="/v1/rag")
app.include_router(longitudinal.router, prefix="/v1/longitudinal")
app.include_router(tcr_db.router,       prefix="/v1/tcr")    # ← new
```

**Core endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/classify/predict` | Run rejection classifier on H5AD file |
| POST | `/v1/clonotype/detect` | Run clonotype expansion detector |
| POST | `/v1/urine/predict` | Run urine rejection monitor |
| POST | `/v1/rag/report` | Generate IS recommendation report |
| POST | `/v1/longitudinal/track` | Run longitudinal clone tracker |
| POST | `/v1/tcr/upsert` | Add confirmed TCR to Pinecone database |
| GET  | `/v1/tcr/query` | Query similar TCRs by CDR3 sequence |
| GET  | `/v1/tcr/alloreactivity` | Estimate alloreactivity for new clone |
| GET  | `/v1/patient/{patient_id}/timeline` | Full patient timeline across all apps |
| GET  | `/health` | Health check |

---

## DATA COMPLIANCE & SECURITY

**Never commit to git:**
- Any files in `data/raw/`, `data/processed/`, `data/clinical/`
- Any `.h5ad`, `.rds`, `.fastq`, `.bam` files
- Any file containing patient IDs or clinical data
- Pinecone API keys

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
- Pinecone metadata must contain only de-identified fields — patient_id must be study code, never MRN

**IRB checklist before starting:**
- Verify existing IRB protocol permits external collaborators and AI/ML model development
- Execute Data Use Agreement (DUA) before any data transfer
- Verify institutional IP position on data generated under NIH funding (University TTO)
- If company entity formed: DUA between entity and UC Cincinnati / Stanford / UCSF

---

## EVALUATION METRICS

### App 1 (Rejection Classifier) — Primary commercial deliverable
- Primary: AUROC, sensitivity at 95% specificity
- Secondary: macro-averaged F1 across Banff classes
- Clinical target: sensitivity ≥ 90% for any rejection, ≥ 85% per Banff class
- Kit integration target: inference time < 60 seconds per sample on standard GPU

### App 2 (Clonotype Detector)
- Primary: sensitivity and PPV at operating threshold
- Secondary: calibration curve (predicted vs. observed expansion probability)
- Alloreactivity prediction: compared against Jurkat 76 MLR ground truth (5 confirmed clones)
- Database enrichment: % of new clones with ≥1 high-confidence Pinecone neighbor

### App 3 (Urine Monitor)
- Primary: AUROC for rejection prediction from urine vs. paired biopsy ground truth
- Secondary: false negative rate — missed rejections are the critical failure mode
- Noise correction: % bladder epithelium cells successfully filtered

### App 4 (RAG System)
- Retrieval: Recall@K (relevant paper in top-K retrieved chunks)
- Generation: clinical expert rating of recommendation quality (Likert 1–5)
- Factual accuracy: citation verification against source documents

### App 5 (Longitudinal Tracker)
- Clonotype matching accuracy: % of true persistent clones correctly identified
- Trajectory classification: accuracy of improving/stable/worsening vs. clinical ground truth
- Cross-patient match rate: % of new clones with a Pinecone neighbor from prior patients

### TCR Similarity Database (Pinecone)
- Query latency: <100ms for top-20 nearest neighbor search
- Alloreactivity prediction accuracy vs. MLR ground truth (as database grows)
- Database growth rate: TCR vectors added per month as platform scales

---

## BUILD ORDER

| Phase | Component | Blocker | Notes |
|-------|-----------|---------|-------|
| 0 | Data pipeline + Pinecone TCR DB | Cell Ranger outputs + clinical metadata | Foundation for everything |
| 1 | App 1 — Rejection classifier | Labeled biopsy data (POC on 13 JCI biopsies) | **Core commercial product** |
| 2 | App 4 — RAG IS Advisor | None (engineering only) | High-value layer on classifier |
| 3 | App 2 — Clonotype detector | TCR data with expansion labels | Pinecone enrichment built-in |
| 4 | App 5 — Longitudinal tracker | Serial biopsy data (POC on 4 patients) | |
| 5 | App 3 — Urine monitor | Paired urine + biopsy data | Requires prospective collection |
| 6 | API layer | All app modules complete | |
| 7 | Frontend | API complete | Static HTML for institutional pitches |

**Critical path: Phase 0 (pipeline + Pinecone) → Phase 1 (classifier) → Phase 6 (API)**

---

## NOTES FOR CLAUDE CODE

- **The rejection classifier is the primary deliverable.** When in doubt about priority, work on App 1. App 4 (RAG) is high value but is secondary to getting the classifier working end-to-end.
- **Pinecone is live infrastructure, not a mock.** The TCR database is not a demo component — it feeds the classifier's TCR feature vector and App 2's alloreactivity enrichment in production. Build it correctly from the start.
- **Never call `.X.toarray()` on the full AnnData matrix.** Always subset to cells of interest first. These matrices are (n_cells × 3000) sparse and will exhaust memory if densified in full.
- **The input to the classifier is variable-size by design.** n_cells changes per sample. The MIL architecture handles this — do not try to pad or truncate cells to a fixed count.
- **Always write tests alongside implementation.** Fixture data in `tests/fixtures/` should be small synthetic AnnData objects (50 cells, 100 genes) that contain no real patient data.
- **All model training logs to `models/evaluation/` with timestamp-stamped directories.** Never overwrite prior evaluation runs.
- **Every prediction endpoint must return a `confidence_score`.** Predictions with confidence < 0.7 must include `flag_for_expert_review: true`.
- **Clinical output schemas are contracts.** Once defined, do not change field names without updating all downstream consumers.
- **Pinecone upserts happen automatically after each patient is processed.** Do not require manual triggering — the database should grow silently as part of the normal inference pipeline.
- **When the full dataset is not yet available**, mock the Pinecone responses with 5–10 hardcoded JCI-derived TCR sequences so the classifier's TCR feature extraction can be developed and tested independently.
