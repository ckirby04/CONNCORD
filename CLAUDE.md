# CLAUDE.md — AlloScan: Precision Transplant Immunology AI Platform
### Based on Shi, Burg, Woodle, Hildeman et al. (JCI 2023) | v4
### DOI: 10.1172/JCI170191 | NCBI BioProject: PRJNA974568
### Full paper: `/documents/JCI 2023 paper by Woodle, Hildeman et al.pdf`
### PubMed Central citation: https://pmc.ncbi.nlm.nih.gov/articles/PMC10348771/

---

## DATA STATUS — DOWNLOADING NOW

Raw FASTQ data from NCBI BioProject PRJNA974568 (47 SRA experiments, ~580 GB) is
currently downloading into:

```
~/alloscan/data/raw/PRJNA974568/fastq/
```

Cell Ranger 6.1.2 must be run on the FASTQs before the pipeline can begin.
Do NOT start writing pipeline code until Cell Ranger outputs exist.
See the **WHEN DATA IS READY** section below for the exact checklist.

---

## COMPUTE ENVIRONMENT

This is a **personal machine running WSL2 (Ubuntu)** — not a cluster.
Every architectural and implementation decision must respect these hard limits.

```
OS:       Windows 11 + WSL2 (Ubuntu)
CPU:      Intel i7-12700K (12 cores / 20 threads)
RAM:      32 GB DDR5  ← the primary bottleneck for this workload
GPU 0:    RTX 5060 Ti 16 GB VRAM  ← use for ML training
GPU 1:    RTX 3070 Ti 8 GB VRAM   ← use for inference / secondary tasks
Storage:  Local SSD (monitor free space — raw + processed data ~800 GB total)
```

**Hard rules that apply everywhere in this codebase:**

1. **Never load more than one sample's full matrix into RAM at once.** Each sample is ~10,000 cells × 33,000 genes sparse. Loading all 13 simultaneously would require >100 GB RAM.
2. **Always work on the sparse matrix.** Never call `.X.toarray()` on any matrix larger than 5,000 cells × 3,000 genes without subsetting first.
3. **Use backed H5AD mode for the integrated object.** `sc.read_h5ad(path, backed='r')` streams from disk instead of loading into RAM.
4. **Process samples sequentially, not in parallel**, except where explicitly noted.
5. **Cell batch size for neural network training: 512 cells max** given VRAM constraints.
6. **Training GPU: cuda:0 (RTX 5060 Ti).** Never run Cell Ranger and ML training simultaneously.
7. **Cell Ranger uses all cores and memory.** Never run two Cell Ranger jobs simultaneously — it will OOM with 32 GB RAM.

---

## WHEN DATA IS READY — START HERE

When Cell Ranger finishes processing all samples, run this checklist before
touching any pipeline code. This confirms the data matches paper expectations.

### Step 1 — Verify Cell Ranger output structure

Each sample must have both a GEX and VDJ output directory under:

```
~/alloscan/data/raw/PRJNA974568/cellranger_outputs/
├── NR_1/
│   ├── filtered_feature_bc_matrix.h5       ← required
│   ├── metrics_summary.csv                 ← required
│   ├── filtered_contig_annotations.csv     ← required (from VDJ run)
│   └── clonotypes.csv                      ← required
├── NR_2/  ...
├── NR_3/  ...
├── TAC_1/ ...
├── TAC_2/ ...
├── TAC_3/ ...  ← 3 timepoints: PTD 217, 232, 295
├── TAC_4/ ...
├── BELA_1/ ... ← 2 timepoints: PTD 111, 125
├── BELA_2/ ...
├── BELA_3/ ...
├── ISCAL_1/ ... ← 3 timepoints: PTD 60, 78, 336 + urine
├── ISCAL_2/ ...
└── ISCAL_3/ ... ← 4 timepoints: PTD 137, 151, 179, 291 + paired urine
```

### Step 2 — Run data validation

Build and run `pipeline/validation/validate_cellranger.py`:

```python
import scanpy as sc
import pandas as pd
import os
import gc

# Expected cell counts from paper Figure 1E (within 10% is acceptable)
PAPER_EXPECTED = {
    'NR_1':    {'total_cells': 242,  'is_rejection': False},
    'NR_2':    {'total_cells': 1593, 'is_rejection': False},
    'NR_3':    {'total_cells': 1458, 'is_rejection': False},
    'TAC_1':   {'total_cells': 2619, 'is_rejection': True},
    'TAC_2':   {'total_cells': 4761, 'is_rejection': True},
    'TAC_3':   {'total_cells': 1214, 'is_rejection': True},
    'TAC_4':   {'total_cells': 1738, 'is_rejection': True},
    'BELA_1':  {'total_cells': 980,  'is_rejection': True},
    'BELA_2':  {'total_cells': 1639, 'is_rejection': True},
    'BELA_3':  {'total_cells': 888,  'is_rejection': True},
    'ISCAL_1': {'total_cells': 2846, 'is_rejection': True},
    'ISCAL_2': {'total_cells': 1295, 'is_rejection': True},
    'ISCAL_3': {'total_cells': 583,  'is_rejection': True},
}

DATA_ROOT = os.path.expanduser('~/alloscan/data/raw/PRJNA974568/cellranger_outputs')

def validate_sample(sample_id):
    sample_dir = os.path.join(DATA_ROOT, sample_id)
    results = {'sample_id': sample_id, 'status': 'OK', 'issues': []}

    required = ['filtered_feature_bc_matrix.h5', 'metrics_summary.csv',
                'filtered_contig_annotations.csv', 'clonotypes.csv']
    for f in required:
        if not os.path.exists(os.path.join(sample_dir, f)):
            results['issues'].append(f'MISSING: {f}')
            results['status'] = 'FAIL'

    if results['status'] == 'FAIL':
        return results

    adata = sc.read_10x_h5(os.path.join(sample_dir, 'filtered_feature_bc_matrix.h5'))
    results['n_cells'] = adata.n_obs
    results['n_genes'] = adata.n_vars

    metrics = pd.read_csv(os.path.join(sample_dir, 'metrics_summary.csv'))
    mapping_rate = float(str(metrics.get('Reads Mapped to Genome', ['0%'])[0]).replace('%',''))
    results['mapping_rate_pct'] = mapping_rate

    if adata.n_obs < 200:
        results['issues'].append(f'LOW CELL COUNT: {adata.n_obs}')
        results['status'] = 'WARN'
    if mapping_rate < 60:
        results['issues'].append(f'LOW MAPPING RATE: {mapping_rate}%')
        results['status'] = 'WARN'

    tcr_df = pd.read_csv(os.path.join(sample_dir, 'filtered_contig_annotations.csv'))
    n_productive = tcr_df[tcr_df['productive'] == 'True'].shape[0]
    results['n_productive_tcr_contigs'] = n_productive
    if n_productive == 0:
        results['issues'].append('NO PRODUCTIVE TCR CONTIGS')
        results['status'] = 'FAIL'

    del adata
    gc.collect()
    return results

if __name__ == '__main__':
    all_results = []
    for sample_id in PAPER_EXPECTED.keys():
        result = validate_sample(sample_id)
        all_results.append(result)
        icon = '✓' if result['status'] == 'OK' else '⚠' if result['status'] == 'WARN' else '✗'
        print(f'{icon} {sample_id}: {result.get("n_cells","?")} cells, '
              f'{result.get("mapping_rate_pct","?")}% mapped')
        for issue in result.get('issues', []):
            print(f'    → {issue}')

    report = os.path.expanduser('~/alloscan/data/raw/PRJNA974568/validation_report.csv')
    pd.DataFrame(all_results).to_csv(report, index=False)
    print(f'\nReport written to {report}')
    print('Proceed to Phase 0B only if all 13 index biopsies pass.')
```

**Only proceed to Phase 0B after all 13 index biopsies pass validation.**

---

## PROJECT OVERVIEW

AlloScan is a precision transplant immunology AI platform. It detects, tracks,
and informs clinical decisions about the ~20 expanded CD8+ T cell clonotypes
(CD8EXP) that drive kidney allograft rejection — without requiring an invasive
biopsy for routine surveillance.

**Two sample sources:**
- **Biopsy:** 18-gauge needle into transplanted kidney. Invasive. Gold standard. Apps 1, 2, 5.
- **Urine:** CD8EXP traverse the renal tubular basement membrane during tubulitis and shed into urine. Non-invasive. App 3. Known limitation: CD8RM clones are retained in the kidney and do NOT appear in urine.

**Commercial context:** The rejection classifier (App 1) is the core product —
FDA-cleared, embedded in the kit workflow. RAG (App 4) is the high-value layer on top.

Platform layers:
- **Layer 1 (Detection):** App 1 (rejection classifier) + App 2 (clonotype detector)
- **Layer 2 (Monitoring):** App 3 (urine surveillance) + App 5 (longitudinal tracking)
- **Layer 3 (Decision Support):** App 4 (RAG immunosuppression advisor)
- **Foundation:** TCR Similarity Database (Pinecone)

---

## EXACT SOFTWARE VERSIONS FROM THE JCI PAPER

```
Cell Ranger:      6.1.2
Seurat:           4.1.0
R:                4.2.0
RStudio:          4.1.1
Immunarch:        0.9.0
Reference genome: GRCh38
Gene annotation:  GENCODE release 32
Sequencer:        NovaSeq 6000
10x platform:     Chromium Single Cell 5' V(D)J Reagent Kit v1.1
Cell loading:     ~17,400 loaded → ~10,000 recovered per sample
Target reads:     >320M reads per sample
```

---

## REPOSITORY STRUCTURE

```
~/alloscan/                                  ← WSL2 home directory
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .env                                     # Never committed
├── .env.example
├── .gitignore
│
├── data/
│   ├── raw/                                 # Never committed
│   │   └── PRJNA974568/
│   │       ├── fastq/                       # Deleted after Cell Ranger per sample
│   │       ├── cellranger_outputs/          # Primary input to pipeline
│   │       ├── logs/
│   │       │   ├── download.log
│   │       │   └── validation_report.csv
│   │       └── metadata/
│   │           └── PRJNA974568_runinfo.csv
│   ├── processed/                           # Per-sample H5AD after QC
│   ├── integrated/                          # Multi-sample integrated H5AD
│   ├── clinical/                            # Clinical metadata CSVs
│   ├── tcr/
│   │   ├── per_sample/
│   │   └── ground_truth/                   # 5 confirmed alloreactive TCRs from ISCAL_1
│   ├── literature/                          # ~482 paper corpus for RAG
│   └── drug_targets/
│       └── drug_gene_map.json
│
├── pipeline/
│   ├── validation/
│   │   └── validate_cellranger.py           # Run first when data is ready
│   ├── ingestion/
│   │   └── ingest.py
│   ├── qc/
│   │   └── qc_filters.py
│   ├── integration/
│   │   └── integrate.py
│   ├── annotation/
│   │   └── annotate.py
│   └── tcr_assembly/
│       └── clonotype_calling.py
│
├── tcr_db/
│   ├── embedder.py
│   ├── indexer.py
│   ├── query.py
│   ├── seed_ground_truth.py
│   └── schemas.py
│
├── apps/
│   ├── app1_classifier/
│   ├── app2_clonotype/
│   ├── app3_urine/
│   ├── app4_rag/
│   └── app5_longitudinal/
│
├── models/
│   ├── weights/
│   ├── configs/
│   └── evaluation/
│
├── api/
│   ├── main.py
│   ├── routers/
│   └── schemas/
│
├── frontend/
│   └── static/
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
        ├── synthetic_adata.h5ad             # 50 cells, 100 genes — no real patient data
        ├── synthetic_tcr.csv
        └── longitudinal_fixtures.py         # Hardcoded PTD timepoints from paper Table 2
```

---

## PHASE 0 — DATA PIPELINE & INFRASTRUCTURE

### 0A. Environment Setup (WSL2)

```bash
# Inside WSL2 terminal
conda create -n alloscan python=3.11 -y
conda activate alloscan

pip install scanpy anndata scirpy
pip install scvi-tools
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers sentence-transformers
pip install faiss-gpu pinecone
pip install fastapi uvicorn pydantic
pip install pandas numpy scipy scikit-learn scrublet
pip install pytest pytest-cov

# Verify GPUs visible
python -c "import torch; print(torch.cuda.device_count(), 'GPUs')"
# Expected: 2 GPUs
```

`.env` at `~/alloscan/.env`:
```
ANTHROPIC_API_KEY=your_key_here
PINECONE_API_KEY=your_pinecone_key_here
PINECONE_INDEX_NAME=alloscan-tcr-db

DATA_ROOT=/home/<username>/alloscan/data
RAW_DATA=/home/<username>/alloscan/data/raw/PRJNA974568
CELLRANGER_OUTPUTS=/home/<username>/alloscan/data/raw/PRJNA974568/cellranger_outputs
MODEL_WEIGHTS=/home/<username>/alloscan/models/weights
RAG_INDEX_PATH=/home/<username>/alloscan/data/literature/faiss_index

TRAINING_GPU=0    # RTX 5060 Ti 16GB
INFERENCE_GPU=1   # RTX 3070 Ti 8GB
```

### 0B. Data Ingestion

Build `pipeline/ingestion/ingest.py`:

**Memory strategy: one sample at a time, write H5AD, free RAM, repeat.**

```python
import scanpy as sc
import scirpy as ir
import pandas as pd
import os
import gc

# Clinical metadata from paper Table 1 and Table 2
CLINICAL_METADATA = {
    'NR_1':    {'is_rejection': False, 'rejection_type': 'none', 'banff_class': 'none',
                'is_regimen': 'tacrolimus',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'protocol'},
    'NR_2':    {'is_rejection': False, 'rejection_type': 'none', 'banff_class': 'none',
                'is_regimen': 'iscalimab',   'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'protocol'},
    'NR_3':    {'is_rejection': False, 'rejection_type': 'none', 'banff_class': 'none',
                'is_regimen': 'iscalimab',   'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'protocol'},
    'TAC_1':   {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'tacrolimus',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'TAC_2':   {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'tacrolimus',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'TAC_3':   {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': '1B',
                'is_regimen': 'tacrolimus',  'sample_source': 'biopsy',
                'post_transplant_day': 217,  'biopsy_type': 'for_cause'},
    'TAC_4':   {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'tacrolimus',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'BELA_1':  {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': '2A',
                'is_regimen': 'belatacept',  'sample_source': 'biopsy',
                'post_transplant_day': 111,  'biopsy_type': 'for_cause'},
    'BELA_2':  {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'belatacept',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'BELA_3':  {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'belatacept',  'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'ISCAL_1': {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': '1A',
                'is_regimen': 'iscalimab',   'sample_source': 'biopsy',
                'post_transplant_day': 60,   'biopsy_type': 'for_cause'},
    'ISCAL_2': {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': 'unknown',
                'is_regimen': 'iscalimab',   'sample_source': 'biopsy',
                'post_transplant_day': None, 'biopsy_type': 'for_cause'},
    'ISCAL_3': {'is_rejection': True,  'rejection_type': 'ACR', 'banff_class': '1B',
                'is_regimen': 'iscalimab',   'sample_source': 'biopsy',
                'post_transplant_day': 137,  'biopsy_type': 'for_cause'},
}

CELLRANGER_DIR = os.environ.get('CELLRANGER_OUTPUTS',
    os.path.expanduser('~/alloscan/data/raw/PRJNA974568/cellranger_outputs'))
PROCESSED_DIR = os.path.expanduser('~/alloscan/data/processed')
os.makedirs(PROCESSED_DIR, exist_ok=True)

def ingest_sample(sample_id: str) -> str:
    output_path = os.path.join(PROCESSED_DIR, f'{sample_id}.h5ad')
    if os.path.exists(output_path):
        print(f'{sample_id}: already processed, skipping')
        return output_path

    h5_path = os.path.join(CELLRANGER_DIR, sample_id, 'filtered_feature_bc_matrix.h5')
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    meta = CLINICAL_METADATA[sample_id]
    for key, val in meta.items():
        adata.obs[key] = val
    adata.obs['sample_id'] = sample_id
    adata.obs['patient_id'] = sample_id

    # Attach TCR data
    tcr_path = os.path.join(CELLRANGER_DIR, sample_id, 'filtered_contig_annotations.csv')
    try:
        tcr = ir.io.read_10x_vdj(tcr_path)
        ir.pp.merge_with_ir(adata, tcr)
    except Exception as e:
        print(f'{sample_id}: WARNING TCR load failed: {e}')

    # Collapse TRA/TRB gene variants (matching paper Methods)
    for col in adata.obs.columns:
        if ('TRA_' in col or 'TRB_' in col) and hasattr(adata.obs[col], 'str'):
            adata.obs[col] = adata.obs[col].str.split('/').str[0]

    adata.write_h5ad(output_path, compression='gzip')
    print(f'{sample_id}: written {adata.n_obs} cells to {output_path}')

    del adata
    gc.collect()
    return output_path

def ingest_all():
    return [ingest_sample(sid) for sid in CLINICAL_METADATA]
```

### 0C. Quality Control

Build `pipeline/qc/qc_filters.py`:

```python
import scanpy as sc
import scrublet as scr
import gc

def apply_qc_filters(adata, sample_id: str):
    """
    EXACT thresholds from Shi et al. JCI 2023 Methods. Do not change these values.
    """
    adata.var['mt'] = adata.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], inplace=True)

    n_before = adata.n_obs
    adata = adata[adata.obs['pct_counts_mt'] <= 25]    # paper: "more than 25% excluded"
    adata = adata[adata.obs['n_genes_by_counts'] >= 200]  # paper: "fewer than 200 genes excluded"

    scrub = scr.Scrublet(adata.X)
    doublet_scores, predicted_doublets = scrub.scrub_doublets(verbose=False)
    adata.obs['doublet_score'] = doublet_scores
    adata.obs['is_doublet'] = predicted_doublets
    adata = adata[~adata.obs['is_doublet']]

    print(f'{sample_id}: {n_before} → {adata.n_obs} cells after QC')
    return adata
```

### 0D. Integration

Build `pipeline/integration/integrate.py`:

**Memory strategy: normalize per-sample, select HVGs to reduce to 3000 genes,
then concatenate. 13 × 10,000 cells × 3,000 genes fits in 32 GB.**

```python
import scanpy as sc
import harmonypy as hm
import gc
import os

PROCESSED_DIR  = os.path.expanduser('~/alloscan/data/processed')
INTEGRATED_DIR = os.path.expanduser('~/alloscan/data/integrated')
os.makedirs(INTEGRATED_DIR, exist_ok=True)

def integrate_samples(sample_ids: list):
    adatas = []
    for sample_id in sample_ids:
        adata = sc.read_h5ad(os.path.join(PROCESSED_DIR, f'{sample_id}.h5ad'))
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor='seurat')
        adata = adata[:, adata.var['highly_variable']]  # reduce to 3000 genes now
        adatas.append(adata)

    combined = adatas[0].concatenate(adatas[1:], batch_key='sample_id',
                                     batch_categories=sample_ids)
    del adatas
    gc.collect()

    sc.pp.highly_variable_genes(combined, n_top_genes=3000,
                                batch_key='sample_id', flavor='seurat')
    combined = combined[:, combined.var['highly_variable']]

    sc.pp.scale(combined, max_value=10)
    sc.tl.pca(combined, n_comps=50, svd_solver='arpack')

    # Harmony batch correction (matching paper's multi-sample integration)
    ho = hm.run_harmony(combined.obsm['X_pca'], combined.obs,
                        'sample_id', max_iter_harmony=30)
    combined.obsm['X_pca_harmony'] = ho.Z_corr.T

    sc.pp.neighbors(combined, use_rep='X_pca_harmony', n_neighbors=15, n_pcs=50)
    sc.tl.umap(combined)
    sc.tl.leiden(combined, resolution=0.5, key_added='leiden_16')  # target ~16 clusters

    output_path = os.path.join(INTEGRATED_DIR, 'integrated_all_samples.h5ad')
    combined.write_h5ad(output_path, compression='gzip')
    del combined
    gc.collect()
    return output_path
```

### 0E. Annotation

Build `pipeline/annotation/annotate.py`:

**CORRECTED cluster names from paper Figures 1–3. Do not modify or invent new names.**

```python
# 16-cluster annotation (Figure 1)
CLUSTER_16_ANNOTATIONS = {
    0: 'gamma_delta_T', 1: 'CD4_T', 2: 'CD8_T', 3: 'Proliferating_T',
    4: 'CD8_T', 5: 'B_cell', 6: 'Myeloid', 7: 'Myeloid', 8: 'pDC',
    9: 'Proximal_tubule', 10: 'Proximal_tubule', 11: 'Proximal_tubule',
    12: 'Loop_of_Henle', 13: 'Distal_tubule', 14: 'Endothelial', 15: 'Distal_tubule',
}

# 9-cluster CD8+ T cell annotation (Figure 3)
# CRITICAL: CD8NAIVE, CD8IEL, CD8REG do not exist in this paper
CD8_SUBSET_ANNOTATIONS = {
    'CD8CIRCM_1': {'cluster': 0, 'key_markers': ['S1PR1', 'PRF1', 'GZMB']},
    'CD8CIRCM_2': {'cluster': 1, 'key_markers': ['S1PR1']},
    'CD8RM_1':    {'cluster': 2, 'key_markers': ['ZNF683', 'CD69', 'CXCR6']},
    'CD8EXH_1':   {'cluster': 3, 'key_markers': ['TOX', 'HAVCR2', 'PDCD1', 'TIGIT', 'LAG3']},
    'CD8RM_2':    {'cluster': 4, 'key_markers': ['ZNF683', 'CD69', 'CXCR6', 'GZMB', 'IFNG']},
    'CD8EXH_2':   {'cluster': 5, 'key_markers': ['TOX', 'HAVCR2', 'PDCD1', 'TIGIT', 'LAG3']},
    'CD8ACTIV':   {'cluster': 6, 'key_markers': ['GZMB', 'IFNG', 'PRF1', 'HLA-DRA', 'CX3CR1']},
    'CD8EXH_3':   {'cluster': 7, 'key_markers': ['TOX', 'HAVCR2', 'PDCD1', 'TIGIT', 'LAG3']},
    'CD8PROLIF':  {'cluster': 8, 'key_markers': ['MKI67']},
}

ACTIVATION_MARKERS = ['PRF1', 'GZMB', 'IFNG', 'HLA-DRA', 'CX3CR1', 'TBX21', 'MKI67']
EXHAUSTION_MARKERS = ['TOX', 'PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'NR4A1', 'NKG7']
MEMORY_MARKERS     = ['ZNF683', 'PRDM1', 'CD69', 'ITGAE', 'CXCR6', 'S1PR1', 'SELL']

# CD8EXP signature — higher than CD8UNEXP (Figure 4C)
CD8EXP_SIGNATURE_GENES = [
    'HLA-DRB5', 'HLA-DRA', 'HLA-DQA2', 'HLA-DRB1', 'HLA-DPA1', 'HLA-DPB1', 'HLA-DQA1',
    'GZMH', 'GZMB', 'GNLY', 'PRF1', 'KLRD1', 'KLRG1', 'IFNG',
    'CCL3', 'CCL4', 'CCL4L2', 'ITGAE', 'TNFRSF9',
]

def identify_cd8_cells(adata):
    """
    Exact from paper: 'subsetting of CD8+ clusters and removal
    of cells expressing CD4, TRDC, and CD68'
    """
    cd8_mask = (
        adata.obs['cell_type'].isin(['CD8_T', 'Proliferating_T']) &
        (adata[:, 'CD4'].X.toarray().flatten()  < 1) &
        (adata[:, 'TRDC'].X.toarray().flatten() < 1) &
        (adata[:, 'CD68'].X.toarray().flatten() < 1)
    )
    return adata[cd8_mask]
```

### 0F. TCR Clonotype Calling

Build `pipeline/tcr_assembly/clonotype_calling.py`:

```python
import scirpy as ir

def call_clonotypes(adata):
    """
    EXACT expansion definition from paper:
    'Clonotypes with identical CDR3alpha/beta sequences present in MORE THAN 2 cells'
    Exactly 2 cells = UNEXPANDED. Use strictly > 2, never >= 2.
    """
    ir.tl.define_clonotypes(adata, receptor_arms='all', dual_ir='primary_only')
    adata.obs['is_expanded'] = adata.obs['clone_id_size'] > 2  # NOT >= 2
    return adata
```

---

## PHASE 0G — TCR SIMILARITY DATABASE (PINECONE)

Seed immediately with 5 confirmed alloreactive TCRs from ISCAL_1 PTD 60.
All 5 confirmed via Jurkat 76 MLR (Figure 3E) — clone numbers 1, 2, 6, 8, 11.
Extract exact CDR3 sequences from the ISCAL_1 filtered_contig_annotations.csv
by matching the top 5 expanded clonotypes by clone size.

```python
# tcr_db/seed_ground_truth.py
GROUND_TRUTH_ALLOREACTIVE_TCRS = [
    {'clone_label': f'ISCAL1_clone{n}', 'patient_id': 'ISCAL_1',
     'is_regimen': 'iscalimab', 'alloreactivity_confirmed': True,
     'alloreactivity_method': 'Jurkat76_MLR', 'post_transplant_day': 60,
     'banff_class': '1A', 'rejection_type': 'ACR',
     'TRA_cdr3': None, 'TRB_cdr3': None}  # populate from NCBI data
    for n in [1, 2, 6, 8, 11]
]
```

Pinecone index setup:
```python
from pinecone import Pinecone, ServerlessSpec
pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])
pc.create_index(
    name=os.environ['PINECONE_INDEX_NAME'],
    dimension=320,    # ESM-2 8M embedding dimension
    metric='cosine',
    spec=ServerlessSpec(cloud='aws', region='us-east-1')
)
```

---

## PHASE 1 — APPLICATION 1: REJECTION CLASSIFIER

**Core commercial product. Build first after Phase 0 completes.**

### Why MIL (not a standard MLP)

n_cells varies per sample (~10,000 per biopsy). A standard MLP requires fixed input.
Multiple Instance Learning (MIL) resolves this with two stages:

**Stage 1 — Per-cell MLP (fixed: 3,000 genes)**
```
(n_cells, 3000) → [Shared MLP] → (n_cells, 256)
```

**Stage 2 — Attention aggregation (resolves variable length)**
```
(n_cells, 256) → [Attention] → (256,)  +  attention_weights for interpretability
```

**Stage 3 — Fusion with pathway scores and Pinecone TCR features**
```
(256,) + (30,) + (50,) → [Fusion MLP] → multi-task output heads
```

### Memory-Efficient Training on 32 GB RAM

Architecture already implemented in `apps/app1_classifier/`:
- `BiopsyDataset`: loads one biopsy at a time from disk H5AD — never holds all 13 in RAM
- `CellLevelEncoder` + `AttentionAggregator`: MIL with cell batch size 512 for 16 GB VRAM
- `RejectionClassifier`: fusion of (256,) cell + (30,) pathway + (50,) TCR features
- `AsymmetricTverskyLoss`: alpha=0.7 (FN), beta=0.3 (FP) — heavily penalize missed rejections
- Training GPU: `cuda:0` (RTX 5060 Ti). Process cells in batches, move to CPU between batches.

### Drug-Target Pathway Gene Sets (Scale 2)

```python
PATHWAY_GENE_SETS = {
    'mtor_activation':    ['MTOR', 'RPTOR', 'RICTOR', 'RPS6KB1', 'EIF4EBP1'],
    'mtor_negative_reg':  ['TSC1', 'TSC2'],          # Low = mTOR hyperactivation → everolimus
    'fkbp_calcineurin':   ['FKBP1A', 'PPP3CA', 'NFATC1', 'NFATC2'],  # High → tacrolimus
    'tnf_family':         ['CD27', 'TNFRSF9', 'CD70'],
    'cd28_costimulation': ['CD28', 'CD80', 'CD86', 'ICOS', 'ICOSLG'],
    'cd40_pathway':       ['CD40', 'CD40LG', 'TRAF2', 'TRAF6'],
    'exhaustion':         ['TOX', 'PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'NR4A1', 'NKG7'],
    'cytotoxicity':       ['PRF1', 'GZMB', 'GZMH', 'GZMK', 'GNLY', 'FASLG', 'KLRD1'],
    'ifn_gamma':          ['IFNG', 'STAT1', 'IRF1', 'CXCL9', 'CXCL10'],
    'resident_memory':    ['ZNF683', 'CD69', 'ITGAE', 'CXCR6', 'PRDM1'],
    'tissue_egress':      ['S1PR1', 'SELL'],
    'proliferation':      ['MKI67', 'TOP2A', 'CDK1', 'PCNA'],
    'chemokines':         ['CCL3', 'CCL4', 'CCL4L2', 'CX3CR1'],
    'purine_synthesis':   ['IMPDH1', 'IMPDH2'],
}
```

### Clinical Output Schema

```python
from pydantic import BaseModel
from typing import List, Optional

class RejectionPrediction(BaseModel):
    sample_id: str
    sample_source: str                     # "biopsy" | "urine"
    rejection_probability: float
    rejection_predicted: bool
    banff_class_predicted: str             # "1A"|"1B"|"2A"|"2B"|"3"|"borderline"|"none"
    banff_class_probabilities: dict
    treatment_response_predicted: str      # "first_line"|"escalation_required"|"refractory"
    confidence_score: float
    flag_for_expert_review: bool           # True if confidence < 0.7
    n_expanded_clones_detected: int
    dominant_cd8_phenotype: str
    mtor_activation_score: float           # belatacept → everolimus decision key
    fkbp1a_expression_score: float         # iscalimab → tacrolimus decision key
    top_alloreactive_clones: List[dict]
    key_pathway_activations: List[str]
    attention_top_cells: List[str]
    recommended_action: str
    urine_cd8rm_caveat: Optional[str]      # Always populated for urine samples
```

---

## PHASE 2 — APPLICATION 4: RAG IMMUNOSUPPRESSION ADVISOR

Engineering problem — no additional data needed. Build second.

Automates the molecular-to-therapeutic logic from the paper:
- RPTOR↑, RICTOR↑, TSC1↓, TSC2↓ (belatacept) → everolimus
- FKBP1A↑ (iscalimab) → tacrolimus
- CD27↑, TNFRSF9↑, CD70↑ (iscalimab) → potential TNF family targets

Uses FAISS (static ~482-paper corpus) + Claude API. Full implementation
per CLAUDE_v2 specifications.

---

## PHASE 3 — APPLICATION 2: CLONOTYPE EXPANSION DETECTOR

Three-model ensemble (Isolation Forest + Random Forest + Autoencoder).
Enriched with Pinecone alloreactivity estimates.
Expansion threshold: strictly **>2 cells** (never >=2).
Runs on CPU — no GPU needed.

---

## PHASE 4 — APPLICATION 5: LONGITUDINAL CLONE TRACKER

### Ground Truth Fixtures from Paper Tables 2 (hardcode in tests/fixtures/)

```python
LONGITUDINAL_GROUND_TRUTH = {
    'TAC_3': {
        'is_regimen': 'tacrolimus',
        'timepoints': [
            {'ptd': 217, 'banff_class': '1B', 'n_expanded': 26,
             'total_clonotypes': 336, 'total_cells': 684},
            {'ptd': 232, 'banff_class': 'BL', 'n_expanded': 24,
             'total_clonotypes': 182, 'total_cells': 383,
             'overlap_with_ptd217': 10,
             'notes': 'CD8EXP freq 7.7%→13.2% despite improvement. CD8RM appeared.'},
            {'ptd': 295, 'banff_class': 'NR', 'n_expanded': 5,
             'total_clonotypes': 95,  'total_cells': 147,
             'overlap_with_ptd232': 3},
        ]
    },
    'BELA_1': {
        'is_regimen': 'belatacept',
        'timepoints': [
            {'ptd': 111, 'banff_class': '2A', 'n_expanded': 8,
             'total_clonotypes': 321, 'total_cells': 401,
             'notes': 'CD8EXP in CD8CIRCM + CD8ACTIV — belatacept-resistant memory phenotype'},
            {'ptd': 125, 'banff_class': 'BL', 'n_expanded': 4,
             'total_clonotypes': 241, 'total_cells': 274,
             'overlap_with_ptd111': 1,
             'notes': 'Limited DEG changes despite histologic improvement'},
        ]
    },
    'ISCAL_1': {
        'is_regimen': 'iscalimab',
        'timepoints': [
            {'ptd': 60,  'banff_class': '1A', 'n_expanded': 35,
             'total_clonotypes': 536, 'total_cells': 728,
             'notes': '5 TCRs confirmed alloreactive — Pinecone ground truth'},
            {'ptd': 78,  'banff_class': 'NR', 'n_expanded': 28,
             'total_clonotypes': 448, 'total_cells': 583,
             'notes': 'CD8ACTIV→CD8EXH. Freq 6.5%→6.3%. Treatment working.'},
            {'ptd': 336, 'banff_class': 'NR', 'n_expanded': 1,
             'total_clonotypes': 43,  'total_cells': 55,
             'notes': 'ONE clone persisted 1 year as CD8RM (ZNF683+). Confirmed alloreactive.'},
        ]
    },
    'ISCAL_3': {
        'is_regimen': 'iscalimab',
        'timepoints': [
            {'ptd': 137, 'banff_class': '1B',       'n_expanded_biopsy': 7,
             'n_expanded_urine': 11, 'biopsy_urine_overlap': 4,
             'notes': 'CD8RM in biopsy only — NOT in urine. Retained in kidney.'},
            {'ptd': 151, 'banff_class': '1B',       'n_expanded_biopsy': 43,
             'n_expanded_urine': 21, 'biopsy_urine_overlap': 16,
             'notes': 'ALL PTD 137 CD8EXP still present — treatment-refractory emerging'},
            {'ptd': 179, 'banff_class': 'BL',       'n_expanded_biopsy': 18,
             'n_expanded_urine': 12, 'biopsy_urine_overlap': 7,
             'notes': '72% previously observed. Majority shifted to CD8EXH.'},
            {'ptd': 291, 'banff_class': '1B_mixed', 'n_expanded_biopsy': 16,
             'n_expanded_urine': 3,  'biopsy_urine_overlap': 1,
             'dsa_positive': True,
             'notes': 'TREATMENT-REFRACTORY. New ZNF683+CD160+ clone = HIGHEST RISK PATTERN. DSA positive.'},
        ]
    }
}

PHENOTYPE_TRANSITION_RISK = {
    ('CD8RM',   'CD8ACTIV'): 'HIGH',
    ('CD8EXH',  'CD8ACTIV'): 'HIGH',
    ('CD8ACTIV','CD8EXH'):   'LOW',
    ('CD8ACTIV','CD8RM'):    'MODERATE',
    ('CD8EXP',  'CD8EXP'):   'HIGH',
}

# Highest-risk pattern: new clone with this signature = immediate alert
PATHOGENIC_CD8RM_MARKERS = ['ZNF683', 'CD160', 'HOPX', 'KLRB1', 'CXCR6']
```

---

## PHASE 5 — APPLICATION 3: URINE-BASED MONITOR

Same MIL architecture as App 1, trained on urine-derived cells.

CD8RM blind spot: always include `urine_cd8rm_caveat` in output.

Urine QC (higher MT threshold than biopsy):
```python
BLADDER_EPITHELIUM_MARKERS = ['KRT7', 'KRT20', 'UPK1A', 'UPK2', 'UPK3A', 'EPCAM']

def filter_urine_artifacts(adata):
    adata = adata[adata.obs['pct_counts_mt'] <= 30]  # biopsy uses 25%
    sc.tl.score_genes(adata, BLADDER_EPITHELIUM_MARKERS, score_name='bladder_score')
    adata = adata[adata.obs['bladder_score'] < 0.3]
    return adata
```

Ground truth: ISCAL_3 Figure 8C Venn diagrams:
- PTD 137: 3 biopsy-only, 4 overlap, 7 urine-only
- PTD 151: 27 biopsy-only, 16 overlap, 5 urine-only
- PTD 179: 11 biopsy-only, 7 overlap, 5 urine-only
- PTD 291: 15 biopsy-only, 1 overlap, 2 urine-only

---

## API LAYER

```python
from fastapi import FastAPI
from api.routers import classifier, clonotype, urine, rag, longitudinal, tcr_db

app = FastAPI(title='AlloScan Platform', version='0.4.0')
app.include_router(classifier.router,   prefix='/v1/classify')
app.include_router(clonotype.router,    prefix='/v1/clonotype')
app.include_router(urine.router,        prefix='/v1/urine')
app.include_router(rag.router,          prefix='/v1/rag')
app.include_router(longitudinal.router, prefix='/v1/longitudinal')
app.include_router(tcr_db.router,       prefix='/v1/tcr')
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/classify/predict` | Run rejection classifier |
| POST | `/v1/clonotype/detect` | Run clonotype expansion detector |
| POST | `/v1/urine/predict` | Run urine rejection monitor |
| POST | `/v1/rag/report` | Generate IS recommendation report |
| POST | `/v1/longitudinal/track` | Run longitudinal clone tracker |
| POST | `/v1/tcr/upsert` | Add confirmed TCR to Pinecone |
| GET  | `/v1/tcr/query` | Query similar TCRs by CDR3 |
| GET  | `/v1/tcr/alloreactivity` | Estimate alloreactivity |
| GET  | `/v1/patient/{id}/timeline` | Full patient timeline |
| GET  | `/health` | Health check |

---

## DATA COMPLIANCE & SECURITY

```gitignore
data/raw/
data/processed/
data/integrated/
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

HIPAA: Patient IDs → study codes. Dates → shifted per patient. No MRN/SSN/name.
IRB 2017-4696 and 2019-0469 (UC). Public PRJNA974568: no DUA required.

---

## EVALUATION METRICS

| App | Primary Metric | POC Target |
|-----|---------------|------------|
| App 1 | AUROC, sensitivity @95% specificity | Reproduce paper rejection separation |
| App 2 | Sensitivity + PPV at threshold | >2 cell cutoff matches Figure 3C counts |
| App 3 | AUROC vs paired biopsy | CD8RM FNR tracked explicitly |
| App 4 | Recall@K + expert Likert 1–5 | mTOR↑→everolimus, FKBP1A↑→tacrolimus |
| App 5 | Clone matching accuracy | 4-patient paper ground truth |
| Pinecone | Query latency <100ms | 5 ground truth TCRs validate correctly |

---

## BUILD ORDER

| Phase | Component | Status |
|-------|-----------|--------|
| Pre-0 | Cell Ranger on PRJNA974568 FASTQs | **IN PROGRESS** |
| 0 | validate_cellranger.py + full pipeline | Start when Cell Ranger done |
| 0G | Pinecone seed with 5 ground truth TCRs | After Phase 0 |
| 1 | App 1 — Rejection classifier | Core product |
| 2 | App 4 — RAG IS Advisor | No data blocker |
| 3 | App 2 — Clonotype detector | After Phase 0 |
| 4 | App 5 — Longitudinal tracker | Fixtures hardcoded |
| 5 | App 3 — Urine monitor | ISCAL_3 data available |
| 6 | API layer | After all apps |
| 7 | Frontend | After API |

---

## NOTES FOR CLAUDE CODE

- **Full paper: `/documents/JCI 2023 paper by Woodle, Hildeman et al.pdf`** — read it directly for any biological question. Citation: https://pmc.ncbi.nlm.nih.gov/articles/PMC10348771/
- **Data is downloading to `~/alloscan/data/raw/PRJNA974568/`.** Do not start pipeline code until Cell Ranger outputs exist and `validate_cellranger.py` passes.
- **32 GB RAM is the primary constraint.** Never load >1 sample's full matrix at once. Use backed H5AD for integrated object. Process sequentially.
- **Cell batch size: 512 max** for neural network training on 16 GB VRAM.
- **Training GPU: cuda:0 (RTX 5060 Ti).** Never run Cell Ranger and training simultaneously.
- **QC: 25% MT threshold exactly.** Not 20%. From paper Methods.
- **Expansion: strictly >2 cells.** Exactly 2 = unexpanded.
- **CD8 clusters: exact Figure 3 names only.** CD8NAIVE, CD8IEL, CD8REG do not exist.
- **Never call `.X.toarray()` on matrices >5,000 cells × 3,000 genes** without subsetting first.
- **5 ground truth TCRs: ISCAL_1 PTD 60, clones 1/2/6/8/11.** Seed Pinecone first.
- **CD8RM urine blind spot is biological, not a bug.** Always include `urine_cd8rm_caveat`.
- **Pathogenic CD8RM: ZNF683+CD160+** from ISCAL_3 PTD 291. Highest-risk pattern.
- **All training logs to `models/evaluation/` with timestamps.** Never overwrite.
- **Every prediction endpoint: `confidence_score` required.** <0.7 → `flag_for_expert_review: true`.
- **Schemas are contracts.** Never change field names without updating all consumers.
- **Pinecone upserts are automatic** after each patient is processed.
- **Tests use synthetic data only.** No real patient sequences in fixtures.
