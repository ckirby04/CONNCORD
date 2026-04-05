#!/usr/bin/env python
"""
End-to-end pipeline runner.

Usage:
  # Full pipeline from Cell Ranger outputs:
  python scripts/run_pipeline.py --data-dir /path/to/cellranger/outputs --clinical /path/to/clinical.csv

  # Train on synthetic data (for testing):
  python scripts/run_pipeline.py --synthetic

  # Train only App 2:
  python scripts/run_pipeline.py --synthetic --app app2

  # Train only App 1:
  python scripts/run_pipeline.py --synthetic --app app1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_synthetic(app: str = "all", n_epochs: int = 30):
    """Run the full pipeline on synthetic fixture data."""
    import anndata as ad
    from tests.fixtures.conftest import create_synthetic_adata

    print("=" * 60)
    print("  AlloScan Pipeline — Synthetic Data Mode")
    print("=" * 60)

    # Create synthetic multi-sample dataset
    adatas = [
        create_synthetic_adata(patient_id="TXP-001", sample_id="S1", rng_seed=42),
        create_synthetic_adata(patient_id="TXP-002", sample_id="S2", rng_seed=43),
        create_synthetic_adata(patient_id="TXP-003", sample_id="S3", rng_seed=44),
        # Duplicate with different seeds for more training data
        create_synthetic_adata(patient_id="TXP-001", sample_id="S4", rng_seed=100),
        create_synthetic_adata(patient_id="TXP-002", sample_id="S5", rng_seed=101),
        create_synthetic_adata(patient_id="TXP-003", sample_id="S6", rng_seed=102),
    ]
    combined = ad.concat(adatas, join="outer")
    combined.obs_names_make_unique()
    print(f"\nCombined dataset: {combined.n_obs} cells, {combined.n_vars} genes, {len(adatas)} samples")

    if app in ("all", "app2"):
        print("\n" + "-" * 60)
        print("  Training App 2: Clonotype Expansion Detector")
        print("-" * 60)
        from models.training.trainer_app2 import run_training as train_app2

        results_app2 = train_app2(
            combined,
            ae_epochs=min(n_epochs, 30),
            val_fraction=0.3,
        )

    if app in ("all", "app1"):
        print("\n" + "-" * 60)
        print("  Training App 1: Rejection Classifier")
        print("-" * 60)
        from models.training.trainer_app1 import run_training as train_app1

        results_app1 = train_app1(
            combined,
            n_epochs=n_epochs,
            val_fraction=0.3,
            patience=15,
        )

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


def run_real_data(data_dir: str, clinical_csv: str, vdj_dir: str = None, app: str = "all", n_epochs: int = 50):
    """Run the full pipeline on real Cell Ranger data."""
    from pathlib import Path

    data_path = Path(data_dir)
    clinical_path = Path(clinical_csv)

    print("=" * 60)
    print("  AlloScan Pipeline — Real Data Mode")
    print("=" * 60)

    # Step 1: Ingestion
    print("\n[Step 1/5] Ingesting Cell Ranger outputs...")
    from pipeline.ingestion.ingest import load_cellranger_sample

    sample_dirs = sorted(data_path.glob("*/outs/filtered_feature_bc_matrix*"))
    if not sample_dirs:
        # Try H5 files directly
        sample_dirs = sorted(data_path.glob("**/filtered_feature_bc_matrix.h5"))
    if not sample_dirs:
        print(f"ERROR: No Cell Ranger outputs found in {data_path}")
        print("Expected: <sample>/outs/filtered_feature_bc_matrix.h5 or directory")
        sys.exit(1)

    adatas = []
    for gex_path in sample_dirs:
        sample_id = gex_path.parent.parent.name if "outs" in str(gex_path) else gex_path.stem
        print(f"  Loading {sample_id}...")

        vdj_path = None
        if vdj_dir:
            vdj_candidate = Path(vdj_dir) / sample_id / "outs" / "filtered_contig_annotations.csv"
            if vdj_candidate.exists():
                vdj_path = vdj_candidate.parent

        adata = load_cellranger_sample(
            gex_path=gex_path,
            vdj_path=vdj_path,
            clinical_csv=clinical_path,
            sample_id=sample_id,
        )
        adatas.append(adata)
        print(f"    {adata.n_obs} cells, {adata.n_vars} genes")

    print(f"\n  Loaded {len(adatas)} samples")

    # Step 2: QC
    print("\n[Step 2/5] Running quality control...")
    from pipeline.qc.qc_filters import apply_cell_qc, apply_sample_qc, run_doublet_detection

    qc_adatas = []
    for adata in adatas:
        sid = adata.obs["sample_id"].iloc[0]
        adata = apply_cell_qc(adata)
        adata = run_doublet_detection(adata)
        result = apply_sample_qc(adata)
        if result is None:
            print(f"  WARNING: {sid} failed sample QC (< 200 cells), skipping")
            continue
        qc_adatas.append(result)
        print(f"  {sid}: {result.n_obs} cells after QC")

    if not qc_adatas:
        print("ERROR: No samples passed QC")
        sys.exit(1)

    # Step 3: Integration
    print("\n[Step 3/5] Integrating samples...")
    from pipeline.integration.integrate import integrate_samples

    combined = integrate_samples(qc_adatas)
    print(f"  Integrated: {combined.n_obs} cells, {combined.n_vars} genes")

    # Step 4: Annotation
    print("\n[Step 4/5] Annotating cell types...")
    from pipeline.annotation.annotate import annotate_cell_types, annotate_cd8_subsets

    combined = annotate_cell_types(combined)
    combined = annotate_cd8_subsets(combined)

    ct_counts = combined.obs["cell_type"].value_counts()
    print("  Cell types:")
    for ct, count in ct_counts.items():
        print(f"    {ct}: {count}")

    # Step 5: TCR clonotype calling
    print("\n[Step 5/5] Calling clonotypes...")
    from pipeline.tcr_assembly.clonotype_calling import call_clonotypes

    combined = call_clonotypes(combined)
    n_expanded = combined.obs["is_expanded"].sum() if "is_expanded" in combined.obs.columns else 0
    print(f"  Expanded clonotypes found: {n_expanded}")

    # Save processed data
    output_path = Path("data/processed/integrated.h5ad")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_h5ad(output_path)
    print(f"\n  Processed data saved to: {output_path}")

    # Training
    if app in ("all", "app2"):
        print("\n" + "-" * 60)
        print("  Training App 2: Clonotype Expansion Detector")
        print("-" * 60)
        from models.training.trainer_app2 import run_training as train_app2
        train_app2(combined, ae_epochs=min(n_epochs, 50), val_fraction=0.2)

    if app in ("all", "app1"):
        print("\n" + "-" * 60)
        print("  Training App 1: Rejection Classifier")
        print("-" * 60)
        from models.training.trainer_app1 import run_training as train_app1
        train_app1(combined, n_epochs=n_epochs, val_fraction=0.2, patience=15)

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="AlloScan end-to-end pipeline")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic fixture data")
    parser.add_argument("--data-dir", type=str, help="Path to Cell Ranger output directories")
    parser.add_argument("--clinical", type=str, help="Path to clinical metadata CSV")
    parser.add_argument("--vdj-dir", type=str, help="Path to V(D)J output directories")
    parser.add_argument("--app", choices=["all", "app1", "app2"], default="all", help="Which app to train")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    args = parser.parse_args()

    if args.synthetic:
        run_synthetic(app=args.app, n_epochs=args.epochs)
    elif args.data_dir and args.clinical:
        run_real_data(
            data_dir=args.data_dir,
            clinical_csv=args.clinical,
            vdj_dir=args.vdj_dir,
            app=args.app,
            n_epochs=args.epochs,
        )
    else:
        print("Usage:")
        print("  python scripts/run_pipeline.py --synthetic")
        print("  python scripts/run_pipeline.py --data-dir /path/to/data --clinical /path/to/clinical.csv")
        sys.exit(1)


if __name__ == "__main__":
    main()
