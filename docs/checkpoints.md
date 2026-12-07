# Checkpoints

Q1 experiment checkpoints are written to `outputs/q1_scalebfm_supermimic/<run_id>/checkpoints/`.
Use the corresponding run's `config.yaml` and `metadata.json` to identify the recipe, seed, and source data.

## Upstream G1 SuperMimic-M

The upstream release files are at `artifacts/exports/supermimic_m/`. Fetch the Git LFS entries for the PyTorch model and mask table when using this release. The ONNX file is in Git.

## Q1

Add entries here when a training checkpoint is selected after evaluation. Smoke checkpoints serve as integration checks.
