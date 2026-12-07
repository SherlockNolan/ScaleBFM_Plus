# ScaleBFM Plus repository

- Use the root uv project and lockfile. Install `uv sync --locked --extra sim` for simulator training.
- Put shared Python code in `src/`, static robot and motion assets in `assets/`, and reusable configuration in `configs/{robot,environment,algorithm}/`.
- Experiment configuration and rationale belong in `experiments/<name>/`. Use the existing IsaacLab task configuration and Hydra overrides.
- Keep launcher scripts in `scripts/`. ScaleRetarget and ScaleBridge are upstream standalone tools.
- Use `scripts/train.py` for experiment runs. It writes resolved configuration, source provenance, logs and results to `outputs/`. Limit smoke tests to a bounded configuration under `outputs/_checks/`.
- Use `datasets/` symlinks for centrally stored inputs. Keep datasets, runtime, and training outputs out of Git.
- Document user-selected checkpoints in `docs/checkpoints.md`. Record the exact run, update, source, and evaluation.
