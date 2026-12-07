# Q1 ScaleBFM with SuperMimic

The Q1 tracker uses the ScaleBFM masked tracking objective and Transformer actor from
Plus. The IsaacLab task is `Q1-BFM-Transformer-Tracking-SuperMimic`. It uses a flat
ground, the 22-joint Q1 articulation, and 14 tracking points. The hand targets use
the Q1 MJCF's fixed markers. The policy outputs joint-position residuals and
uses the eight upstream link masks. The PPO critic in the checkpoint exists for
format compatibility. The training critic is the SuperMimic value MLP.

## Environment

From the repository root on Linux x86_64, use uv 0.11.32 and Python 3.11.

```bash
uv sync --locked --extra sim
export ISAAC_SIM_PATH=/path/to/extracted/isaac-sim-5.1.0
export ISAACLAB_PATH=/path/to/IsaacLab-at-18c7c58d
```

Use the NVIDIA Isaac Sim 5.1.0 Linux x86_64 standalone archive. The wrapper sources
its Python and shared-library paths. Check out
`18c7c58d7a6758b6119401945b881e21c8ec0392` in `ISAACLAB_PATH`. The source checkout
provides extension metadata and Kit experiences missing from the IsaacLab wheel.
Training dependencies in the lockfile include Torch 2.7.0 with CUDA 12.8.

## Motion libraries

Pack the existing 50 Hz GMR-retargeted BONES SEED Q1 train and validation splits.
The tool preserves clip boundaries, validates the source and model identity, and
computes link poses and velocities from the dataset's Q1 MJCF. The loader maps
joint columns to the live articulation order by joint name.

```bash
uv run --no-sync python scripts/prepare_q1_motions.py \
  --source /path/to/q1_supermimic_fsq/packed_train \
  --destination /path/to/q1_scalebfm_plus/packed_train \
  --model assets/robots/q1/q1_contact_v2.xml --verify-source
```

Repeat for `packed_validation`. Point `datasets/q1_scalebfm` to the parent of the
two outputs. `--motion-path` and `--validation-path` can override those paths.
The pack uses six FP32 fields. The single-GPU experiment uses `cpu_mmap` and
transfers only requested reference frames to GPU. The raw task also supports
`gpu` and `hybrid`. Keep CUDA graph replay disabled when using a host-backed
motion library.

## Training

The default variant starts with random weights, 4,096 environments, and seed 42.
It collects 64 vectorized simulator steps, then uses 300 world-model-only
updates followed by 9,700 joint world-model and policy updates. The planned
budget is 10,000 total runner updates, equivalent to about
102.7M real environment transitions before held-out evaluation. UTD is 0.4.
The policy uses a 32-step imagined horizon, with 2,048 rollout starts per
update, processed in microbatches of 256. The replay buffer keeps 1,000
vector steps, and the world model fits ten batches of 2,048 eight-step windows
per update.

The upstream task/runner classes provide simulator and algorithm defaults.
The shared YAMLs select the task, single-GPU overrides, and dimensions of the
run. The experiment YAML selects those files and the data. CLI overrides
take precedence. `--max-iterations` specifies the total update number,
including earlier updates when a checkpoint is supplied. Use
`--checkpoint-file /absolute/path/model_N.pt` for a resume.

After the training recipe is approved, start it from the repository root on Mole.

```bash
export ISAAC_SIM_PATH=/data/zhangyu/runtime/scalebfm-plus/isaac-sim-5.1.0
export ISAACLAB_PATH=/data/zhangyu/runtime/scalebfm-plus/uv-cache/git-v0/checkouts/8893ae68ea014c6b/18c7c58d
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OMNI_KIT_ACCEPT_EULA=YES \
  scripts/isaac-python.sh scripts/train.py \
  --config experiments/q1_scalebfm_supermimic/configs/default.yaml
```

The `preflight.yaml` variant checks the full datasets, 4,096 environments
and training batch sizes in two eager updates. It limits the final evaluation
to 8 frames per clip and writes under `outputs/_checks/`. The default run
uses Torch compilation.

A smoke variant caps execution at two updates with one WM-only update and one
joint update. Supply a small training and validation pack.

```bash
OMNI_KIT_ACCEPT_EULA=YES scripts/isaac-python.sh scripts/train.py \
  --config experiments/q1_scalebfm_supermimic/configs/smoke.yaml \
  --motion-path /path/to/smoke_train --validation-path /path/to/smoke_validation
```

## Outputs

Runs write resolved configuration, metadata, logs, metrics, TensorBoard
events, and checkpoints to `outputs/q1_scalebfm_supermimic/<run_id>/`. Smoke runs
write to `outputs/_checks/`. Checkpoints and held-out evaluation are scheduled
every 1,000 updates and at the end of training.

```bash
uv run --no-sync tensorboard --logdir outputs/q1_scalebfm_supermimic \
  --host 127.0.0.1 --port 6006
```

See [the metric definitions](../../docs/tensorboard.md).
