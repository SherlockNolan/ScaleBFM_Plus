"""Resolve experiment configuration and capture the provenance of one run."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tarfile

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    with path.open() as file:
        return yaml.safe_load(file)


def utc_now():
    return datetime.now(timezone.utc)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def describe_path(path):
    metadata = {"path": str(path.resolve())}
    if path.is_dir():
        manifest = next((path / name for name in ("index.json", "manifest.json")
                         if (path / name).is_file()), None)
        if manifest:
            metadata["manifest"] = manifest.name
            metadata["sha256"] = sha256(manifest)
    elif path.is_file():
        metadata["sha256"] = sha256(path)
    return metadata


def command_output(*command):
    try:
        return subprocess.check_output(command, cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def preserve_git_state(run_dir):
    commit = command_output("git", "rev-parse", "HEAD")
    status = command_output("git", "status", "--porcelain")
    if status:
        with (run_dir / "git.patch").open("wb") as output:
            subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=ROOT, stdout=output, check=True)
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT
        ).decode().split("\0")
        if any(untracked):
            with tarfile.open(run_dir / "untracked.tar.gz", "w:gz") as archive:
                for name in untracked:
                    if name:
                        archive.add(ROOT / name, arcname=name, recursive=False)
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def package_versions():
    packages = {}
    for name in ("torch", "isaaclab", "gymnasium", "mujoco", "tensorboard"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def launch(command, run_dir, metadata, environment):
    metadata_path = run_dir / "metadata.json"
    save_json(metadata_path, metadata)
    (run_dir / "logs").mkdir()
    metadata["status"] = "failed"
    stop_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    try:
        with (run_dir / "logs" / "train.log").open("wb") as log:
            with subprocess.Popen(
                command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as process:
                def forward(signum, _frame):
                    if process.poll() is None:
                        os.killpg(process.pid, signum)

                handlers = {sig: signal.signal(sig, forward) for sig in stop_signals}
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        sys.stdout.buffer.write(line)
                        sys.stdout.buffer.flush()
                    result = process.wait()
                finally:
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)
        metadata["return_code"] = result
        if result == 0:
            metadata["status"] = "succeeded"
        elif any(result in (-sig, 128 + sig) for sig in stop_signals):
            metadata["status"] = "interrupted"
        return result if result >= 0 else 128 - result
    finally:
        metadata["ended_at"] = utc_now().isoformat()
        save_json(metadata_path, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--motion-path", type=Path)
    parser.add_argument("--validation-path", type=Path)
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*", metavar="HYDRA_OVERRIDE")
    args = parser.parse_args()
    config = args.config.resolve()
    if config.parent.name != "configs" or config.parents[2].name != "experiments":
        parser.error("--config must be in experiments/<experiment>/configs/")
    experiment = config.parents[1].name
    if experiment.startswith("_"):
        parser.error("experiment names cannot start with an underscore")
    recipe = load_config(config)
    robot = load_config(ROOT / recipe["robot"])
    env = load_config(ROOT / recipe["environment"])
    algorithm = load_config(ROOT / recipe["algorithm"])
    num_envs = args.num_envs if args.num_envs is not None else recipe.get("num_envs", env["num_envs"])
    max_iterations = args.max_iterations if args.max_iterations is not None else recipe.get(
        "max_iterations", algorithm["max_iterations"]
    )
    seed = args.seed if args.seed is not None else recipe["seed"]
    if num_envs < 1 or max_iterations < 1 or seed < 0:
        parser.error("expected positive environment and update counts and a nonnegative seed")
    motion = args.motion_path or ROOT / recipe["motion_path"]
    validation = args.validation_path or (ROOT / recipe["validation_path"] if "validation_path" in recipe else None)
    for path in filter(None, (motion, validation, args.checkpoint_file)):
        if not path.exists():
            parser.error(f"input does not exist: {path}")
    overrides = env.get("overrides", {}) | algorithm.get("overrides", {}) | recipe.get("overrides", {})
    check_mode = recipe.get("check", False)
    now = utc_now()
    name = "smoke" if check_mode else f"seed{seed}"
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + f"_{name}_" + secrets.token_hex(4)
    run_dir = args.output_root.resolve() / ("_checks" if check_mode else experiment) / run_id
    command = [
        sys.executable, "-u", str(ROOT / "scripts" / "pretrain" / "rsl_rl" / "train.py"),
        "--task", robot["task"], "--num_envs", str(num_envs), "--seed", str(seed),
        "--max_iterations", str(max_iterations), "--device", args.device,
        "--motion_file", str(motion.resolve()), "--logger", "tensorboard", "--run-dir", str(run_dir),
    ]
    if env["headless"]:
        command.append("--headless")
    if validation:
        command.extend(("--test_motion_file", str(validation.resolve())))
    if args.checkpoint_file:
        command.extend(("--checkpoint-file", str(args.checkpoint_file.resolve())))
    command.extend(f"{key}={json.dumps(value)}" for key, value in overrides.items())
    command.extend(args.overrides)
    command.append(f"hydra.run.dir={json.dumps(str(run_dir / 'logs' / 'hydra'))}")
    print(f"Run directory: {run_dir}", flush=True)
    if args.dry_run:
        print(json.dumps(command, indent=2))
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    runtime = os.environ.get("ISAAC_SIM_PATH")
    isaac_version = Path(runtime, "VERSION").read_text().strip() if runtime and Path(runtime, "VERSION").is_file() else None
    metadata = {
        "run_id": run_id,
        "experiment_name": experiment,
        "config_variant": str(config),
        "operation": "train",
        "check": check_mode,
        "seed": seed,
        "started_at": now.isoformat(),
        "status": "running",
        "git": preserve_git_state(run_dir),
        "argv": command,
        "output_dir": str(run_dir),
        "python": sys.version,
        "versions": package_versions() | {
            "isaac_sim": isaac_version,
            "isaaclab_commit": command_output("git", "-C", os.environ["ISAACLAB_PATH"], "rev-parse", "HEAD")
            if "ISAACLAB_PATH" in os.environ else None,
        },
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi": command_output("nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv,noheader"),
        "datasets": {"train": describe_path(motion), "validation": describe_path(validation) if validation else None},
        "assets": [describe_path(ROOT / path) for path in robot["assets"]],
        "checkpoint": describe_path(args.checkpoint_file) if args.checkpoint_file else None,
    }
    if args.checkpoint_file:
        parent = args.checkpoint_file.resolve().parent
        run = parent.parent if parent.name == "checkpoints" else parent
        metadata["checkpoint"]["source_run"] = str(run)
    with (run_dir / "config.yaml").open("w") as file:
        yaml.safe_dump({"recipe": recipe, "launcher_argv": command}, file, sort_keys=False)
    environment = os.environ.copy()
    environment["HYDRA_FULL_ERROR"] = "1"
    environment.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "scratch" / "torchinductor"))
    sys.exit(launch(command, run_dir, metadata, environment))
