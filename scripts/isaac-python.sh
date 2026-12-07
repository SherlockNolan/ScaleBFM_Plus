#!/usr/bin/env bash
# Expose the official Isaac Sim 5.1 standalone runtime to the uv environment.
set -e
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ISAAC_SIM_PATH:?Set ISAAC_SIM_PATH to the extracted Isaac Sim 5.1.0 directory}"
: "${ISAACLAB_PATH:?Set ISAACLAB_PATH to the IsaacLab checkout pinned in uv.lock}"
source "$ISAAC_SIM_PATH/setup_python_env.sh"
for component in isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks; do
    export PYTHONPATH="$ISAACLAB_PATH/source/$component:$PYTHONPATH"
done
export ISAAC_PATH="$ISAAC_SIM_PATH"
export CARB_APP_PATH="$ISAAC_SIM_PATH/kit"
export EXP_PATH="$ISAAC_SIM_PATH/apps"
exec "$root/.venv/bin/python" "$@"
