#!/bin/bash
# Start the RoboSky X-Trainer Task 1 cell on ONE GPU of a (possibly shared) workstation.
#
#   bash scripts/run_xtrainer_cell.sh [gpu] [port] [seed]
#
# Safe defaults for shared machines: refuses to start when the GPU has less than
# MIN_FREE_MB free, keeps rendering and physics on that single GPU, runs at nice 10 on a
# few pinned cores, volunteers itself first to the OOM killer, and a watchdog kills the
# simulation if the GPU's free memory drops below MIN_RUN_FREE_MB while it runs (another
# user's job growing), so the other job never runs out of memory because of us.
#
# Environment:
#   XTRAINER_SIM_ROOT  directory with miniforge/, env/ and src/x-trainer  ($HOME/xtrainer_sim)
#   MIN_FREE_MB        required free GPU memory in MiB                     (12000)
#   CPUS               cores for taskset                                   (20-25)
#   EXTRA              extra arguments for xtrainer_cell_server.py         ("")
#   DEVICE             physics device: cpu or cuda:<gpu>                   (cuda:<gpu>)
#                      cpu keeps only camera rendering on the GPU (one robot simulates fast on CPU)
set -u
GPU=${1:-3}
PORT=${2:-8780}
SEED=${3:-0}
B=${XTRAINER_SIM_ROOT:-$HOME/xtrainer_sim}
MIN_FREE_MB=${MIN_FREE_MB:-12000}
CPUS=${CPUS:-20-25}
REPO=$(cd "$(dirname "$0")/.." && pwd)

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
if [ -z "$free" ]; then echo "cannot query GPU $GPU"; exit 3; fi
if [ "$free" -lt "$MIN_FREE_MB" ]; then
  echo "GPU $GPU has only ${free} MiB free (< ${MIN_FREE_MB}); not starting."; exit 3
fi
if [ ! -f "$B/.eula_accepted_by_user" ]; then
  echo "NVIDIA Omniverse / Isaac Sim EULA not accepted on this machine; not starting."; exit 2
fi
# shellcheck disable=SC1091
source "$B/miniforge/etc/profile.d/conda.sh" && conda activate "$B/env" || exit 1
mkdir -p "$B/home" "$B/cache/tmp"
export HOME=$B/home XDG_CACHE_HOME=$B/home/.cache TMPDIR=$B/cache/tmp PYTHONUNBUFFERED=1
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
cd "$B/src/x-trainer" || exit 1
echo "$(date '+%F %T') robosky cell: gpu=$GPU (free ${free} MiB) port=$PORT seed=$SEED cpus=$CPUS"
KIT="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/activeGpu=$GPU --/physics/cudaDevice=$GPU"
if [ -n "${ENTRY:-}" ]; then  # another Isaac script with the same safety settings, e.g. scripts/diag_xtrainer_ik.py
  SCRIPT=("$REPO/$ENTRY")
else
  SCRIPT=("$REPO/backend/xtrainer_cell_server.py" --port "$PORT" --seed "$SEED")
fi
# shellcheck disable=SC2086
DEV=${DEVICE:-cuda:$GPU}
echo "physics device: $DEV, rendering GPU: $GPU"
nice -n 10 taskset -c "$CPUS" python "${SCRIPT[@]}" --headless --enable_cameras --device="$DEV" --kit_args="$KIT" ${EXTRA:-} &
PID=$!
trap 'kill -9 $PID 2>/dev/null' INT TERM
# Watchdog: if other jobs on this GPU need memory while we run, step aside at once.
MIN_RUN_FREE_MB=${MIN_RUN_FREE_MB:-2500}
while kill -0 "$PID" 2>/dev/null; do
  sleep 15
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
  if [ -n "$f" ] && [ "$f" -lt "$MIN_RUN_FREE_MB" ]; then
    echo "$(date '+%F %T') watchdog: GPU $GPU free memory ${f} MiB < ${MIN_RUN_FREE_MB}; stopping our simulation to make room"
    kill -9 "$PID" 2>/dev/null
  fi
done
wait "$PID"
