#!/usr/bin/env bash
# Default: only the zero/seed1 control. Submit remaining IDs after its audit.
# Fifteen full fits total, at most two concurrently, <=30 GPU-hours.
# A separate 20-update pilot uses --time=00:10:00 and SNAPMMD_EPOCHS=20.
#SBATCH --job-name=latent-init
#SBATCH --partition=gpu
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
ROOT=${SNAPMMD_REPO:-${SLURM_SUBMIT_DIR:-}}
[[ -n "$ROOT" ]] || { echo "Submit from the repository root or set SNAPMMD_REPO." >&2; exit 1; }
ROOT=$(cd "$ROOT" && pwd -P)
PY=${SNAPMMD_PYTHON:-$HOME/venvs/snapmmd-drift-cuda/bin/python}
RUNS=${SNAPMMD_RUNS:-/mnt/ceph/users/$USER/snapmmd-runs}
ID=${SLURM_ARRAY_TASK_ID:?submit as an array}
[[ "$ID" =~ ^([0-9]|1[0-4])$ ]] || { echo "array ID must be 0..14" >&2; exit 1; }
CONDITIONS=(zero equal_05 equal_10 unequal unequal_small)
N_CONDITIONS=${#CONDITIONS[@]}
CONDITION=${CONDITIONS[$((ID % N_CONDITIONS))]}
SEED=$((1 + ID / N_CONDITIONS))
EPOCHS=${SNAPMMD_EPOCHS:-800}
[[ "$EPOCHS" == 800 || "$EPOCHS" == 20 ]] || { echo "GPU launcher allows 20-update pilot or 800-update full fits." >&2; exit 1; }
if [[ "$EPOCHS" == 20 && "$ID" != 0 ]]; then
    echo "The timing pilot is zero/seed1 only (array ID0)." >&2
    exit 1
fi
if [[ "$EPOCHS" == 800 ]]; then STAGE=latent-init-full-gpu; else STAGE=latent-init-pilot-gpu; fi
OUT="$RUNS/$STAGE/${SLURM_ARRAY_JOB_ID:?submit as an array}/${CONDITION}_s${SEED}"
CMD=("$PY" "$ROOT/reproduction/fit/latent_initialization/train.py"
     --condition "$CONDITION" --seed "$SEED" --epochs "$EPOCHS" --device cuda --output "$OUT")
if [[ ${SNAPMMD_DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "$ID" != 0 ]]; then
    CONTROL=${SNAPMMD_CONTROL_DIR:?set SNAPMMD_CONTROL_DIR to the completed zero_s1 run}
    "$PY" - "$ROOT" "$CONTROL" <<'PY'
from pathlib import Path
import sys
import torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path(sys.argv[1]) / 'reproduction/fit/latent_initialization'))
import collect
import train
fit = collect.audit_fit(Path(sys.argv[2]))
assert (fit['condition'], fit['seed'], fit['status']) == ('zero', 1, 'complete'), 'Control incomplete'
assert fit['config']['device'] == 'cuda', 'Control must use the GPU recipe'
for name, digest in fit['config']['source_sha256'].items():
    assert train.sha256(train.REPO / name) == digest, 'Source changed after control: ' + name
old = collect.original_forecast_scores()
forecast = next(r for r in fit['metrics'] if r['protocol'] == 'forecast_first')
ratios = {k: forecast[k] / old[k] for k in ('mmd2', 'w2')}
assert max(ratios.values()) <= 2, 'Control needs inspection before remaining fits: ' + repr(ratios)
print('Control audit passed:', ratios)
PY
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PY" - <<'PY'
import torch, torchsde, numpy, ot
if not torch.cuda.is_available():
    raise RuntimeError('GPU unavailable; refusing CPU fallback')
torch.use_deterministic_algorithms(True)
x = torch.ones(4, 4, device='cuda', requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(), 'torch:', torch.__version__,
      'torchsde:', torchsde.__version__, 'numpy:', numpy.__version__, 'POT:', ot.__version__)
PY
echo "start=$(date -u +%FT%TZ) host=$(hostname) job=${SLURM_JOB_ID} condition=$CONDITION seed=$SEED output=$OUT"
git -C "$ROOT" rev-parse HEAD
git -C "$ROOT" status --short
exec "${CMD[@]}"
