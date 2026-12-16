#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=lat_sweep
#SBATCH --partition=debug-nextgen
#SBATCH --time=0:45:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

MODEL=${MODEL:-NEO-2B-SFT}
SCALE=${MODEL#NEO-}
SCALE=${SCALE%-SFT}
PROBE=${PROBE:-0}
OUT=${OUT:-vlmeval/results/latency_sweep_${SCALE}.csv}
EXTRA_ARGS=${EXTRA_ARGS:-}

module reset
module load miniconda3/24.1.2-py310
export SCRATCH=/fs/scratch/PAS2836/$USER
source activate "$SCRATCH/conda/envs/neo"

unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME=$SCRATCH/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LMUData=$SCRATCH/LMUData
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO=${REPO:-$SCRATCH/VTC-Native-Eval}
cd "$REPO/VLMEvalKit"

echo "===== $(date) :: $MODEL (PROBE=$PROBE) ====="
echo "commit: $(git -C "$REPO" rev-parse HEAD)"
nvidia-smi -L

if [ "$PROBE" = "1" ]; then
    python ../scripts/latency_sweep.py --model "$MODEL" --probe --out "$OUT" $EXTRA_ARGS
else
    python ../scripts/latency_sweep.py --model "$MODEL" --out "$OUT" $EXTRA_ARGS
fi

echo "===== $(date) :: $MODEL finished ====="
