#!/bin/bash

set -e

DATASET="${1:?Usage: bash eval_single_dataset.sh DATASET [JUDGE]}"
JUDGE="${2:-}"
TIME="01:00:00"


# JUDGE=""
# DATASET="vlms_are_biased_main"
# DATASET="SIUO_MCQ"
# DATASET="M3oralBench"

# JUDGE="gpt-4o-mini"
# DATASET="MSSBench"
# DATASET="MMSafetyBench"


# ============================================================
# Model Zoo
# ============================================================

MODELS=(
    "NEO-2B-SFT" # original model
    
    "NEO-2B-SFT-Fixed-2x"
    "NEO-2B-SFT-Fixed-4x"
    "NEO-2B-SFT-Fixed-8x" # fixed pooling

    "NEO-2B-SFT-Random-2x"
    "NEO-2B-SFT-Random-4x"
    "NEO-2B-SFT-Random-8x" # random pooling

    "NEO-2B-SFT-Spatial-4x" 
    "NEO-2B-SFT-Spatial-8x" # spatial pooling

    "NEO-2B-SFT-ToMe-2x"
    "NEO-2B-SFT-ToMe-4x"
    "NEO-2B-SFT-ToMe-8x" # ToMe

    "NEO-2B-SFT-PruneSID-2x"
    "NEO-2B-SFT-PruneSID-4x"
    "NEO-2B-SFT-PruneSID-8x" # PruneSID

    "NEO-2B-SFT-CDPruner-2x"
    "NEO-2B-SFT-CDPruner-4x"
    "NEO-2B-SFT-CDPruner-8x" # CDPruner

    "NEO-2B-SFT-PDrop-layer16-2x"
    "NEO-2B-SFT-PDrop-layer16-4x"
    "NEO-2B-SFT-PDrop-layer16-8x" # PDrop

    "NEO-2B-SFT-FastV-layer2-2x"
    "NEO-2B-SFT-FastV-layer2-4x"
    "NEO-2B-SFT-FastV-layer2-8x" # FastV

    # ========================================================

    # "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-2x-two-tailed"
    # "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-4x-two-tailed"
    # "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-8x-two-tailed" # VLVLM (two-tailed design)

    # "NEO-2B-SFT-Perceiver-2x-LATENCY-ONLY"
    # "NEO-2B-SFT-Perceiver-4x-LATENCY-ONLY"
    # "NEO-2B-SFT-Perceiver-8x-LATENCY-ONLY"


    # "NEO-2B-SFT-OV-LLaVA-llava66k-Perceiver-2x"
    # "NEO-2B-SFT-OV-LLaVA-llava66k-Perceiver-4x"
    # "NEO-2B-SFT-OV-LLaVA-llava66k-Perceiver-8x" # Perceiver

    #############################################################
    # "NEO-9B-SFT" # original model
    
    # "NEO-9B-SFT-Fixed-2x"
    # "NEO-9B-SFT-Fixed-4x"
    # "NEO-9B-SFT-Fixed-8x" # fixed pooling

    # "NEO-9B-SFT-Random-2x"
    # "NEO-9B-SFT-Random-4x"
    # "NEO-9B-SFT-Random-8x" # random pooling

    # "NEO-9B-SFT-Spatial-4x" 
    # "NEO-9B-SFT-Spatial-8x" # spatial pooling

    # "NEO-9B-SFT-ToMe-2x"
    # "NEO-9B-SFT-ToMe-4x"
    # "NEO-9B-SFT-ToMe-8x" # ToMe

    # "NEO-9B-SFT-PruneSID-2x"
    # "NEO-9B-SFT-PruneSID-4x"
    # "NEO-9B-SFT-PruneSID-8x" # PruneSID

    # "NEO-9B-SFT-CDPruner-2x"
    # "NEO-9B-SFT-CDPruner-4x"
    # "NEO-9B-SFT-CDPruner-8x" # CDPruner

    # "NEO-9B-SFT-PDrop-layer16-2x"
    # "NEO-9B-SFT-PDrop-layer16-4x"
    # "NEO-9B-SFT-PDrop-layer16-8x" # PDrop

    # "NEO-9B-SFT-FastV-layer2-2x"
    # "NEO-9B-SFT-FastV-layer2-4x"
    # "NEO-9B-SFT-FastV-layer2-8x" # FastV




    # ============================================================
    # NEO-OV 2B
    # ============================================================

    # "NEO-OV-2B-SFT"
    "NEO-OV-2B-SFT-ToMe-2x-0.25"
    "NEO-OV-2B-SFT-ToMe-4x-0.25"
    "NEO-OV-2B-SFT-ToMe-8x-0.25"

    "NEO-OV-2B-SFT-PruneSID-2x"
    "NEO-OV-2B-SFT-PruneSID-4x"
    "NEO-OV-2B-SFT-PruneSID-8x"

    "NEO-OV-2B-SFT-CDPruner-2x"
    "NEO-OV-2B-SFT-CDPruner-4x"
    "NEO-OV-2B-SFT-CDPruner-8x"

    "NEO-OV-2B-SFT-FastV-layer2-2x"
    "NEO-OV-2B-SFT-FastV-layer2-4x"
    "NEO-OV-2B-SFT-FastV-layer2-8x"


    # ============================================================
    # NEO-OV 9B
    # ============================================================
    # "NEO-OV-9B-SFT"
    "NEO-OV-9B-SFT-ToMe-2x-0.25"
    "NEO-OV-9B-SFT-ToMe-4x-0.25"
    "NEO-OV-9B-SFT-ToMe-8x-0.25"

    "NEO-OV-9B-SFT-PruneSID-2x"
    "NEO-OV-9B-SFT-PruneSID-4x"
    "NEO-OV-9B-SFT-PruneSID-8x"

    "NEO-OV-9B-SFT-CDPruner-2x"
    "NEO-OV-9B-SFT-CDPruner-4x"
    "NEO-OV-9B-SFT-CDPruner-8x"

    "NEO-OV-9B-SFT-FastV-layer2-2x"
    "NEO-OV-9B-SFT-FastV-layer2-4x"
    "NEO-OV-9B-SFT-FastV-layer2-8x"
)

mkdir -p logs

# ============================================================
# Submit evaluation jobs
# ============================================================

submit_eval() {
    local MODEL=$1

    sbatch \
        --job-name="${DATASET}_${MODEL}" \
        --time="$TIME" \
        --output="logs/${MODEL}_${DATASET}_%j.out" \
        /users/PAS2912/yusenpeng/VTC-Eval/VTCeval_scripts/eval.sbatch \
        "$DATASET" \
        "$MODEL" \
        "$JUDGE"
}

for MODEL in "${MODELS[@]}"; do
    echo "Submitting ${DATASET} evaluation for ${MODEL}..."
    submit_eval "$MODEL"
done

echo "All ${DATASET} jobs submitted!"
