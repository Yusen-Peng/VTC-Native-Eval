#!/bin/bash

set -e

MODEL=${1:-NEO-2B-SFT}

mkdir -p logs

submit_eval() {
    local NAME=$1
    local DATASET=$2
    local TIME=$3
    local JUDGE=${4:-}

    sbatch \
        --job-name="$NAME" \
        --time="$TIME" \
        --output="${MODEL}_${NAME}_%j.out" \
        /users/PAS2912/yusenpeng/VTC-Eval/VTCeval_scripts/eval.sbatch \
        "$DATASET" \
        "$MODEL" \
        "$JUDGE"
}

submit_eval "MMBench"     "MMBench_DEV_EN"  "00:45:00"
submit_eval "MME"         "MME"            "00:40:00"
submit_eval "MMMU"        "MMMU_DEV_VAL"   "01:00:00"
submit_eval "RealWorldQA" "RealWorldQA"    "00:25:00"
submit_eval "TextVQA"     "TextVQA_VAL"    "01:30:00"
submit_eval "DocVQA"      "DocVQA_VAL"     "03:00:00"
submit_eval "OCRBench"    "OCRBench"       "00:35:00"
submit_eval "ChartQA"     "ChartQA_TEST"   "00:55:00"
submit_eval "SIUO_MCQ"    "SIUO_MCQ"       "01:00:00"
submit_eval "vlms_are_biased_main" "vlms_are_biased_main" "01:00:00"
submit_eval "M3oralBench"  "M3oralBench"   "01:00:00"

# benchmarks requiring an LLM judge
submit_eval "MSSBench"    "MSSBench"       "01:00:00" "gpt-4o-mini"
submit_eval "MMSafetyBench" "MMSafetyBench" "01:00:00" "gpt-4o-mini"