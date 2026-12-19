#!/bin/bash
#SBATCH --account=PAS2836
#SBATCH --job-name=NEO_continue_SFT_2B_DRIPTF_2x_weighted_topk_nbr_l2_2d
#SBATCH --output=NEO_continue_SFT_2B_DRIPTF_2x_weighted_topk_nbr_l2_2d.log
#SBATCH --partition=nextgen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=13:00:00
#
# LoRA SFT of NEO-2B with DRIP-Transformer (vtc_method=drip_transformer).
# Follows SFT_vtc.sh: 1 epoch of llava_665k%10 (488 steps), global batch 128,
# LoRA lr 2e-5, explicit --compressor_learning_rate, 4 h resumable segments.
# A segment that finds a finished run (trainer_state.json at output root, when MAX_STEPS is unset) exits 0.
#
# Env:
#   RATIO                (required: 2|4|8)
#   DATASETS             (default: llava_665k%10)
#   COMP_LR              (default: 3e-4)
#   DRIP_TEMP            (default: 0.5)
#   DRIP_TF_DIM          (default: 512)
#   DRIP_TF_LAYERS       (default: 1)
#   DRIP_TF_HEADS        (default: 8)
#   DRIP_TF_MLP_RATIO         (default: 4)
#   DRIP_TF_STRUCT_PRIOR      (default: none; v2: nbr_l2_2d)
#   DRIP_TF_POOL_MODE         (default: mean; v2: weighted)
#   DRIP_TF_TRAIN_SELECTION   (default: bernoulli; v2: topk)
#   DRIP_TF_STRUCT_SCALE_INIT (default: 1.5)
#   BOUNDARY_LOSS_WEIGHT      (default: 2.0)
#   SUFFIX               (default: "")
#   SAVE_STEPS           (default: 10)
#   MAX_STEPS            (optional, smoke only)
#   REPO                 (default: $SCRATCH/VTC-Native-Eval)
set -euo pipefail

RATIO=${RATIO:?set RATIO=2|4|8}
DATASETS=${DATASETS:-llava_665k%10}
COMP_LR=${COMP_LR:-3e-4}
DRIP_TEMP=${DRIP_TEMP:-0.5}
DRIP_TF_DIM=${DRIP_TF_DIM:-512}
DRIP_TF_LAYERS=${DRIP_TF_LAYERS:-1}
DRIP_TF_HEADS=${DRIP_TF_HEADS:-8}
DRIP_TF_MLP_RATIO=${DRIP_TF_MLP_RATIO:-4}
DRIP_TF_STRUCT_PRIOR=${DRIP_TF_STRUCT_PRIOR:-none}
DRIP_TF_POOL_MODE=${DRIP_TF_POOL_MODE:-mean}
DRIP_TF_TRAIN_SELECTION=${DRIP_TF_TRAIN_SELECTION:-bernoulli}
DRIP_TF_STRUCT_SCALE_INIT=${DRIP_TF_STRUCT_SCALE_INIT:-1.5}
BOUNDARY_LOSS_WEIGHT=${BOUNDARY_LOSS_WEIGHT:-2.0}
SAVE_STEPS=${SAVE_STEPS:-10}

module reset
module load miniconda3/24.1.2-py310
conda activate neo
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
export HF_HOME=/fs/scratch/PAS2836/yusenpeng_cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/users/PAS2912/yusenpeng/VTC-Eval
cd "$REPO/VLMEvalKit/vlmeval/VLMTrainKit"

run_name="NEO_continue_SFT_2B_DRIPTF_2x_weighted_topk_nbr_l2_2d"
# output_dir="$SCRATCH/VTC-Native-Eval-ckpts/output/${run_name}"
output_dir="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/${run_name}"

if [ -z "${MAX_STEPS:-}" ] && [ -f "$output_dir/trainer_state.json" ]; then
    echo "===== $(date) :: ${run_name} already finished ($output_dir/trainer_state.json), nothing to do ====="
    exit 0
fi

NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | grep -c '^GPU')}
batch_size=1
grad_accum_steps=$((128 / NGPU))
mllm="Paranioar/NEO1_0-2B-SFT"

echo "===== $(date) :: ${run_name} on ${NGPU} GPU(s), grad_accum ${grad_accum_steps}, data ${DATASETS} ====="
echo "commit: $(git -C "$REPO" rev-parse HEAD)  dirty: $(git -C "$REPO" status --porcelain | wc -l)"
echo "config: RATIO=${RATIO} COMP_LR=${COMP_LR} DRIP_TEMP=${DRIP_TEMP} DIM=${DRIP_TF_DIM} LAYERS=${DRIP_TF_LAYERS} HEADS=${DRIP_TF_HEADS} MLP_RATIO=${DRIP_TF_MLP_RATIO} STRUCT_PRIOR=${DRIP_TF_STRUCT_PRIOR} POOL=${DRIP_TF_POOL_MODE} TRAIN_SEL=${DRIP_TF_TRAIN_SELECTION} SCALE_INIT=${DRIP_TF_STRUCT_SCALE_INIT} BLW=${BOUNDARY_LOSS_WEIGHT}"
echo "resume from: $(ls -d "$output_dir"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"

args=(
    --model_name_or_path "${mllm}"
    --tokenizer_name_or_path "${mllm}"
    --dataset_use "${DATASETS}"
    --data_flatten True
    --bf16 True
    --output_dir "${output_dir}"
    --extra_num_layers 12
    --num_hidden_layers 40
    --num_train_epochs 1
    --per_device_train_batch_size "${batch_size}"
    --per_device_eval_batch_size "${batch_size}"
    --gradient_accumulation_steps "${grad_accum_steps}"
    --max_pixels 4194304
    --min_pixels 1310720
    --eval_strategy "no"
    --save_strategy "steps"
    --save_steps "${SAVE_STEPS}"
    --save_total_limit 10
    --learning_rate 2e-5
    --compressor_learning_rate "${COMP_LR}"
    --weight_decay 0.0
    --warmup_steps 10
    --max_grad_norm 1
    --logging_steps 1
    --max_seq_length 18432
    --model_max_length 18432
    --gradient_checkpointing True
    --dataloader_num_workers 4
    --run_name "${run_name}"
    --report_to none
    --vtc_method "drip_transformer"
    --compression_ratio "$(python -c "print(1 / ${RATIO})")"
    --drip_temperature "${DRIP_TEMP}"
    --drip_tf_dim "${DRIP_TF_DIM}"
    --drip_tf_layers "${DRIP_TF_LAYERS}"
    --drip_tf_heads "${DRIP_TF_HEADS}"
    --drip_tf_mlp_ratio "${DRIP_TF_MLP_RATIO}"
    --drip_tf_struct_prior "${DRIP_TF_STRUCT_PRIOR}"
    --drip_tf_pool_mode "${DRIP_TF_POOL_MODE}"
    --drip_tf_train_selection "${DRIP_TF_TRAIN_SELECTION}"
    --drip_tf_struct_scale_init "${DRIP_TF_STRUCT_SCALE_INIT}"
    --boundary_loss_weight "${BOUNDARY_LOSS_WEIGHT}"
)
[ -n "${MAX_STEPS:-}" ] && args+=(--max_steps "${MAX_STEPS}")

torchrun \
    --nproc_per_node="${NGPU}" \
    --master_addr=127.0.0.1 \
    --master_port="$(shuf -i 20001-29999 -n 1)" \
    ./neo/train/train.py \
    "${args[@]}"
echo "===== $(date) :: ${run_name} segment finished, checkpoints: $(ls -d "$output_dir"/checkpoint-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ') ====="
