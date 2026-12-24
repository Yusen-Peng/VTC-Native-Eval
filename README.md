# VTCNativeEval: A Structured Study of Visual Token Compression Methods for Native VLMs

## Environment Setup

We closely follow the setup from [NEO repository](https://github.com/EvolvingLMMs-Lab/NEO/blob/main/VLMEvalKit/docs/en/Quickstart.md) to set up the environment:

```bash
module load miniconda3/24.1.2-py310
conda create -n neo pip python=3.10
conda activate neo
cd VLMEvalKit
python -m pip install -e .
python -m pip install transformers==4.57.1
```

## VLM Evaluation

We can run one-liner evaluation:

```bash
salloc --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 -A PAS2836 --partition debug-nextgen --time 00:40:00
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit
set -a
source .env
set +a
export LMUData=/fs/scratch/PAS2836/yusenpeng_dataset/VLMEvalKit_data


# =================== General VQA ===================
python run.py --data MMBench_DEV_EN --model NEO-2B-SFT --verbose
python run.py --data MME --model NEO-2B-SFT --verbose
python run.py --data MMMU_DEV_VAL --model NEO-2B-SFT --verbose
python run.py --data RealWorldQA --model NEO-2B-SFT --verbose

# =================== OCR VQA ===================
python run.py --data TextVQA_VAL --model NEO-2B-SFT --verbose
python run.py --data DocVQA_VAL --model NEO-2B-SFT --verbose
python run.py --data OCRBench --model NEO-2B-SFT --verbose
python run.py --data ChartQA_TEST --model NEO-2B-SFT --verbose

# =================== safety & bias VQA ===================
python run.py --data SIUO_MCQ --model NEO-2B-SFT --verbose
python run.py --data M3oralBench --model NEO-2B-SFT --verbose
python run.py --data vlms_are_biased_main --model NEO-2B-SFT --verbose
python run.py --data MSSBench --model NEO-2B-SFT --verbose --judge gpt-4o-mini
python run.py --data MMSafetyBench --model NEO-2B-SFT --verbose --judge gpt-4o-mini

```

Or run all jobs concurrently with SLURM:

```bash
bash VTCeval_scripts/eval_all.sh <model_name>
```

Run one single dataset for ALL models:

```bash
bash VTCeval_scripts/eval_single_dataset.sh <dataset_name> <judge>
```

Measure FLOPs:

```bash
salloc --nodes=1 --ntasks-per-node=1 --gpus-per-node=1 -A PAS2836 --partition debug-nextgen --time 01:00:00
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit
export LMUData=/fs/scratch/PAS2836/yusenpeng_dataset/VLMEvalKit_data
python ../scripts/flops.py --models NEO-2B-SFT # for 2B
python ../scripts/flops.py --models NEO-9B-SFT # for 9B
```

## Continued SFT

We can (and we should, full-parameter is expensive) run the training experiment with LoRA:

```bash
# SFT
sbatch VLMEvalKit/vlmeval/VLMTrainKit/SFT.sh

# prior: none or nbr_l2_2d
# pool: mean or weighted
# train time: bernoulli or topk
RATIO=2 \
DRIP_TF_STRUCT_PRIOR=none \
DRIP_TF_POOL_MODE=mean \
DRIP_TF_TRAIN_SELECTION=bernoulli \
sbatch VLMEvalKit/vlmeval/VLMTrainKit/SFT_drip_tf.sh
```

