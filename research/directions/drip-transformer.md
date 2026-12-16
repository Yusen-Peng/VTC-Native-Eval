---
slug: drip-transformer
title: Does replacing DRIP/VLVLM's per-token MLP boundary predictor with a lightweight
  Transformer improve OCR and close the gap to ToMe on NEO-2B?
project: vtc
type: direction
cluster: ascend
status: paused
wake: on_jobs
budget_gpu_hours: 80
spent_gpu_hours: 69.24
max_jobs_in_flight: 6
jobs: []
jobs_archived:
- 8945058
- 8945059
- 8945060
- 8945061
- 8945273
- 8945705
- 8945706
- 8945707
- 8946234
- 8946235
- 8946236
- 8946237
- 8960541
- 8960542
- 8960543
- 8960544
- 8960545
- 8960699
- 8960700
- 8960701
- 8960702
- 8960703
- 8961274
- 8961808
- 8961809
- 8961810
- 8961811
- 8962492
- 8962493
- 8962494
- 8962495
- 8998976
- 8998977
- 8998978
- 8998979
- 8998980
- 8999290
- 8999291
- 8999292
- 8999293
- 8999316
- 8999538
- 8999317
- 8999539
- 8999318
- 9002723
- 8999319
- 9003265
- 9015884
- 9015885
- 9015888
- 9015886
- 9015887
- 9015889
last_wake: 2026-12-12 12:46
next_id: 16
backend: null
model: null
effort: null
---
# Does replacing DRIP/VLVLM's per-token MLP boundary predictor with a lightweight Transformer improve OCR and close the gap to ToMe on NEO-2B?

Frontmatter fields: `status` active|paused|done. `wake` now|on_jobs (the loop runs this
direction on the next tick when `now`, otherwise only when a listed job finishes).
`jobs` = ids currently in flight; finished ids move to `jobs_archived` (never delete ids,
they feed the GPU-hour accounting). `budget_gpu_hours` is a hard stop. `model`/`effort`/`max_turns`/`timeout_minutes` override the registry defaults for this direction only (null = registry). Optional `max_wakes: N` pauses the direction after N wakes.

## Goal
Determine whether replacing DRIP/VLVLM's per-token MLP boundary predictor (`2048 -> 4096 -> 1`, no cross-token interaction) with a lightweight 2D-RoPE Transformer boundary predictor (with differentiable downsampling so LLM-loss gradients actually train the boundaries) improves NEO-2B OCR and general-VQA accuracy at equal compression ratios and comparable prefill FLOPs/latency, closing or beating the gap to training-free ToMe.

Reference baselines on NEO-2B-SFT (LLaVA@66K continual SFT where applicable, from `context/tab_training_based_2026-11-15.tex`, `sft-4x8x` e010/e011, and `vlmeval/results/flops.csv`):

| method (2B) | ratio | MMBench | MME | MMMU | RWQA | TextVQA | DocVQA | OCRBench | ChartQA | TFLOPs (2048²) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NEO-2B-SFT (uncompressed) | 1x | 76.20 | 1565.7 | 48.33 | 62.74 | 73.94 | 89.86 | 77.0 | 81.00 | 13.56 | 567.8 |
| ToMe (training-free) | 2x | 74.57 | 1551.2 | 48.67 | 62.22 | 66.35 | 86.13 | 45.0 | 80.24 | 5.82 | 222.5 |
| DRIP MLP (naive top-k, 2x) | 2x | 68.72 | 1506.8 | 45.55 | 53.07 | 32.88 | 46.52 | 18.5 | 38.08 | 5.85 | 221.3 |
| DRIP MLP (two-tailed 5:5) | 2x | 75.08 | 1538.0 | 47.22 | 59.34 | 58.94 | 80.04 | 40.6 | 68.12 | 5.85 | 221.3 |
| ToMe (training-free) | 4x | 69.67 | 1427.5 | 46.56 | 56.99 | 47.91 | 67.01 | 16.6 | 73.24 | 2.72 | 118.6 |
| DRIP MLP (two-tailed 5:5) | 4x | 68.47 | 1444.6 | 44.67 | 54.51 | 40.28 | 55.96 | 11.6 | 44.08 | 2.74 | 116.2 |
| Random + SFT | 4x | 67.78 | 1428.1 | 46.44 | 53.33 | 18.01 | 17.28 | 5.6 | 21.32 | 2.70 | 115.6 |
| ToMe (training-free) | 8x | 57.99 | 1151.1 | 43.78 | 51.37 | 29.90 | 38.48 | 6.8 | 48.56 | 1.36 | 118.3 |
| DRIP MLP (two-tailed 5:5) | 8x | 59.97 | 1265.8 | 43.33 | 49.93 | 22.48 | 28.66 | 5.2 | 23.72 | 1.38 | 115.8 |

Settled when:
1. Primary discriminator at **4x** (where MLP-DRIP trails ToMe by 11.1 DocVQA and 29.2 ChartQA): Transformer-DRIP is trained on the identical LLaVA@66K recipe, evaluated on the gate (MMBench + DocVQA) under both naive top-k and two-tailed 5:5 selection, and either beats MLP-DRIP 4x cleanly (**DocVQA >= 60.0**, i.e., >= +4.0 over 55.96, with MMBench >= 68.5 and total 2048² prefill overhead <= +0.10 TFLOPs / <= +15 ms over MLP-DRIP) or is shown not to beat MLP-DRIP after one diagnostic follow-up.
2. If 4x beats MLP-DRIP cleanly: full 8-benchmark rows + TFLOPs/latency at 4x, 2x, and 8x to place Transformer-DRIP directly on the `tab:training-based` and FLOPs/latency Pareto plots against MLP-DRIP and ToMe.

## Theory
In encoder-based VLMs (e.g. LLaVA with CLIP ViT), visual tokens entering DRIP have already passed through 24 ViT self-attention layers, so each token already encodes neighborhood context. In NEO (encoder-free, `VTC-Native-Eval.tex` RQ1/RQ3, `modeling_neo_vit.py`), tokens enter the compressor directly after `patch_embedding` (16x16 Conv2d + GELU), 2D RoPE, and `dense_embedding` (2x2 Conv2d stride 2) — **zero cross-token mixing**.

Existing MLP-DRIP (`compressors/drip_modules/BP.py`) has two structural weaknesses in this setting:
1. **Zero spatial/cross-token context:** `BoundaryPredictor` is `Linear(2048, 4096) -> GELU -> Linear(4096, 1)` applied independently to every patch. It cannot compare adjacent patches to detect redundancy, text-line boundaries, or allocate the token budget across dense vs. blank regions of a page. By contrast, ToMe computes pairwise token similarity and beats MLP-DRIP on OCR at every ratio (DocVQA +6.1 / +11.1 / +9.8; ChartQA +12.1 / +29.2 / +24.8 at 2x / 4x / 8x).
2. **Broken LM-loss gradient flow in stock `BP.py` (critical code finding):** `BP.py:13` casts `boundaries = boundaries.to(dtype=torch.long).clone()` inside `downsample()` and uses integer `==` for segment membership. That **completely detaches the LLM cross-entropy loss from `boundary_predictor`**: the MLP only ever received gradient from `calc_loss(soft_boundaries)` (the Binomial count prior), explaining why MLP-DRIP was insensitive to LR/temperature and needed the two-tailed 5:5 heuristic to rescue OCR (46.5 -> 80.0 DocVQA at 2x). Note that `compressors/drip_modules/BP_alternative.py` already provides `diff_downsample()` using a piecewise-linear box kernel (`box(diff + 1) - box(diff)`) so gradients from the LLM loss propagate through `hard_boundaries` (STE) into the boundary predictor.
3. **Hidden optimizer bug in `trainer.py`:** `LoRATrainer` defines `create_optimizer` twice (lines 33 and 162); line 162 shadows line 33, so `DRIP_LR = 1e-3` is dead code and only `--compressor_learning_rate` sets a distinct compressor LR.

Replacing the per-token MLP with a **bottlenecked 2D-RoPE Transformer boundary predictor** (e.g., `Linear(D_llm, d_bp)` -> 1–2 Pre-Norm self-attention + FFN blocks with 2D RoPE on `(h, w)` -> `LayerNorm` -> `Linear(d_bp, 1)`) paired with **differentiable downsampling** (`diff_downsample`) lets the predictor compare neighboring and global visual patches and receive direct task-loss gradients from NEO-2B. At `d_bp = 512` (8 heads x 64, FFN 2048, 1 layer), it has ~4.2M params and ~0.035 TFLOPs on 4096 tokens — comparable to or cheaper than MLP-DRIP (8.39M params, ~0.052 vision TFLOPs delta).

**Strongest counter-arguments:**
1. **488 steps of LoRA SFT on LLaVA@66K may be too short** (and too general-VQA-heavy, light on DocVQA/OCR) to train a from-scratch Transformer boundary predictor through noisy RelaxedBernoulli + `diff_downsample` STE gradients — just as `perceiver-learned` found its cross-attention gate barely moved in 488 steps.
2. **1D raster-order segment averaging (`downsample`) is itself the bottleneck on 2D text/charts:** even with optimal 1D boundary placement, averaging contiguous raster-order patches cannot match ToMe's 2D content-similarity bipartite matching across non-adjacent redundant patches (e.g., whitespace columns or repeated chart backgrounds). If a diagnostic probe shows learned boundaries genuinely track text/edges yet DocVQA still trails ToMe, that directly tests this counter-argument.

## Hypothesis backlog
1. **Implementation, gradient/unit verification, FLOPs/latency probe, and training smoke (Tier 1/2, ~0.5 GPU-h).**
   - Variable changed: new compressor `compressors/drip_transformer.py` (`vtc_method="drip_transformer"`), using a bottlenecked Pre-Norm 2D-RoPE Transformer boundary predictor (`d_bp=512`, `n_layers=1`, `n_heads=8`, `mlp_ratio=4`, fp32 master weights, final logit bias initialized to `logit(compression_ratio)` and final weight small/zero so step-0 boundary rate matches the target ratio) + differentiable downsampling (`diff_downsample` from `BP_alternative.py`, or a verified equivalent; `Binomial(..., validate_args=False)` for `calc_loss`). Support configurable inference selection (`inference_mode="topk" | "two_tailed"`).
   - Verification before any Tier-3 training:
     (a) Unit + gradient test (`scripts/test_drip_transformer.py`, desktop `gpu-run` or `debug-nextgen`): verify shapes on variable `(h, w)` grids, exact output token count = `max(1, int(N * ratio))` at 2x/4x/8x, **strictly non-zero gradient from a dummy/real NEO-2B LM loss alone (with `boundary_loss_weight=0`) to every Transformer layer including `q_proj`/`k_proj`/`v_proj`**, and strict checkpoint save/load (`drip_transformer.bin`).
     (b) Measure 2048x2048 prefill TFLOPs and latency (`scripts/flops.py`, using explicit matmul attention when counting FLOPs so `fvcore` counts attention MACs accurately, and SDPA during training/latency if faster — measure both and document).
     (c) Fresh + resume training smoke on `debug-nextgen` (`DATASETS=llava_665k%1`, `RATIO=4`, `COMP_LR=1e-3`, `MAX_STEPS=10` then resume to step 12), verifying printed optimizer param-group LRs (`2e-5` LoRA, `1e-3` compressor), finite loss < 1.3, non-zero BP gradient norm, decreasing `boundary_loss`, and bit-identical resume.
   - Prediction (confidence 0.80): 1L `d_bp=512` Transformer-DRIP adds <= 0.06 TFLOPs and <= 10 ms over MLP-DRIP on 2048x2048 (total 4x <= 2.80 TFLOPs, <= 126 ms); `diff_downsample` delivers non-zero `d(L_LM)/d(theta_BP)` across all attention/FFN weights; smoke reaches loss < 1.25 by step 5 and resumes cleanly at ~90-100 s/step.

2. **4x main training + naive-vs-two-tailed gate eval + boundary diagnostic probe (primary discriminator, ~17.5 GPU-h).**
   - Variable changed: train 1L `d_bp=512` `drip_transformer` at **4x** on `llava_665k%10` (488 steps, LoRA lr 2e-5, `COMP_LR=1e-3`, `temp=0.1`, `boundary_loss_weight=1.0` matching stock NEO; 4 x 4 h `nextgen` chain).
   - Evaluate the trained checkpoint on the **gate suite** (MMBench_DEV_EN + DocVQA_VAL) under **both** inference modes: (a) `topk` (naive top-k) and (b) `two_tailed` (5:5 split), ~2 x 2.3 = 4.6 GPU-h.
   - Run a cheap diagnostic probe (`debug-nextgen`, ~0.1 GPU-h) on 32 DocVQA + 32 MMBench images: measure boundary probability histogram/entropy, spatial variance vs. patch gradient/ink density, and fraction of boundaries placed on high-detail patches vs. uniform background (compare side-by-side against the trained MLP-DRIP 4x checkpoint from `sft-4x8x`).
   - Prediction (confidence 0.55): Transformer-DRIP 4x reaches **DocVQA 61 +/- 4** and **MMBench 69.5 +/- 2.0** (beating MLP-DRIP 55.96 / 68.47 by ~+5 DocVQA, still ~6 pts below ToMe 67.01 due to 1D raster merging); unlike MLP-DRIP (where naive top-k trailed two-tailed by >30 pts at 2x), **naive top-k matches or beats two-tailed within 3 DocVQA** because the Transformer receives real LM-loss gradients and spatial context.

3. **Conditional branch based on item 2 (~15–20 GPU-h):**
   - **Branch A (if item 2 beats MLP-DRIP 4x cleanly: DocVQA >= 60.0 and MMBench >= 68.5):**
     - Complete the remaining 6 benchmarks at 4x for the winning inference mode (+2.2 GPU-h) so the full 4x row is complete.
     - Run ONE architectural/optimization follow-up at 4x (~15.5 GPU-h): **2-layer `d_bp=512`** Transformer BP (or `COMP_LR=3e-4` if item 2 had unstable/noisy BP grad norms) + gate eval, testing whether extra depth (2-hop 2D context) closes more of the remaining gap to ToMe (67.01 DocVQA). Prediction (confidence 0.50): 2-layer gains +1.5 to +3.5 DocVQA over 1-layer at <= +0.04 TFLOPs / +4 ms.
   - **Branch B (if item 2 scores DocVQA < 60.0 or boundary probs collapse / fail to separate detail from background):**
     - Use the item-2 diagnostic probe and training logs (`boundary_loss`, BP grad norm, LM-vs-prior gradient ratio) to diagnose the cause (e.g., `diff_downsample` gradient magnitude too small vs `boundary_loss`, `COMP_LR` too high/low, `temp=0.1` saturating `RelaxedBernoulli` gradients, or `boundary_loss_weight` drowning the LM gradient).
     - Run ONE targeted 4x fix + gate eval (~15.5 GPU-h) addressing the diagnosed failure mode (e.g., `temp=0.5` + tuned `boundary_loss_weight` or `COMP_LR=3e-4`, or testing an H-Net-style adjacent cosine/attention transition head on top of the Transformer hidden states). Prediction (confidence 0.45): targeted fix raises DocVQA by >= +4 pts over item 2; if it still stays <= 58.0 DocVQA (within 2 pts of MLP-DRIP 55.96), stop and report the negative/parity result with the probe evidence.

4. **Only if 4x beats MLP-DRIP cleanly (DocVQA >= 60.0 at 4x): 2x and 8x full rows (~35 GPU-h).**
   - Train the winning Transformer-DRIP config (from item 2 or 3A) at **2x** and **8x** (2 x ~12.5 GPU-h) and run full 8-benchmark evals on both (2 x ~4.5 GPU-h), using the winning inference mode (`topk` vs `two_tailed`).
   - Prediction (confidence 0.55): at 2x, DocVQA 83 +/- 3 (vs MLP-DRIP 80.04, ToMe 86.13) and MMBench 75.0 +/- 1.0; at 8x, DocVQA 33 +/- 4 (vs MLP-DRIP 28.66, ToMe 38.48) and MMBench 60.5 +/- 2.0. Generate final score-vs-ratio and FLOPs/latency Pareto PNGs.

## Constraints
- **Files the agent may change:**
  - `VLMEvalKit/vlmeval/vlm/neo/local_models/compressors/drip_transformer.py` (new compressor, registered as `"drip_transformer"`)
  - `VLMEvalKit/vlmeval/vlm/neo/local_models/compressors/__init__.py` (import `drip_transformer` so it registers)
  - Minimal, additive hooks guarded strictly by `vtc_method == "drip_transformer"` (leaving `"drip"`, `"perceiver"`, and all existing methods bit-identical) in:
    - `VLMEvalKit/vlmeval/vlm/neo/local_models/modeling_neo_vit.py`
    - `VLMEvalKit/vlmeval/vlm/neo/local_models/modeling_neo_chat.py`
    - `VLMEvalKit/vlmeval/vlm/neo/neo_chat.py`
    - `VLMEvalKit/vlmeval/VLMTrainKit/neo/train/argument.py` (new args with backward-compatible defaults, e.g., `--drip_tf_dim`, `--drip_tf_layers`, `--drip_tf_heads`, `--drip_tf_inference_mode`, `--boundary_loss_weight`)
    - `VLMEvalKit/vlmeval/VLMTrainKit/neo/train/build.py` (fp32 master weights + `reset_parameters()` for `drip_transformer`)
    - `VLMEvalKit/vlmeval/VLMTrainKit/neo/train/trainer.py` (add `"drip_transformer"` to `TRAINABLE_VTC_METHODS`, log `boundary_loss`, fix `_load_from_checkpoint` for nested `PeftModel` as in `perceiver-learned` `43311d8` so 4 h chain resume works cleanly; do not break existing `drip`/`perceiver` behavior)
    - `VLMEvalKit/vlmeval/VLMTrainKit/neo/train/train.py` (fix `logging.info` -> `logger.info` on the resume branch)
  - `VLMEvalKit/vlmeval/VLMTrainKit/SFT_drip_tf.sh` (new launcher following `sft-4x8x`'s `SFT_vtc.sh`, reading `REPO=${REPO:-$SCRATCH/VTC-Native-Eval}`, 4 h segments, saving every 10 steps, exiting 0 if `trainer_state.json` exists at output root)
  - `scripts/eval_table2.sbatch` (read `REPO=${REPO:-$SCRATCH/VTC-Native-Eval}` and optional `DATASETS` override as in `perceiver-learned`)
  - `VLMEvalKit/vlmeval/config.py` (append new `NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-*` keys in ONE new block at the end of `neo_series`)
  - `scripts/flops.py` (add `"drip_transformer"` row measuring both TFLOPs and latency)
  - `scripts/test_drip_transformer.py` and `scripts/probe_drip_transformer.py` (new unit/grad tests and boundary-map diagnostic probe)
  - `research/` records, `RESULTS.md` (via `research-results`), and figures under `research/experiments/drip-transformer/figures/`
- **Files that may NOT change:**
  - `compressors/drip.py`, `compressors/drip_modules/BP.py`, `compressors/perceiver.py`, `compressors/fixed_pooling.py`, `compressors/tome.py` (keep all existing methods bit-identical)
  - Existing config keys in `config.py`, existing checkpoints under `$SCRATCH/VTC-Native-Eval-ckpts/output/` (read-only), and `VTC-Native-Eval.tex` at the repo root (report new LaTeX table rows in the experiment records; the user pastes them).
- **Fixed protocol (matched to `tab:training-based` 2x/4x/8x rows):**
  - Base model: `Paranioar/NEO1_0-2B-SFT`; dataset: `llava_665k%10` (`/fs/scratch/PAS2836/yusenpeng_dataset/LLaVA_665K`, read-only).
  - LoRA: `r=64, lora_alpha=128, dropout=0.05`, `learning_rate=2e-5`, global batch 128 (`per_device_train_batch_size=1`, `gradient_accumulation_steps=128`, 1 GPU), 1 epoch = 488 steps, warmup 10, `max_grad_norm=1`, `weight_decay=0.0`, `--max_pixels 4194304 --min_pixels 1310720`, `seed=42`.
  - Compressor LR: explicitly passed via `--compressor_learning_rate` (do NOT rely on the shadowed `DRIP_LR` constant in `trainer.py`); log and verify actual optimizer param-group LRs in every run.
  - Checkpoint selection: final (`step 488`, weights at output dir root: `adapter_model.safetensors` + `drip_transformer.bin`), never cherry-picked from an intermediate step.
  - Eval: `scripts/eval_table2.sbatch` with `MODELS="<keys>"`, `HF_HUB_OFFLINE=1`; gate = `MMBench_DEV_EN`, `DocVQA_VAL`; full = all 8 benchmarks (`MMBench_DEV_EN`, `MME`, `MMMU_DEV_VAL`, `RealWorldQA`, `TextVQA_VAL`, `DocVQA_VAL`, `OCRBench`, `ChartQA_TEST`). Metrics via `scripts/summarize_table2.py` conventions (MME perception only, OCRBench / 10, DocVQA ANLS). Do not run 9B or `OCRBench_v2`.
- **Per-experiment ceiling & OSC setup:**
  - Training: 1x A100-40GB (`nextgen`), measured ~88–95 s/step -> ~12.5–13.5 h per 488-step run. Chain **4 x 4 h segments** (`--time=4:00:00`, `--dependency=afterany:<prev>`), saving checkpoints every 10 steps (~15 min). If gating behind a smoke job `$gate`, put `afterok:$gate` on every segment (or submit the chain only after `$gate` succeeds).
  - Eval: gate = ~2.3 GPU-h (MMBench 23 min + DocVQA 114 min); full 8 benchmarks = ~4.5 GPU-h.
  - Smokes/probes/FLOPs: desktop `gpu-run` (Tier 1, NEO-2B bf16 fits in 16 GB) or Ascend `debug-nextgen` (Tier 2, 1 h max, waits seconds).
  - OSC checkout: `/fs/scratch/PAS2836/jacktaylor/wt/vtc/drip-transformer` (env `module load miniconda3/24.1.2-py310; source activate $SCRATCH/conda/envs/neo`, `HF_HOME=$SCRATCH/hf`, `HF_HUB_OFFLINE=1`, `LMUData=$SCRATCH/LMUData`, `unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Checkpoints go to `$SCRATCH/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_*` (never overwrite existing MLP-DRIP checkpoints).
  - Record the commit SHA with every result row.
- **Reporting & figures:**
  - Every experiment record has a hypothesis and numerical prediction with confidence before submission, scored afterwards.
  - Maintain PNGs under `research/experiments/drip-transformer/figures/`:
    1. `loss_curves.png`: training loss and `boundary_loss` vs. step overlaid against MLP-DRIP 4x (and 2x/8x once run).
    2. `score_vs_ratio.png`: MMBench and DocVQA (plus ChartQA/TextVQA) vs. compression ratio (2x/4x/8x) comparing Transformer-DRIP, MLP-DRIP, ToMe, and Random+SFT.
    3. `boundary_maps.png`: diagnostic visualization of predicted boundary probabilities vs. image content on DocVQA samples (Transformer-DRIP vs. MLP-DRIP).

## Log
One line per wake, newest last. Format: `YYYY-MM-DD HH:MM  eNNN submitted <jobids> | eNNN done <metric> | paused: <reason>`
2026-12-08 12:10  e001 submitted 8945058,8945059,8945060,8945061 (Tier-1 unit/grad/timing PASS; Tier-2 debug-nextgen NEO-2B grad+FLOPs probe & fresh+resume smoke)
2026-12-08 12:25  e001 8945058 FAILED (vlmeval import disabled autograd); fixed in ee75a4c, resubmitted e001_probe as 8945273 (.sha/ee75a4c); smoke 8945059 running (flagged BP grad explosion & boundary_rate drift)
2026-12-08 12:56  e001 failed (8945059/60/61 bit-identical resume 0.0 diff & 88.05 s/step PASS, but cumsum diff_downsample caused grad_norm 424-7430 / LoRA starvation 0.000155 / rate runaway 0.249->0.572; 8945273 NEO grad PASS then flops.py sys.path fail); e002 submitted 8945705,8945706,8945707 @ 4fbb11d (sym_merge_downsample + probs STE + flops.py sys.path fix, Tier-1 PASS)
2026-12-08 13:02  e002 8945705 (e002_probe) done PASS (real NEO BP grad 3.18; 2048^2 4x 2.740 TFLOPs [+0.000 vs MLP-DRIP] & 122.40 ms [+2.34 ms]); waiting on smoke jobs 8945706,8945707 (step 5/10 healthy: grad_norm 1.0-1.6, lora_grad 0.67-0.96, rate 0.240-0.249)
2026-12-08 13:26  e002 done PASS (8945706/707: 87.49 s/step, grad_norm 0.66-1.90, lora_grad mean 0.62, rate 0.211-0.300, RNG resume & root weights PASS, 0.39 GPU-h total); e003 submitted 8946234,8946235,8946236,8946237 @ 4fbb11d (4x full 488-step training on nextgen, 4 x 4h chain, est ~12.5 GPU-h)
2026-12-08 21:06  e003 8946234 (e003_4x_s1) TIMEOUT exit=0:0 (4.01 GPU-h, step 165/488, checkpoint-160 saved, 86.65 s/step, med grad_norm 0.551, max 2.302, steps 111-160 lm_loss 0.9662 vs MLP 0.9430, rate 0.2492, bl 0.00289, lora_grad 0.340; figures/loss_curves.png updated); waiting on 8946235,8946236,8946237
2026-12-09 01:44  e003 8946235 (e003_4x_s2) TIMEOUT exit=0:0 (4.01 GPU-h, step 327/488, checkpoint-320 saved, 85.90 s/step, RNG resume verified & steps 161-164 bit-exact, med grad_norm 0.471, max 2.224, steps 261-320 lm_loss 0.9463 vs MLP 0.9219, rate 0.2502, bl 0.00283, bp/lora grad 0.344/0.344; figures/loss_curves.png updated); waiting on 8946236,8946237
2026-12-09 07:45  e003 8946236 (e003_4x_s3) TIMEOUT exit=0:0 (4.01 GPU-h, step 483/488, checkpoint-480 saved, 87.64 s/step, RNG resume verified & steps 321-323 bit-exact, med grad_norm 0.418, max 2.280, steps 431-480 lm_loss 0.9433 vs MLP 0.9197, rate 0.2500, bl 0.00280, bp/lora grad 0.296/0.347; figures/loss_curves.png updated); waiting on 8946237 (8 steps left)
2026-12-09 09:50  e003 done (8946237 COMPLETED 0.215 GPU-h, 12.24 GPU-h total, step 488/488, RNG resume & root weights verified, last-50 lm_loss 0.9484 vs MLP 0.9242 [+0.0242], rate 0.2501, bl 0.00280, head_weight_norm 0.0114; figures/loss_curves.png finalized); e004 submitted 8960541,8960542,8960543,8960544,8960545 @ 4ed965a (64-image boundary probe + eval smoke gating topk & two_tailed MMBench + DocVQA gate evals, est ~4.65 GPU-h)
2026-12-09 10:05  e004 failed (8960541 FAILED in 37s / 0.01 GPU-h: probe_drip_transformer.py checked type().__name__ == 'PeftModel' instead of isinstance(..., PeftModel) for PeftModelForCausalLM; 8960542-8960545 CANCELLED at 0.00 GPU-h via afterok gate); fixed in d854a61 (Tier-1 unit test PASS); e005 submitted 8960699,8960700,8960701,8960702,8960703 @ d854a61 (probe+eval-smoke gate + topk/two_tailed MMBench & DocVQA gate evals, est ~4.60 GPU-h)
2026-12-09 10:25  e005 8960699 (e005_probe) done PASS (0.01 GPU-h, 45s; both topk & two_tailed eval-smoke PASS with exact 3905->976 tok; probe revealed severe collapse prob_std=0.0019 / logit_std=0.010 & inverted detail sign pearson_r=-0.45/-0.30, topk lift 0.32x/0.41x vs 2-tail 1.52x/0.93x vs MLP-DRIP 2.86x/2.26x; caught b64[:128] dedup bug n=1/6; figures/boundary_maps.png saved); waiting on 8960700,8960701 (MMBench running ~55%) and 8960702,8960703 (DocVQA pending)
2026-12-09 10:50  e005 8960700,8960701 (MMBench_DEV_EN, n=4329) done (0.45+0.47 GPU-h; topk 51.20% [ocr 30.77%], two_tailed 61.60% [ocr 51.28%] vs MLP-DRIP 68.47% / Random+SFT 67.78% — confirms anti-detail collapse & locks in Branch B); e006 submitted 8961274 @ 6437e19 (.sha/6437e19, debug-nextgen ~0.05 GPU-h: md5-fixed 32+32 probe + structural baselines + real NEO-2B LM-grad sign test + 0-shot DocVQA NLL); waiting on 8960702,8960703,8961274
2026-12-09 11:18  e006 done (8961274 COMPLETED 0.03 GPU-h: 32+32 probe confirmed e003 collapse/inversion r=-0.627/-0.385, topk lift 0.099x/0.424x; Part 2 proved raw single-QA LM grad has |r|<=0.016 bulk detail alignment; Part 3 showed 0-shot 4x DocVQA NLL nbr_l2_2d_topk=2.3133 [88.3% of 1x=2.2536] & oracle_grad_wpool=2.2818 [94.5%] vs mlp_drip_2t=2.4882 & random=2.7623; figures/boundary_maps.png updated); e007 submitted 8961808,8961809,8961810,8961811 @ 674a428 (.sha/674a428, debug-nextgen ~0.46 GPU-h: DRIP-TF v2 [nbr_l2_2d residual prior + topk + weighted_segment_pool], Tier-1 PASS 34.37 GFLOPs, Tier-2 NEO grad+FLOPs+DocVQA/MMBench NLL sweep vs ToMe + 10+2 SFT smoke + post-smoke probe); waiting on 8960702,8960703,8961808,8961809,8961810,8961811
2026-12-09 11:24  e007 8961808 (e007_probe) done PASS (0.09 GPU-h: real NEO LM-only BP grad 2.09; 2048^2 4x 2.731 TFLOPs [-0.009 vs MLP-DRIP] & 122.22 ms [+3.40 ms vs MLP-DRIP, +0.64 ms vs ToMe]; 0-shot 4x NLL driptf_v2_s0 beats ToMe & MLP-DRIP on BOTH DocVQA [2.1271 vs ToMe 2.1394, MLP 2.4882; nbr_l2_2d_wpool_s1.5=2.1190 optimum] and MMBench [1.8206 vs ToMe 1.8493, MLP 1.9043]); waiting on 8961809 (e007_v2_fresh running step 2/10: lm_loss 1.008->0.874, grad_norm 0.99/1.19, lora_grad 0.98/0.96), 8961810, 8961811, 8960702, 8960703
2026-12-09 11:46  e007 done PASS (8961809/10/11: 0.45 GPU-h total; 86.67 s/step, steps 1-10 mean lm_loss 0.9084 / step 12 0.7465 [-0.23 to -0.35 vs e002 v1], grad_norm 0.40-1.66, lora/bp grad 0.71/0.25, exact RNG resume & root weights PASS; step-12 probe r=+0.811/+0.822, topk lift 3.24x/3.11x, struct_scale 1.5001, MMBench NLL improved 1.821->1.777); e008 submitted 8962492,8962493,8962494,8962495 @ 674a428 (.sha/674a428, nextgen 4 x 4h Branch B 4x 488-step v2 training, COMP_LR=1e-4, BLW=0.0, est ~12.1 GPU-h); waiting on 8960702,8960703,8962492..8962495
2026-12-09 14:25  e005 done (8960702_0 topk DocVQA_VAL=9.66% [1.45 GPU-h], 8960703_0 two_tailed DocVQA_VAL=36.42% [1.49 GPU-h], n=5349; e005 total 3.87 GPU-h; confirms anti-detail collapse below Random+SFT 17.28% and +26.77 two_tailed rescue; figures/score_vs_ratio.png generated); waiting on e008 Branch B 4x v2 chain 8962492,8962493,8962494,8962495 (8962492 PD est 19:07)
2026-12-10 13:05  e008 8962492 (s1, 4.00 GPU-h, step 163/488, ckpt-160, 87.39 s/step) & 8962493 (s2, 4.01 GPU-h, step 327/488, ckpt-320, 85.56 s/step) TIMEOUT exit=0:0 healthy (RNG resume verified max_diff 0.00097, steps 261-320 lm_loss 0.7774 vs MLP 0.9219 [-0.1445] & v1 0.9463 [-0.1688], rate 0.24983, bl 0.0, delta_z_std 1.289, logits_std 2.536, struct_scale 1.5032, implied r(prior,dz) +0.65, med grad_norm 0.379, max 7.65, lora_grad 0.334; figures/loss_curves.png updated); waiting on 8962494,8962495
2026-12-11 04:06  e008 8962494 (s3, 4.01 GPU-h, step 485/488, ckpt-480, 86.62 s/step) TIMEOUT exit=0:0 healthy (RNG resume verified max_diff 0.00325, steps 431-480 lm_loss 0.7758 vs MLP 0.9197 [-0.1439] & v1 0.9433 [-0.1675], rate 0.24983, bl 0.0, delta_z_std 1.412, logits_std 2.657, struct_scale 1.5033, implied r(prior,dz) +0.66, seg3 med/max grad_norm 0.380/1.38 [0 spikes >2], bp/lora 0.237/0.333; figures/loss_curves.png updated); waiting on 8962495 (running ~step 485/488)
2026-12-11 04:28  e008 done (8962495 COMPLETED 0.21 GPU-h, 12.23 GPU-h total, step 488/488, RNG resume & root weights verified, last50 lm_loss 0.7800 vs MLP 0.9242 [-0.1442] & v1 0.9484 [-0.1684], all488 0.7887 [-0.1579 vs MLP], rate 0.24983, delta_z_std 1.412, logits_std 2.657, struct_scale 1.5033, implied r +0.661, head_weight_norm 0.1057; figures/loss_curves.png finalized); e009 submitted 8998976,8998977,8998978,8998979,8998980 @ ce9ea2d (32+32 v2 probe + NLL sweep + eval-smoke gating topk & two_tailed MMBench + DocVQA gate evals, est ~3.9 GPU-h)
2026-12-11 04:43  e009 8998976 (e009_probe) done PASS (0.04 GPU-h, 149s; both topk & two_tailed eval-smoke PASS 3905->976 tok; 32+32 probe prob_std 0.330/0.335, r_grad +0.820/+0.814, topk lift 3.09x/3.08x [flat-bg 8.0%/12.9%] vs 2t 1.78x/1.86x [47.5%/50.9%], delta_z_std 1.46/1.32; frozen-base 4x NLL driptf_v2_ckpt=2.0222 DocVQA [-0.111 vs step-0 prior, -0.114 vs ToMe 2.1365, -0.466 vs MLP 2.4882] & 1.8360 MMBench [-0.012 vs ToMe, -0.068 vs MLP]; figures/boundary_maps.png updated); waiting on running evals 8998977,8998978 (MMBench ~40%), 8998979,8998980 (DocVQA ~11%)
2026-12-11 05:05  e009 8998977,8998978 (MMBench_DEV_EN, n=4329) done (0.47+0.50 GPU-h; topk 70.96% [ocr 69.23%, +2.49 vs MLP-DRIP 68.47%, +1.29 vs ToMe 69.67%, +19.76 vs v1 topk], two_tailed 67.61% [ocr 56.41%, topk beats 2t by +3.35 Overall / +12.82 ocr]; figures/score_vs_ratio.png updated); waiting on running DocVQA_VAL evals 8998979,8998980 (~30-34% done)
2026-12-11 06:04  e009 8998980 (e009_doc_2t, DocVQA_VAL, n=5349) done (1.51 GPU-h, 01:30:21; two_tailed 56.17% [+0.21 vs MLP-DRIP 4x 55.96%, +19.75 vs v1 two_tailed 36.42%, +38.89 vs Random+SFT 17.28%]; figures/score_vs_ratio.png updated); waiting on running DocVQA_VAL topk eval 8998979 (~91% done)
2026-12-11 07:48  e009 done (8998979_0 topk DocVQA_VAL=74.77% [1.67 GPU-h, +18.81 vs MLP-DRIP 55.96%, +7.76 vs ToMe 67.01%, +18.60 vs 2t 56.17%]; e009 total 4.19 GPU-h; primary 4x gate PASSED cleanly on both MMBench 70.96% & DocVQA 74.77%; figures/score_vs_ratio.png finalized); e010 submitted 8999292,8999293 @ 13dbf63 (remaining 6 benchmarks at 4x topk: MME/MMMU/RWQA/OCRBench/ChartQA array on debug-nextgen + TextVQA on nextgen, est ~2.25 GPU-h); e011 submitted 8999290,8999291 @ 13dbf63 (2x & 8x 3-step SFT_drip_tf.sh Tier-2 smokes on debug-nextgen, est ~0.17 GPU-h)
2026-12-11 08:06  e011 done PASS (8999290 2x 0.090 GPU-h: 88.48 s/step, steps 1-3 mean lm_loss 0.8874, rate 0.49997, max grad 1.17, lora/bp 0.92/0.18, root weights PASS; 8999291 8x 0.091 GPU-h: 89.08 s/step, mean lm_loss 1.0620, rate 0.12473, max grad 1.27, lora/bp 0.89/0.40, root weights PASS; e011 total 0.18 GPU-h); e012 submitted 8999316,8999317,8999318,8999319 @ 42083d4 (.sha/42083d4, nextgen 4 x 4h 2x full 488-step v2 training chain, est ~12.5 GPU-h); waiting on 8999292,8999293 (e010 4x remaining 6 benchmarks) & 8999316..8999319 (e012 2x chain)
2026-12-11 08:23  e010 partial 3/6 done (8999292_0 MME=1455.65 [0.26h, +11.1 vs MLP, +28.2 vs ToMe], 8999292_1 MMMU=46.33% [0.14h, +1.66 vs MLP, -0.23 vs ToMe], 8999292_2 RealWorldQA=56.60% [0.09h, +2.09 vs MLP, -0.39 vs ToMe] — beats MLP-DRIP on all 4 general-VQA benchmarks); waiting on 8999292_3 (OCRBench ~83%), 8999292_4 (ChartQA ~39%), 8999293_0 (TextVQA ~59%) & e012 8999316..8999319 (seg 1 healthy at step 11/488, 87.5 s/step, rate 0.500)
2026-12-11 08:47  e010 done (8999292_3 OCRBench=25.1 [0.28h, +13.5 vs MLP, +8.5 vs ToMe], 8999292_4 ChartQA=68.24% [0.54h, +24.16 vs MLP, -5.00 vs ToMe], 8999293_0 TextVQA=57.15% [0.90h, +16.87 vs MLP, +9.24 vs ToMe]; e010 total 2.21 GPU-h; full 4x 8-bench row beats MLP-DRIP 8/8 [+11.37 avg 7-pct, +18.34 avg 4-OCR] & ToMe 5/8 [+3.02 avg 7-pct, +5.13 avg 4-OCR] at 2.73 TFLOPs; figures/score_vs_ratio.png updated); e013 submitted 8999538,8999539 @ 6d7171f (.sha/6d7171f, nextgen 8x v2 training segs 1-2 of 4x4h, segs 3-4 to follow when e012 frees slots); waiting on 8999316..8999319 (e012 2x) & 8999538,8999539 (e013 8x)
2026-12-11 12:24  e012 8999316 (e012_v2_2x_s1) TIMEOUT exit=0:0 (4.00 GPU-h, step 163/488, ckpt-160 saved, 87.66 s/step, steps 111-160 lm_loss 0.7279 vs 4x e008 0.7879 [-0.0600] & MLP 4x 0.9430, r=0.9794, rate 0.49997, bl 0.0, dz 0.235, implied r +0.779, med/max grad 0.294/1.352 [0 spikes >2], bp/lora 0.073/0.322; seg 2 8999317 live RNG resume verified max_diff 0.00056; figures/loss_curves.png updated with 2x/4x/8x); e013 seg 3 appended 9002723 @ 6d7171f (afterany:8999539); waiting on 8999317..8999319 (e012 2x) & 8999538,8999539,9002723 (e013 8x, seg 4 to append next wake)
2026-12-11 13:05  e013 8999538 (e013_v2_8x_s1) TIMEOUT exit=0:0 (4.01 GPU-h, step 161/488, ckpt-160 saved, 88.89 s/step, steps 111-160 lm_loss 0.8869 vs MLP 8x 1.0450 [-0.1581] & 4x e008 0.7879 [+0.0990], r=0.9649, rate 0.12475, bl 0.0, dz 0.831 [s160 1.30], implied r +0.732, med/max grad 0.400/2.035, bp/lora 0.360/0.330; seg 2 8999539 live RNG resume verified diff 0.00052; figures/loss_curves.png updated); e013 seg 4 appended 9003265 @ 6d7171f (afterany:9002723); waiting on 8999317..8999319 (e012 2x) & 8999539,9002723,9003265 (e013 8x)
2026-12-11 16:25  e012 8999317 (e012_v2_2x_s2) TIMEOUT exit=0:0 (4.01 GPU-h, step 323/488, ckpt-320 saved, 88.02 s/step, RNG resume verified max_diff 0.00056, steps 261-320 lm_loss 0.7242 vs 4x e008 0.7774 [-0.0533] & MLP 4x 0.9219, r=0.9730, rate 0.49997, bl 0.0, dz climbed 0.165->1.067 [logits_std 2.405, struct_scale 1.5037], implied r +0.743, seg2 med/max grad 0.298/0.546 [0 spikes >2], bp/lora 0.070/0.298; figures/loss_curves.png updated); waiting on 8999318,8999319 (e012 2x segs 3-4) & 8999539,9002723,9003265 (e013 8x segs 2-4)
2026-12-11 17:04  e013 8999539 (e013_v2_8x_s2) TIMEOUT exit=0:0 (4.00 GPU-h, step 325/488, ckpt-320 saved, 86.63 s/step, RNG resume verified diff 0.00052, steps 261-320 lm_loss 0.8734 [last50 0.8678] vs MLP 8x 1.0195 [-0.1462] & 4x e008 0.7774 [+0.0959], r=0.9495, rate 0.12475, bl 0.0, dz 1.422 mean [s320 0.961, logits_std 2.126, struct_scale 1.5058], implied r +0.605 [s320 +0.459], seg2 med/max grad 0.499/16.007 [cleanly clipped s297 spike, recovered s298=0.457], bp/lora 0.429/0.349; figures/loss_curves.png updated); waiting on 8999318,8999319 (e012 2x segs 3-4) & 9002723,9003265 (e013 8x segs 3-4)
2026-12-11 21:24  e012 8999318 (e012_v2_2x_s3) TIMEOUT exit=0:0 (4.01 GPU-h, step 483/488, ckpt-480 saved, 88.02 s/step, RNG resume verified max_diff 0.00141, steps 431-480 lm_loss 0.7259 vs 4x e008 0.7758 [-0.0499] & MLP 4x 0.9197 [-0.1938], r=0.9717, rate 0.49997, bl 0.0, dz 1.156 mean [s480 1.152, logits_std 2.492, struct_scale 1.50405], implied r +0.755 [s480 +0.757], seg3 med/max grad 0.317/1.040 [0 spikes >2 across all 480 steps], bp/lora 0.094/0.308; figures/loss_curves.png updated); waiting on 8999319 (e012 2x seg 4, 8 steps left) & 9002723,9003265 (e013 8x segs 3-4, 9002723 at step 474/488)
2026-12-11 21:44  e013 9002723 (e013_v2_8x_s3) TIMEOUT exit=0:0 (4.00 GPU-h, step 483/488, ckpt-480 saved, 87.67 s/step, RNG resume verified max_diff 0.00339, steps 431-480 lm_loss 0.8681 vs MLP 8x 1.0174 [-0.1493] & 4x e008 0.7758 [+0.0923], r=0.9374, rate 0.12475, bl 0.0, dz 0.962 mean [s480 1.108, logits_std 2.299, struct_scale 1.50631], implied r +0.496 [s480 +0.536], seg3 med/max grad 0.498/10.063 [5 clipped BP spikes >2], bp/lora 0.408/0.350; figures/loss_curves.png updated); waiting on 8999319 (e012 2x seg 4, 8 steps left) & 9003265 (e013 8x seg 4, 8 steps left)
2026-12-12 09:49  e012 done (8999319 COMPLETED 0.216 GPU-h, 12.23 GPU-h total, step 488/488, 87.91 s/step, RNG resume max_diff 0.00037, root weights PASS, last50 lm_loss 0.7283 [-0.0517 vs 4x e008, -0.1959 vs MLP 4x], all488 0.7322, rate 0.49997, max grad 1.352 [0 spikes >2], dz 1.163, r +0.751, head_w 0.0752) & e013 done (9003265 COMPLETED 0.211 GPU-h, 12.23 GPU-h total, step 488/488, 87.72 s/step, RNG resume max_diff 0.00190, root weights PASS, last50 lm_loss 0.8726 [-0.1491 vs MLP 8x, -0.0516 vs MLP 4x, +0.0926 vs 4x e008], all488 0.8859, rate 0.12475, dz 1.129, r +0.536, head_w 0.1278; figures/loss_curves.png finalized); e014 submitted 9015884,9015885,9015886,9015887 & e015 submitted 9015888,9015889 @ 72d1b12 (shared debug-nextgen 2x+8x eval-smoke gate 9015884 afterok-gating full 8-bench evals for 2x & 8x, est ~9.0-12.2 GPU-h within 19.33 GPU-h remaining)
2026-12-12 10:02  e014 partial: 9015884 (e014_gate) done PASS (0.012 GPU-h, 42s; strict 2x/8x LoRA+drip_transformer.bin load, exact 3905->1952 & 3905->488 tok, 2x DocVQA sample exact match '0.28', unlocked e014/e015 arrays) & 9015885_1 (2x MMMU_DEV_VAL, n=1050) done (0.146 GPU-h, 8m44s; val=47.33% [+0.11 vs MLP 2x 47.22%, +1.00 vs v2 4x 46.33%, -1.34 vs ToMe 2x 48.67%]); waiting on 9015885 (_0 MME ~70%, _2 RWQA ~30%, _3 OCRBench), 9015886, 9015887 (e014 2x) & 9015888, 9015889 (e015 8x)
2026-12-12 10:43  e014 partial 4/8 done (9015885 complete, 0.791 GPU-h total: MME=1566.20 [0.255h, OCR=200/200, +28.2 vs MLP 2x, +15.0 vs ToMe 2x, +0.5 vs 1x], MMMU=47.33%, RWQA=61.05% [0.089h, +1.71 vs MLP 2x, -1.17 vs ToMe 2x], OCRBench=56.6 [0.302h, +16.0 vs MLP 2x 40.6, +11.6 vs ToMe 2x 45.0]) & e015 partial 3/8 done (9015888_0 MMBench=61.68% [0.453h, ocr=69.23%, +1.71 vs MLP 8x 59.97%, +3.69 vs ToMe 8x 57.99%], 9015888_1 MME=1281.05 [0.256h, +15.3 vs MLP 8x 1265.8, +130.0 vs ToMe 8x 1151.1], 9015888_2 MMMU=45.22% [0.147h, +1.89 vs MLP 8x 43.33%, +1.44 vs ToMe 8x 43.78%]; figures/score_vs_ratio.png updated); waiting on 9015886 (2x MMBench/ChartQA/TextVQA running), 9015887 (2x DocVQA pending), 9015888 (_3 RWQA/_4 OCRBench running, _5 ChartQA pending), 9015889 (8x TextVQA/DocVQA pending)
2026-12-12 11:04  e014 partial 5/8 done (9015886_0 MMBench=73.80% [0.479h, ocr=69.23%, +5.08 vs MLP 2x topk, -0.77 vs ToMe 2x, -1.28 vs MLP 2x 2t]) & e015 partial 5/8 done (9015888_3 RWQA=51.76% [0.097h, +1.83 vs MLP 8x 49.93%, +0.39 vs ToMe 8x 51.37%], 9015888_4 OCRBench=12.3 [0.224h, +7.1 [2.37x] vs MLP 8x 5.2, +5.5 [1.81x] vs ToMe 8x 6.8, +0.7 vs MLP 4x 11.6] — 5/5 clean sweep over MLP & ToMe at 8x; figures/score_vs_ratio.png updated); waiting on 6 running tasks: 9015886 (_1 2x ChartQA ~91%, _2 2x TextVQA ~52%), 9015887 (_0 2x DocVQA ~3%), 9015888 (_5 8x ChartQA ~53%), 9015889 (_0 8x TextVQA ~37%, _1 8x DocVQA ~3%)
2026-12-12 11:22  e014 partial 6/8 done (9015886_1 ChartQA=79.16% [0.542h, human 65.52% / aug 92.80%, +11.04 vs MLP 2x 2t 68.12%, +41.08 vs MLP 2x topk, -1.08 vs ToMe 2x 80.24%, 97.7% of 1x 81.00%]) & e015 partial 6/8 done (9015888 complete & archived, 1.738h total: 9015888_5 ChartQA=44.96% [0.562h, human 34.72% / aug 55.20%, +21.24 [+89.5%] vs MLP 8x 23.72%, +0.88 vs MLP 4x 44.08%, -3.60 vs ToMe 8x 48.56%] — 8x now beats MLP 4x on 3 benchmarks: MMMU/OCRBench/ChartQA; figures/score_vs_ratio.png updated); waiting on final 4 running tasks: 9015886_2 (2x TextVQA ~90%), 9015887_0 (2x DocVQA ~22%), 9015889_0 (8x TextVQA ~76%), 9015889_1 (8x DocVQA ~25%)
2026-12-12 11:42  e014 partial 7/8 done (9015886 complete & archived, 1.942h total: 9015886_2 TextVQA=68.93% [0.920h, n=5000, +9.99 vs MLP 2x 2t 58.94%, +36.05 vs MLP 2x topk, +2.58 vs ToMe 2x 66.35%, 93.2% of 1x 73.94%; 6-pct avg 64.48% vs ToMe 62.84% / MLP 58.22%]) & e015 partial 7/8 done (9015889_0 TextVQA=42.52% [0.874h, n=5000, +20.04 [+89.1%] vs MLP 8x 22.48%, +12.62 [+42.2%] vs ToMe 8x 29.90%, +2.24 vs MLP 4x 40.28% — 7-for-7 sweep over MLP 8x, 6-for-7 over ToMe 8x, beats MLP 4x on 4 benchmarks: MMMU/TextVQA/OCRBench/ChartQA; figures/score_vs_ratio.png updated); waiting on final 2 running tasks: 9015887_0 (2x DocVQA ~43%), 9015889_1 (8x DocVQA ~47%)
2026-12-12 12:02  e015 9015889_0 (8x TextVQA=42.52%, 0.874h) already recorded in 11:42 wake (re-verified clean); no new jobs submitted; waiting on final 2 running DocVQA tasks: 9015887_0 (2x DocVQA 63% [3344/5349], 1h03m elapsed, ~35-42m left) & 9015889_1 (8x DocVQA 68% [3641/5349], 1h03m elapsed, ~21-25m left)
2026-12-12 12:46  e014 done (9015887_0 2x DocVQA_VAL=87.07% [1.691h, n=5349, +7.03 vs MLP 2x 2t 80.04%, +40.55 vs MLP topk, +0.94 vs ToMe 2x 86.13%, 96.9% of 1x]; e014 total 4.44h; 2x avg7=67.71% [+6.38 vs MLP, +1.54 vs ToMe], avg4_ocr=72.94% [+11.01 vs MLP, +3.51 vs ToMe]) & e015 done (9015889_1 8x DocVQA_VAL=47.18% [1.519h, n=5349, +18.52 vs MLP 8x 28.66%, +8.70 vs ToMe 8x 38.48%]; e015 total 4.13h; 8x avg7=43.66% [+10.33 vs MLP, +4.11 vs ToMe], avg4_ocr=36.74% [+16.72 vs MLP, +5.81 vs ToMe]; 8/8 sweep over MLP 8x, 7/8 over ToMe 8x); archived 9015887,9015889; finalized figures/score_vs_ratio.png & figures/pareto_flops_latency.png; paused: goal settled & backlog complete (all 24/24 cells across 2x/4x/8x complete, beats MLP-DRIP 23/24 & ToMe 16/24 at lower FLOPs; 69.24/80.00 GPU-h spent, 10.76 GPU-h left for user decision on merging vs optional 4x ablation)
