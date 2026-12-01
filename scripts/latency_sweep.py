"""Prefill latency scaling sweep for NEO-2B-SFT and NEO-9B-SFT.

Measures two complementary sweeps on synthetic images (matching scripts/flops.py):
  - Panel A (sweep="baseline"): uncompressed baseline prefill latency across native visual
    token counts (64..4096, i.e., 256x256..2048x2048) x text token lengths (default: 26, 512, 2048).
  - Panel B (sweep="methods"): VTC methods (fixed pooling, ToMe, PruneSID, CDPruner, FastV-2,
    PyramidDrop-16) across native visual token counts at N_text=26 and ratio=2x (configurable).

Usage (from VLMEvalKit/):
    python ../scripts/latency_sweep.py --model NEO-2B-SFT --probe
    python ../scripts/latency_sweep.py --model NEO-2B-SFT --out vlmeval/results/latency_sweep_2B.csv
    python ../scripts/latency_sweep.py --model NEO-9B-SFT --out vlmeval/results/latency_sweep_9B.csv
"""
import argparse
import gc
import os
import os.path as osp
import statistics
import time

import pandas as pd
import torch
import torch.nn as nn

from vlmeval.config import supported_VLM
from vlmeval.vlm.neo.local_models.compressors import FastV, PyramidDrop, build_compressor
from vlmeval.vlm.neo.local_models.conversation import get_conv_template
from vlmeval.vlm.neo.utils import preprocess_pixel_values

IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN = "<img>", "</img>", "<IMG_CONTEXT>"
DEFAULT_PROMPT = "What is shown in this image? Answer with a single word or phrase."

# (nh, nw) native visual-token grids (every dimension divisible by 4, pixels = (nh*32, nw*32))
PANEL_A_GRIDS = [
    (8, 8),    # 64   (256 x 256)
    (8, 16),   # 128  (256 x 512)
    (12, 16),  # 192  (384 x 512)
    (16, 16),  # 256  (512 x 512)
    (16, 24),  # 384  (512 x 768)
    (16, 32),  # 512  (512 x 1024)
    (20, 32),  # 640  (640 x 1024)
    (24, 32),  # 768  (768 x 1024)
    (28, 32),  # 896  (896 x 1024)
    (32, 32),  # 1024 (1024 x 1024)
    (32, 40),  # 1280 (1024 x 1280)
    (32, 48),  # 1536 (1024 x 1536)
    (32, 56),  # 1792 (1024 x 1792)
    (32, 64),  # 2048 (1024 x 2048)
    (40, 64),  # 2560 (1280 x 2048)
    (48, 64),  # 3072 (1536 x 2048)
    (56, 64),  # 3584 (1792 x 2048)
    (64, 64),  # 4096 (2048 x 2048)
]

PANEL_B_GRIDS = [
    (8, 8),    # 64
    (8, 16),   # 128
    (16, 16),  # 256
    (16, 24),  # 384
    (16, 32),  # 512
    (24, 32),  # 768
    (32, 32),  # 1024
    (32, 48),  # 1536
    (32, 64),  # 2048
    (40, 64),  # 2560
    (48, 64),  # 3072
    (64, 64),  # 4096
]

VISION_METHODS = [
    ("fixed", "fixed pooling"),
    ("tome", "ToMe"),
    ("prunesid", "PruneSID"),
    ("cdpruner", "CDPruner"),
]

LLM_METHODS = [
    ("fastv-2", "FastV-2"),
    ("pdrop-16", "PyramidDrop-16"),
]


class PrefillLM(nn.Module):
    """LLM part of one NEOChatModel.generate() prefill, returning only the last-position logits."""

    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model

    def forward(self, input_embeds, indexes, visual_mask):
        outputs = self.language_model(
            inputs_embeds=input_embeds,
            indexes=indexes,
            visual_mask=visual_mask,
            use_cache=False,
            logits_to_keep=1,
        )
        return outputs.logits


def make_synthetic_image(nh, nw, patch_size, downsample_ratio, device):
    factor = int(patch_size / downsample_ratio)
    h_px, w_px = nh * factor, nw * factor
    gen = torch.Generator().manual_seed(0)
    pixel_values, grid_hw = preprocess_pixel_values(
        torch.randn(3, h_px, w_px, generator=gen), patch_size=patch_size
    )
    return pixel_values.to(device, torch.bfloat16), grid_hw.to(device), h_px, w_px


def build_input_ids_with_text_len(model, tokenizer, grid_hw, target_text_tokens, device):
    """Build input_ids matching flops.py at target_text_tokens=26, or padded inside the user turn."""
    template = get_conv_template(model.template)
    template.system_message = model.system_message
    template.append_message(template.roles[0], "<image>\n" + DEFAULT_PROMPT)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    num_visual = model._get_num_visual_tokens(grid_hw[0, 0], grid_hw[0, 1])
    query = query.replace(
        "<image>", IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_visual + IMG_END_TOKEN, 1
    )
    base_ids = tokenizer(query, return_tensors="pt")["input_ids"][0]
    base_text = int((base_ids != model.img_context_token_id).sum().item())

    if target_text_tokens <= base_text:
        input_ids = base_ids.unsqueeze(0).to(device)
        actual_text = base_text
    else:
        extra = target_text_tokens - base_text
        pad_candidates = tokenizer.encode(" word", add_special_tokens=False)
        if not pad_candidates:
            pad_candidates = tokenizer.encode(" a", add_special_tokens=False)
        pad_tok = pad_candidates[0]
        # Insert filler text tokens right after the last IMG_CONTEXT token + IMG_END_TOKEN
        vis_positions = (base_ids == model.img_context_token_id).nonzero(as_tuple=False)
        insert_pos = int(vis_positions[-1].item()) + 2
        insert_pos = min(insert_pos, int(base_ids.shape[0]))
        filler = torch.full((extra,), pad_tok, dtype=base_ids.dtype)
        padded = torch.cat([base_ids[:insert_pos], filler, base_ids[insert_pos:]], dim=0)
        input_ids = padded.unsqueeze(0).to(device)
        actual_text = int((input_ids != model.img_context_token_id).sum().item())

    return input_ids, num_visual, actual_text


def measure_latency_stats(fn, warmup=5, repeats=15):
    """Measure GPU execution latency with CUDA events. Returns (mean, median, std) in ms."""
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()

        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

    mean_ms = sum(times) / len(times)
    med_ms = statistics.median(times)
    std_ms = statistics.stdev(times) if len(times) > 1 else 0.0
    return mean_ms, med_ms, std_ms


def prepare_llm_inputs(model, pixel_values, grid_hw, input_ids, vtc_method):
    text_embeds = None
    if vtc_method == "cdpruner":
        text_mask = (input_ids != model.img_context_token_id) & (input_ids != model.img_start_token_id)
        if hasattr(model, "img_end_token_id") and model.img_end_token_id is not None:
            text_mask &= input_ids != model.img_end_token_id
        text_input_ids = input_ids[text_mask]
        text_embeds = model.language_model.get_input_embeddings()(text_input_ids)

    with torch.inference_mode():
        vit_embeds, visual_positions = model.extract_feature_with_positions(
            pixel_values, grid_hw=grid_hw, text_embeds=text_embeds
        )
        indexes = model.get_thw_indexes(input_ids[0], grid_hw, visual_positions=visual_positions)
        input_embeds = model.language_model.get_input_embeddings()(input_ids)
        selected = input_ids == model.img_context_token_id
        input_embeds[selected] = vit_embeds.reshape(-1, input_embeds.shape[-1]).to(input_embeds.dtype)
        visual_mask = input_ids[0] == model.img_context_token_id

    return input_embeds, indexes, visual_mask, text_embeds


def flush_csv(rows, out_path):
    os.makedirs(osp.dirname(osp.abspath(out_path)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["NEO-2B-SFT", "NEO-9B-SFT"])
    ap.add_argument("--text-lens", type=int, nargs="+", default=[26, 512, 2048])
    ap.add_argument("--ratios", type=int, nargs="+", default=[2])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--probe", action="store_true", help="Run a ~1 min throughput probe instead of full sweep")
    ap.add_argument("--skip-panel-a", action="store_true")
    ap.add_argument("--skip-panel-b", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scale = args.model.split("-")[1]
    if args.out is None:
        suffix = "probe" if args.probe else "full"
        args.out = osp.join("vlmeval", "results", f"latency_sweep_{scale}_{suffix}.csv")

    t_start = time.time()
    kw = supported_VLM[args.model].keywords
    vlm = supported_VLM[args.model]()
    model, tokenizer = vlm.model, vlm.tokenizer
    model.eval()
    model.system_message = vlm.system_prompt
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)
    prefill_lm = PrefillLM(model.language_model).eval()
    embeddings = model.vision_model.embeddings
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Loaded {args.model} on {gpu_name} in {time.time() - t_start:.1f}s", flush=True)

    rows = []

    def run_point(panel, method_label, vtc_method, ratio, nh, nw, target_text, llm_method=None):
        native_vis = nh * nw
        pixel_values, grid_hw, h_px, w_px = make_synthetic_image(
            nh, nw, kw["patch_size"], kw["downsample_ratio"], vlm.device
        )
        embeddings.vtc_method = vtc_method
        embeddings.compression_ratio = 1.0 / ratio if llm_method is None else 1.0
        embeddings.compressor = build_compressor(
            vtc_method, compression_ratio=embeddings.compression_ratio
        ).to(device=vlm.device, dtype=model.dtype).eval()

        if llm_method is None:
            model.language_model.model.llm_compressor = None
        else:
            m_name, layer = llm_method.rsplit("-", 1)
            layer = int(layer)
            if m_name == "fastv":
                model.language_model.model.llm_compressor = FastV(
                    compression_ratio=1.0 / ratio, compression_layer=layer
                ).to(device=vlm.device, dtype=model.dtype).eval()
            elif m_name == "pdrop":
                model.language_model.model.llm_compressor = PyramidDrop(
                    compression_ratio=1.0 / ratio, compression_layer=layer
                ).to(device=vlm.device, dtype=model.dtype).eval()
            else:
                raise ValueError(f"Unknown llm_method: {llm_method}")

        input_ids, num_vis_kept, actual_text = build_input_ids_with_text_len(
            model, tokenizer, grid_hw, target_text, vlm.device
        )
        seq_len = int(input_ids.shape[1])

        try:
            input_embeds, indexes, visual_mask, text_embeds = prepare_llm_inputs(
                model, pixel_values, grid_hw, input_ids, vtc_method
            )
            vis_mean, vis_med, vis_std = measure_latency_stats(
                lambda: model.extract_feature_with_positions(
                    pixel_values, grid_hw=grid_hw, text_embeds=text_embeds
                ),
                warmup=args.warmup,
                repeats=args.repeats,
            )
            llm_mean, llm_med, llm_std = measure_latency_stats(
                lambda: prefill_lm(input_embeds, indexes, visual_mask),
                warmup=args.warmup,
                repeats=args.repeats,
            )
            tot_mean = vis_mean + llm_mean
            tot_med = vis_med + llm_med
            tot_std = (vis_std ** 2 + llm_std ** 2) ** 0.5
            status = "ok"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            vis_mean = vis_med = vis_std = llm_mean = llm_med = llm_std = tot_mean = tot_med = tot_std = float("nan")
            status = "oom"

        row = {
            "panel": panel,
            "scale": scale,
            "Model": method_label,
            "compression": float(ratio),
            "grid_h": nh,
            "grid_w": nw,
            "image_h": h_px,
            "image_w": w_px,
            "native_visual_tokens": native_vis,
            "kept_visual_tokens": num_vis_kept,
            "text_tokens": actual_text,
            "seq_len": seq_len,
            "vision_latency_ms": vis_mean,
            "vision_latency_median_ms": vis_med,
            "vision_latency_std_ms": vis_std,
            "llm_latency_ms": llm_mean,
            "llm_latency_median_ms": llm_med,
            "llm_latency_std_ms": llm_std,
            "total_latency_ms": tot_mean,
            "total_latency_median_ms": tot_med,
            "total_latency_std_ms": tot_std,
            "gpu": gpu_name,
            "status": status,
        }
        rows.append(row)
        flush_csv(rows, args.out)
        print(
            f"[{panel}] {args.model} {method_label} {ratio}x | vis={native_vis}->{num_vis_kept} text={actual_text} L={seq_len} "
            f"| total={tot_mean:.2f}±{tot_std:.2f} ms (vis={vis_mean:.2f}, llm={llm_mean:.2f}) [{status}]",
            flush=True,
        )
        del pixel_values, grid_hw, input_ids
        torch.cuda.empty_cache()

    t_bench = time.time()
    if args.probe:
        probe_grids = [(16, 32), (32, 64), (64, 64)]  # 512, 2048, 4096
        for nt in [26, 2048]:
            for nh, nw in probe_grids:
                run_point("A", f"NEO-{scale}-SFT", "none", 1, nh, nw, nt)
        for nh, nw in [(32, 64), (64, 64)]:
            run_point("B", "fixed pooling", "fixed", 2, nh, nw, 26)
            run_point("B", "CDPruner", "cdpruner", 2, nh, nw, 26)
            run_point("B", "PyramidDrop-16", "none", 2, nh, nw, 26, llm_method="pdrop-16")
        elapsed = time.time() - t_bench
        print(f"PROBE DONE: {len(rows)} configs in {elapsed:.1f}s ({elapsed / len(rows):.2f}s/config)", flush=True)
    else:
        if not args.skip_panel_a:
            for nt in args.text_lens:
                for nh, nw in PANEL_A_GRIDS:
                    run_point("A", f"NEO-{scale}-SFT", "none", 1, nh, nw, nt)

        if not args.skip_panel_b:
            for ratio in args.ratios:
                for nh, nw in PANEL_B_GRIDS:
                    for vtc_method, label in VISION_METHODS:
                        run_point("B", label, vtc_method, ratio, nh, nw, 26)
                    for llm_method, label in LLM_METHODS:
                        run_point("B", label, "none", ratio, nh, nw, 26, llm_method=llm_method)
        elapsed = time.time() - t_bench
        print(f"SWEEP DONE: {len(rows)} configs in {elapsed:.1f}s -> {args.out}", flush=True)

    model.language_model.model.llm_compressor = None
    del prefill_lm, model, vlm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
