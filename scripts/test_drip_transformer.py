"""Unit, gradient-flow, checkpoint, and optional real-NEO-2B verification for DRIP-Transformer.

Usage:
  Tier 1 (desktop GPU via gpu-run, no HF checkpoint needed):
    gpu-run -- ~/.venvs/nanogpt/bin/python scripts/test_drip_transformer.py

  Tier 2 (Ascend debug-nextgen, also tests real NEO-2B LM loss gradient flow):
    python scripts/test_drip_transformer.py --with-neo
"""
import argparse
import os
import sys
import tempfile
import time

import torch
import torch.nn as nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "VLMEvalKit"))

try:
    from vlmeval.vlm.neo.local_models.compressors import build_compressor
    from vlmeval.vlm.neo.local_models.compressors.drip_modules.BP import downsample
    from vlmeval.vlm.neo.local_models.compressors.drip_transformer import (
        sym_merge_downsample,
        weighted_segment_pool,
    )
except ModuleNotFoundError:
    # Tier-1 lightweight env (e.g. ~/.venvs/nanogpt) lacks VLMEvalKit's top-level deps (validators, etc.);
    # load the self-contained compressors subpackage directly without triggering vlmeval/__init__.py.
    sys.path.insert(0, os.path.join(REPO_ROOT, "VLMEvalKit", "vlmeval", "vlm", "neo"))
    from local_models.compressors import build_compressor
    from local_models.compressors.drip_modules.BP import downsample
    from local_models.compressors.drip_transformer import (
        sym_merge_downsample,
        weighted_segment_pool,
    )


def test_shapes_and_counts(device: torch.device):
    print("[1/6] Testing variable (h, w) shapes, exact eval counts, topk vs two_tailed, and tie-safety...")
    grids = [(1, 1), (4, 6), (17, 23), (32, 32), (64, 64)]
    for ratio in (0.5, 0.25, 0.125):
        for mode in ("topk", "two_tailed"):
            comp = build_compressor(
                "drip_transformer",
                compression_ratio=ratio,
                hidden_size=2048,
                d_bp=512,
                n_layers=1,
                n_heads=8,
                mlp_ratio=4,
                inference_mode=mode,
            ).to(device).float().eval()

            for h, w in grids:
                x = torch.randn(1, h, w, 2048, device=device, dtype=torch.bfloat16)
                expected_k = max(1, min(int(h * w * ratio), h * w))
                assert comp.num_output_tokens(h, w) == expected_k

                with torch.no_grad():
                    out, idx = comp.forward_with_indices(x)
                assert out.shape == (1, expected_k, 2048), f"{mode} ratio={ratio} ({h},{w}): {out.shape}"
                assert out.dtype == torch.bfloat16
                assert idx.shape == (expected_k,)
                assert idx[-1].item() == h * w - 1
                assert torch.all(idx[1:] > idx[:-1]) if expected_k > 1 else True

                # Tie-safety check: zero input gives identical logits if head weight were zeroed
                if (h, w) == (4, 6) and mode == "two_tailed":
                    saved_w = comp.boundary_predictor.head.weight.data.clone()
                    comp.boundary_predictor.head.weight.data.zero_()
                    with torch.no_grad():
                        out_tie, idx_tie = comp.forward_with_indices(x)
                    comp.boundary_predictor.head.weight.data.copy_(saved_w)
                    assert out_tie.shape == (1, expected_k, 2048)
                    assert idx_tie.numel() == expected_k
    print("  PASS: shapes, exact counts, topk/two_tailed, tie-safety.")


def test_diff_downsample_matches_downsample(device: torch.device):
    print("[2/6] Verifying sym_merge_downsample matches discrete downsample on binary boundaries...")
    torch.manual_seed(0)
    L, D = 256, 64
    hidden = torch.randn(L, 1, D, device=device, dtype=torch.float32)
    b = (torch.rand(1, L, device=device) < 0.25).float()
    b[:, -1] = 1.0
    null = torch.zeros(1, 1, D, device=device)
    out_disc = downsample(b, hidden, null)
    out_diff = sym_merge_downsample(b, hidden, null)
    max_err = (out_disc - out_diff).abs().max().item()
    assert out_disc.shape == out_diff.shape
    assert max_err < 1e-5, f"max_err={max_err}"
    print(f"  PASS: sym_merge_downsample vs downsample max abs err = {max_err:.2e}")


def test_sdpa_vs_explicit_consistency(device: torch.device):
    print("[3/6] Verifying SDPA vs explicit matmul attention consistency & init boundary rate...")
    torch.manual_seed(42)
    comp = build_compressor(
        "drip_transformer",
        compression_ratio=0.25,
        hidden_size=2048,
        d_bp=512,
        n_layers=1,
        n_heads=8,
        mlp_ratio=4,
    ).to(device).float().eval()

    x = torch.randn(1, 32, 32, 2048, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        comp.boundary_predictor.use_sdpa = True
        logits_sdpa = comp.boundary_predictor.predict_logits(x.reshape(1, -1, 2048), 32, 32, attn_dtype=x.dtype)
        comp.boundary_predictor.use_sdpa = False
        logits_expl = comp.boundary_predictor.predict_logits(x.reshape(1, -1, 2048), 32, 32, attn_dtype=x.dtype)

    max_diff = (logits_sdpa - logits_expl).abs().max().item()
    mean_prob = torch.sigmoid(logits_sdpa).mean().item()
    print(f"  SDPA vs explicit max logit diff = {max_diff:.4e}, step-0 mean prob = {mean_prob:.4f} (target 0.25)")
    assert max_diff < 5e-2, f"SDPA vs explicit diverged: {max_diff}"
    assert 0.20 < mean_prob < 0.30, f"step-0 mean prob far from target 0.25: {mean_prob}"
    print("  PASS: SDPA/explicit agreement and step-0 prior rate.")


def test_lm_loss_only_gradients(device: torch.device):
    print("[4/6] Testing strictly non-zero gradients from LM loss ALONE (boundary_loss_weight=0)...")
    torch.set_grad_enabled(True)
    torch.manual_seed(7)
    comp = build_compressor(
        "drip_transformer",
        compression_ratio=0.25,
        hidden_size=2048,
        d_bp=512,
        n_layers=1,
        n_heads=8,
        mlp_ratio=4,
        temperature=0.1,
    ).to(device).float().train()

    # Non-trivial downstream dummy LM head so segment means directly affect LM loss
    dummy_lm = nn.Linear(2048, 32, device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 32, 32, 2048, device=device, dtype=torch.bfloat16)
    compressed, idx = comp.forward_with_indices(x)
    assert comp.last_boundary_loss is not None and torch.isfinite(comp.last_boundary_loss)

    # Pure downstream loss ONLY (zero boundary_loss weight)
    logits = dummy_lm(compressed)
    lm_loss = logits.float().pow(2).mean()
    lm_loss.backward()

    missing_or_zero = []
    norms = {}
    for name, param in comp.named_parameters():
        if param.grad is None:
            missing_or_zero.append((name, None))
        else:
            gn = param.grad.detach().float().norm().item()
            norms[name] = gn
            if not (gn > 0.0 and torch.isfinite(param.grad).all()):
                missing_or_zero.append((name, gn))

    assert not missing_or_zero, f"Zero/missing/non-finite grads from LM loss alone: {missing_or_zero}"
    for key in ("in_proj.weight", "blocks.0.q_proj.weight", "blocks.0.k_proj.weight", "blocks.0.v_proj.weight", "blocks.0.o_proj.weight", "blocks.0.mlp.0.weight", "head.weight"):
        full = f"boundary_predictor.{key}"
        print(f"    grad norm {key:25s} = {norms[full]:.4e}")

    # Also compare grad norm from boundary_loss alone vs LM loss alone, and check 16x16 vs 64x64 scaling.
    comp.zero_grad()
    x2 = torch.randn(1, 32, 32, 2048, device=device, dtype=torch.bfloat16)
    comp.forward_with_indices(x2)
    comp.last_boundary_loss.backward()
    bl_gn = sum(p.grad.detach().float().pow(2).sum().item() for p in comp.parameters()) ** 0.5
    lm_gn = sum(v ** 2 for v in norms.values()) ** 0.5
    print(f"  total BP grad norm: LM-only={lm_gn:.4e}, boundary_loss-only={bl_gn:.4e}, boundary_loss={comp.last_boundary_loss.item():.4f}")

    scale_norms = {}
    for side in (16, 64):
        comp.zero_grad()
        xs = torch.randn(1, side, side, 2048, device=device, dtype=torch.bfloat16)
        cs, _ = comp.forward_with_indices(xs)
        dummy_lm(cs).float().pow(2).mean().backward()
        scale_norms[side] = sum(p.grad.detach().float().pow(2).sum().item() for p in comp.parameters()) ** 0.5
    scale_ratio = scale_norms[64] / max(scale_norms[16], 1e-12)
    print(f"  resolution scaling: 16x16={scale_norms[16]:.4e}, 64x64={scale_norms[64]:.4e}, ratio={scale_ratio:.2f}x")
    assert scale_ratio < 2.0, f"Gradient norm grew excessively with resolution: {scale_ratio:.2f}x"
    print("  PASS: every parameter (including q/k/v/o/mlp/in_proj/head) receives strictly non-zero, resolution-invariant LM gradient.")


def test_checkpoint_roundtrip(device: torch.device):
    print("[5/6] Testing strict checkpoint save/load (drip_transformer.bin)...")
    comp1 = build_compressor(
        "drip_transformer",
        compression_ratio=0.25,
        hidden_size=2048,
        d_bp=512,
        n_layers=1,
        n_heads=8,
        mlp_ratio=4,
    ).to(device).float().eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = os.path.join(tmpdir, "drip_transformer.bin")
        torch.save({k: v.detach().cpu().clone() for k, v in comp1.named_parameters()}, ckpt)

        comp2 = build_compressor(
            "drip_transformer",
            compression_ratio=0.25,
            hidden_size=2048,
            d_bp=512,
            n_layers=1,
            n_heads=8,
            mlp_ratio=4,
        ).to(device).float().eval()
        comp2.load_drip_transformer_weights(ckpt)

        x = torch.randn(1, 16, 16, 2048, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            o1, i1 = comp1.forward_with_indices(x)
            o2, i2 = comp2.forward_with_indices(x)
        assert torch.equal(i1, i2)
        assert torch.equal(o1, o2)
    print("  PASS: strict checkpoint save/load bit-identical.")


def test_timing_and_flops_2048(device: torch.device):
    print("[6/6] Timing & FlopCounterMode on 64x64 (2048x2048 image, 4096 tokens)...")
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.randn(1, 64, 64, 2048, device=device, dtype=torch.bfloat16)
    for label, method, kw in [
        ("MLP-DRIP 4x", "drip", dict(hidden_size=2048, intermediate_size=4096)),
        ("DRIP-TF 1L d512 4x (SDPA)", "drip_transformer", dict(hidden_size=2048, d_bp=512, n_layers=1, n_heads=8, use_sdpa=True)),
        ("DRIP-TF 1L d512 4x (explicit)", "drip_transformer", dict(hidden_size=2048, d_bp=512, n_layers=1, n_heads=8, use_sdpa=False)),
        ("DRIP-TF v2 1L d512 4x (SDPA)", "drip_transformer", dict(hidden_size=2048, d_bp=512, n_layers=1, n_heads=8, use_sdpa=True, struct_prior="nbr_l2_2d", pool_mode="weighted", train_selection="topk", struct_scale_init=1.5)),
        ("DRIP-TF 2L d512 4x (SDPA)", "drip_transformer", dict(hidden_size=2048, d_bp=512, n_layers=2, n_heads=8, use_sdpa=True)),
    ]:
        comp = build_compressor(method, compression_ratio=0.25, **kw).to(device).eval()
        if method == "drip":
            comp.to(dtype=torch.bfloat16)
        else:
            comp.float()
        n_params = sum(p.numel() for p in comp.parameters())

        # Count FLOPs with explicit attention when applicable
        if method == "drip_transformer":
            saved_sdpa = comp.boundary_predictor.use_sdpa
            comp.boundary_predictor.use_sdpa = False
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            comp.forward_with_indices(x)
        flops_g = fc.get_total_flops() / 2 / 1e9
        if method == "drip_transformer":
            comp.boundary_predictor.use_sdpa = saved_sdpa

        # Warmup + time
        with torch.inference_mode():
            for _ in range(5):
                comp.forward_with_indices(x)
            torch.cuda.synchronize()
            times = []
            for _ in range(20):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                comp.forward_with_indices(x)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        avg_ms = sum(times) / len(times)
        print(f"  {label:32s}: {n_params/1e6:5.2f}M params | {flops_g:6.2f} GFLOPs | {avg_ms:6.2f} ms")


def test_v2_structural_wpool(device: torch.device):
    print("[v2] Testing DRIP-Transformer v2 (nbr_l2_2d prior + topk + weighted_segment_pool)...")
    torch.set_grad_enabled(True)
    torch.manual_seed(11)
    v2_kw = dict(
        compression_ratio=0.25,
        hidden_size=2048,
        d_bp=512,
        n_layers=1,
        n_heads=8,
        mlp_ratio=4,
        struct_prior="nbr_l2_2d",
        pool_mode="weighted",
        train_selection="topk",
        struct_scale_init=1.5,
    )
    comp = build_compressor("drip_transformer", **v2_kw).to(device).float()

    # 1. Exact train-vs-eval parity (zero train-test mismatch) and exact token count on variable grids
    for h, w in [(1, 1), (4, 6), (17, 23), (32, 32)]:
        x = torch.randn(1, h, w, 2048, device=device, dtype=torch.bfloat16)
        expected_k = max(1, min(int(h * w * 0.25), h * w))
        comp.train()
        with torch.no_grad():
            out_tr, idx_tr = comp.forward_with_indices(x)
        comp.eval()
        with torch.no_grad():
            out_ev, idx_ev = comp.forward_with_indices(x)
        assert out_tr.shape == (1, expected_k, 2048)
        assert torch.equal(idx_tr, idx_ev), f"v2 train/eval index mismatch on ({h},{w})"
        # GPU scatter_add_ atomic order can shift fp32 by ~1e-7, crossing a bf16 rounding boundary (1 ULP = 2^-9).
        assert torch.allclose(out_tr.float(), out_ev.float(), atol=1e-2, rtol=1e-2), (
            f"v2 train/eval output mismatch on ({h},{w}): {(out_tr.float() - out_ev.float()).abs().max().item()}"
        )
        assert comp.last_boundary_loss is None
    # Verify exact fp32 train/eval agreement (< 1e-5) without bf16 rounding amplification
    xf = torch.randn(1, 32, 32, 2048, device=device, dtype=torch.float32)
    comp.train()
    with torch.no_grad():
        of_tr, if_tr = comp.forward_with_indices(xf)
    comp.eval()
    with torch.no_grad():
        of_ev, if_ev = comp.forward_with_indices(xf)
    assert torch.equal(if_tr, if_ev)
    assert (of_tr - of_ev).abs().max().item() < 1e-5, f"v2 fp32 train/eval diff: {(of_tr - of_ev).abs().max().item()}"

    # 2. Constant-score weighted_segment_pool matches discrete downsample exactly
    L, D = 128, 64
    h_in = torch.randn(L, 1, D, device=device, dtype=torch.float32)
    b = (torch.rand(1, L, device=device) < 0.25).float()
    b[:, -1] = 1.0
    null = torch.zeros(1, 1, D, device=device)
    y_disc = downsample(b, h_in, null)
    y_wp = weighted_segment_pool(b, torch.zeros(1, L, device=device), h_in, null)
    max_err = (y_disc - y_wp).abs().max().item()
    assert max_err < 1e-5, f"weighted_segment_pool constant-score err={max_err}"

    # 3. Uniform-image NaN safety (all patches identical -> std=0)
    x_unif = torch.ones(1, 8, 8, 2048, device=device, dtype=torch.bfloat16)
    comp.eval()
    with torch.no_grad():
        out_u, idx_u = comp.forward_with_indices(x_unif)
    assert torch.isfinite(out_u).all() and idx_u.numel() == 16

    # 4. LM-loss-only gradients to every Transformer v2 param (except shift-invariant head.bias)
    comp.train()
    comp.zero_grad()
    dummy_lm = nn.Linear(2048, 32, device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 32, 32, 2048, device=device, dtype=torch.bfloat16)
    compressed, idx = comp.forward_with_indices(x)
    assert comp.last_boundary_loss is not None and comp.last_boundary_loss.item() == 0.0
    assert comp.boundary_predictor.last_logits is None  # no stale graph leaked
    lm_loss = dummy_lm(compressed).float().pow(2).mean()
    lm_loss.backward()

    missing = []
    for name, p in comp.named_parameters():
        if name.endswith("head.bias"):
            # Softmax inside weighted_segment_pool is exactly shift-invariant -> dL/d(head.bias) == 0.
            continue
        gn = 0.0 if p.grad is None else p.grad.detach().float().norm().item()
        if not (gn > 0.0 and torch.isfinite(p.grad).all()):
            missing.append((name, gn))
    assert not missing, f"v2 zero/missing grads from LM loss alone: {missing}"
    s_gn = comp.boundary_predictor.struct_scale.grad.abs().item()
    si_gn = comp.boundary_predictor.struct_in_proj.weight.grad.float().norm().item()
    q_gn = comp.boundary_predictor.blocks[0].q_proj.weight.grad.float().norm().item()
    tot_gn = sum(p.grad.detach().float().pow(2).sum().item() for p in comp.parameters() if p.grad is not None) ** 0.5
    print(f"  v2 LM-only grads: total={tot_gn:.4e}, struct_scale={s_gn:.4e}, struct_in_proj={si_gn:.4e}, q_proj={q_gn:.4e}")

    # 5. Resolution-invariance scaling check (16x16 vs 64x64)
    scale_norms = {}
    for side in (16, 64):
        comp.zero_grad()
        xs = torch.randn(1, side, side, 2048, device=device, dtype=torch.bfloat16)
        cs, _ = comp.forward_with_indices(xs)
        dummy_lm(cs).float().pow(2).mean().backward()
        scale_norms[side] = sum(p.grad.detach().float().pow(2).sum().item() for p in comp.parameters() if p.grad is not None) ** 0.5
    ratio = scale_norms[64] / max(scale_norms[16], 1e-12)
    print(f"  v2 resolution scaling: 16x16={scale_norms[16]:.4e}, 64x64={scale_norms[64]:.4e}, ratio={ratio:.2f}x")
    assert ratio < 2.0, f"v2 grad norm grew excessively with resolution: {ratio:.2f}x"

    # 6. Strict checkpoint roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = os.path.join(tmpdir, "drip_transformer.bin")
        torch.save({k: v.detach().cpu().clone() for k, v in comp.named_parameters()}, ckpt)
        comp2 = build_compressor("drip_transformer", **v2_kw).to(device).float().eval()
        comp2.load_drip_transformer_weights(ckpt)
        comp.eval()
        with torch.no_grad():
            o1, i1 = comp.forward_with_indices(x)
            o2, i2 = comp2.forward_with_indices(x)
        for (k1, p1), (k2, p2) in zip(comp.named_parameters(), comp2.named_parameters()):
            assert k1 == k2 and torch.equal(p1, p2), f"param mismatch on {k1}"
        assert torch.equal(i1, i2) and torch.allclose(o1.float(), o2.float(), atol=1e-2, rtol=1e-2)
    print("  PASS: DRIP-Transformer v2 train/eval parity, wpool exactness, LM grads, resolution scaling, strict ckpt.")


def test_real_neo_2b_lm_gradient(device: torch.device, model_path: str, v2: bool = False):
    print(f"[NEO] Testing real NEO-2B-SFT forward + backward ({'v2' if v2 else 'v1'}, boundary_loss_weight=0.0)...")
    from transformers import AutoTokenizer
    from vlmeval.vlm.neo.local_models.configuration_neo_chat import NEOChatConfig
    from vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel
    from vlmeval.VLMTrainKit.neo.data.constants import ALL_SPECIAL_TOKEN_LIST, IMG_CONTEXT_TOKEN, IMG_START_TOKEN
    # vlmeval/vlm/__init__.py globally calls torch.set_grad_enabled(False) at import time.
    torch.set_grad_enabled(True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, add_eos_token=False, trust_remote_code=True, use_fast=False)
    tokenizer.add_tokens(ALL_SPECIAL_TOKEN_LIST, special_tokens=True)

    config = NEOChatConfig.from_pretrained(model_path)
    config.vision_config.vtc_method = "drip_transformer"
    config.vision_config.compression_ratio = 0.25
    config.vision_config.drip_temperature = 0.5
    config.vision_config.drip_tf_dim = 512
    config.vision_config.drip_tf_layers = 1
    config.vision_config.drip_tf_heads = 8
    config.vision_config.drip_tf_mlp_ratio = 4
    if v2:
        config.vision_config.drip_tf_struct_prior = "nbr_l2_2d"
        config.vision_config.drip_tf_pool_mode = "weighted"
        config.vision_config.drip_tf_train_selection = "topk"
        config.vision_config.drip_tf_struct_scale_init = 1.5
    config.vision_config.boundary_loss_weight = 0.0  # PURE LM LOSS ONLY

    model = NEOChatModel.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to(device)
    model.compressor.float()
    model.compressor.reset_parameters()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)

    for p in model.parameters():
        p.requires_grad = False
    model.compressor.requires_grad_(True)
    model.train()

    # Synthetic 1-image training sample: grid_hw = (16, 16) patches -> native 8x8 = 64 visual tokens
    h_p, w_p = 16, 16
    n_native = (h_p // 2) * (w_p // 2)
    pixel_values = [torch.randn(h_p * w_p, 3 * 16 * 16, device=device, dtype=torch.bfloat16)]
    image_grid_hw = [torch.tensor([[h_p, w_p]], device=device, dtype=torch.long)]

    img_end_id = tokenizer.convert_tokens_to_ids("</img>")
    prompt_ids = tokenizer.encode("Describe:", add_special_tokens=False)
    answer_ids = tokenizer.encode("A synthetic image.", add_special_tokens=False)
    seq = [model.img_start_token_id] + [model.img_context_token_id] * n_native + [img_end_id] + prompt_ids + answer_ids
    input_ids = torch.tensor([seq], device=device, dtype=torch.long)
    labels = torch.full((len(seq),), -100, device=device, dtype=torch.long)
    labels[-len(answer_ids) :] = torch.tensor(answer_ids, device=device, dtype=torch.long)
    indexes = torch.arange(len(seq), device=device, dtype=torch.long)
    seq_boundaries = torch.tensor([0, len(seq)], device=device, dtype=torch.long)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            input_ids=input_ids,
            indexes=indexes,
            labels=labels,
            pixel_values=pixel_values,
            seq_boundaries=seq_boundaries,
            image_grid_hw=image_grid_hw,
        )
    assert torch.isfinite(out.loss), f"Non-finite NEO LM loss: {out.loss}"
    out.loss.backward()

    zero_params = []
    for name, p in model.compressor.named_parameters():
        if v2 and name.endswith("head.bias"):
            continue
        gn = 0.0 if p.grad is None else p.grad.detach().float().norm().item()
        if not (gn > 0.0 and torch.isfinite(p.grad).all()):
            zero_params.append((name, gn))
    assert not zero_params, f"Zero/missing grads from real NEO-2B LM loss: {zero_params}"
    total_gn = sum(p.grad.detach().float().pow(2).sum().item() for p in model.compressor.parameters() if p.grad is not None) ** 0.5
    q_gn = model.compressor.boundary_predictor.blocks[0].q_proj.weight.grad.float().norm().item()
    k_gn = model.compressor.boundary_predictor.blocks[0].k_proj.weight.grad.float().norm().item()
    v_gn = model.compressor.boundary_predictor.blocks[0].v_proj.weight.grad.float().norm().item()
    extra = ""
    if v2:
        s_gn = model.compressor.boundary_predictor.struct_scale.grad.abs().item()
        si_gn = model.compressor.boundary_predictor.struct_in_proj.weight.grad.float().norm().item()
        extra = f", struct_scale={s_gn:.4e}, struct_in_proj={si_gn:.4e}"
    print(f"  REAL NEO-2B ({'v2' if v2 else 'v1'}) LM loss = {out.loss.item():.4f} | total BP grad norm = {total_gn:.4e} | q={q_gn:.4e}, k={k_gn:.4e}, v={v_gn:.4e}{extra}")
    print("  PASS: real NEO-2B-SFT LM loss delivers non-zero gradients to every Transformer BP layer.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-neo", action="store_true", help="also run real NEO-2B-SFT LM gradient flow test")
    ap.add_argument("--v2", action="store_true", help="run real NEO-2B gradient flow test on v2 config")
    ap.add_argument("--model-path", default="Paranioar/NEO1_0-2B-SFT")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    # vlmeval/vlm/__init__.py globally calls torch.set_grad_enabled(False) at import time.
    torch.set_grad_enabled(True)
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")

    test_shapes_and_counts(device)
    test_diff_downsample_matches_downsample(device)
    test_sdpa_vs_explicit_consistency(device)
    test_lm_loss_only_gradients(device)
    test_checkpoint_roundtrip(device)
    test_v2_structural_wpool(device)
    test_timing_and_flops_2048(device)
    if args.with_neo:
        test_real_neo_2b_lm_gradient(device, args.model_path, v2=args.v2)
    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
