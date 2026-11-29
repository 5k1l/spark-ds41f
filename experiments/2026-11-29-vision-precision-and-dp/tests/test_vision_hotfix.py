"""GPU precision & latency benchmark for vision.py hotfix (fast_math=False + exact _swiglu)
plus TP1 vs TP4 sharding error measurement on 32-layer DeepSeek-V4.1 ViT."""

import importlib.util
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

DEVICE = "cuda"


def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    exp = torch.floor(torch.log2(x.abs().clamp_min(2.0**-126)))
    return torch.exp2(exp - 7)


def rel_rms(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.double() - ref).norm() / ref.norm()).item()


def max_ulps(out: torch.Tensor, ref: torch.Tensor, floor) -> float:
    return ((out.double() - ref).abs() / (bf16_ulp(ref) + floor)).max().item()


def attn64(qkv: torch.Tensor, heads: int) -> torch.Tensor:
    rows, hidden = qkv.shape[0], qkv.shape[1] // 3
    q, k, v = (t.double().reshape(rows, heads, hidden // heads) for t in qkv.split(hidden, -1))
    scores = torch.einsum("thd,shd->hts", q, k) * (hidden // heads) ** -0.5
    return torch.einsum("hts,shd->thd", scores.softmax(-1), v).reshape(rows, hidden)


def main():
    from tile_kernels.quant import swiglu_forward
    import vllm.models.deepseek_v4_1.tilelang.vision as orig_v

    # Load patched vision.py under a separate module name so we can A/B side-by-side!
    patched_v = load_mod("_patched_vision", "/tmp/vision_test/vision.py")

    # 1. Inspect generated CUDA for patched kernels
    k_attn_orig = orig_v.attention_kernel(16, 64, **orig_v.ATTENTION_TILE)
    k_attn_new = patched_v.attention_kernel(16, 64, **patched_v.ATTENTION_TILE)
    k_sw_orig = orig_v.swiglu_linear_kernel(2816, 1024, **orig_v.SWIGLU_TILE)
    k_sw_new = patched_v.swiglu_linear_kernel(2816, 1024, **patched_v.SWIGLU_TILE)
    k_gemv_new = patched_v.gemv_kernel(2 * 2816, 1024, "swiglu")

    src_sw_new = k_sw_new.get_kernel_source()
    src_attn_new = k_attn_new.get_kernel_source()
    print("=== CUDA SOURCE CHECKS ===")
    print("swiglu_new has __expf:", "__expf" in src_sw_new, "has expf:", "expf(" in src_sw_new)
    print("gemv_swiglu_new has __expf:", "__expf" in k_gemv_new.get_kernel_source(), "has expf:", "expf(" in k_gemv_new.get_kernel_source())
    print("attn_new pass_configs:", patched_v.attention_kernel.pass_configs)
    print("attn_orig pass_configs:", orig_v.attention_kernel.pass_configs)

    # 2. SwiGLU accuracy vs Official tile_kernels.quant.swiglu_forward AND FP64!
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    rows = 300
    a = (torch.randn(rows, 1024, generator=gen, device=DEVICE) / math.sqrt(1024)).bfloat16()
    w = (torch.randn(2 * 2816, 1024, generator=gen, device=DEVICE) / math.sqrt(1024)).bfloat16()
    # Compute exact gate_up from linear_kernel so we isolate ONLY _swiglu epilogue error
    k_lin = orig_v.linear_kernel(2 * 2816, 1024, False, False, **orig_v.LINEAR_TILE)
    gate_up = torch.empty(rows, 2 * 2816, dtype=torch.bfloat16, device=DEVICE)
    k_lin(a, w, gate_up)

    ref_tk = swiglu_forward(gate_up, "bf16")
    g64, u64 = gate_up.double().chunk(2, -1)
    ref_fp64 = (F.silu(g64) * u64)

    out_sw_orig = torch.empty(rows, 2816, dtype=torch.bfloat16, device=DEVICE)
    out_sw_new = torch.empty(rows, 2816, dtype=torch.bfloat16, device=DEVICE)
    k_sw_orig(a, w, out_sw_orig)
    k_sw_new(a, w, out_sw_new)
    torch.cuda.synchronize()

    print("\n=== SWIGLU EPILOGUE (300 x 2816) ===")
    for label, out in [("orig (__expf + bf16 silu)", out_sw_orig), ("patched (expf + fp32 silu)", out_sw_new)]:
        diff_tk = (out.view(torch.int16) != ref_tk.view(torch.int16)).sum().item()
        print(
            f"  {label:28s}: vs tile_kernels diff_bits={diff_tk}/{out.numel()} ({diff_tk/out.numel():.4%}), "
            f"vs FP64 rel_rms={rel_rms(out, ref_fp64):.6e}"
        )

    # 3. Attention accuracy & latency (rows = 77, 300, 576, 1024)
    print("\n=== ATTENTION KERNEL (16 heads x 64) ===")
    for r in (77, 300, 576, 1024):
        qkv = (2.0 * torch.randn(r, 3 * 1024, generator=gen, device=DEVICE)).bfloat16()
        ref = attn64(qkv, 16)
        floor = 2.0**-12 * ref.square().mean().sqrt()
        o_orig = torch.empty(r, 1024, dtype=torch.bfloat16, device=DEVICE)
        o_new = torch.empty(r, 1024, dtype=torch.bfloat16, device=DEVICE)
        # Warmup + time
        k_attn_orig(qkv, o_orig)
        k_attn_new(qkv, o_new)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            k_attn_orig(qkv, o_orig)
        torch.cuda.synchronize()
        ms_orig = (time.perf_counter() - t0) * 1000 / 20
        t0 = time.perf_counter()
        for _ in range(20):
            k_attn_new(qkv, o_new)
        torch.cuda.synchronize()
        ms_new = (time.perf_counter() - t0) * 1000 / 20
        print(
            f"  rows={r:4d}: orig rel={rel_rms(o_orig, ref):.4e} ulp={max_ulps(o_orig, ref, floor):5.2f} ({ms_orig:.3f}ms) | "
            f"new rel={rel_rms(o_new, ref):.4e} ulp={max_ulps(o_new, ref, floor):5.2f} ({ms_new:.3f}ms)"
        )

    # 4. Also test GEMV swiglu (rows = 5 <= GEMV_ROWS)
    a5 = a[:5].contiguous()
    k_lin5 = orig_v.gemv_kernel(2 * 2816, 1024, "none")
    gu5 = torch.empty(5, 2 * 2816, dtype=torch.bfloat16, device=DEVICE)
    k_lin5(a5, w, gu5)
    ref_tk5 = swiglu_forward(gu5, "bf16")
    out_gemv_new = torch.empty(5, 2816, dtype=torch.bfloat16, device=DEVICE)
    k_gemv_new(a5, w, out_gemv_new)
    torch.cuda.synchronize()
    diff5 = (out_gemv_new.view(torch.int16) != ref_tk5.view(torch.int16)).sum().item()
    print(f"\n=== GEMV SWIGLU (5 x 2816) === vs tile_kernels diff_bits={diff5}/{out_gemv_new.numel()}")

    # 5. Full 32-layer ViT error comparison (TP1 orig vs TP1 patched vs TP4 patched) against Official FP64!
    print("\n=== FULL 32-LAYER VIT (1024 dim, 16 heads, 2816 inter, 15x24=360 patches) ===")
    H, W = 15, 24
    N = H * W
    patches = (torch.randn(N, 588, generator=gen, device=DEVICE)).bfloat16()
    w_pad = orig_v.pad_columns_kernel(588, 640)
    k_patch = orig_v.linear_kernel(1024, 640, True, False, **orig_v.LINEAR_TILE)
    k_norm0 = orig_v.add_norm_kernel(1024, False, orig_v.EPS)
    k_addnorm = orig_v.add_norm_kernel(1024, True, orig_v.EPS)
    k_rope = orig_v.rope_qkv_kernel(16, 64)
    k_qkv = orig_v.linear_kernel(3072, 1024, True, False, **orig_v.LINEAR_TILE)
    k_wo = orig_v.linear_kernel(1024, 1024, True, False, **orig_v.LINEAR_TILE)
    k_mlp2 = orig_v.linear_kernel(1024, 2816, False, False, **orig_v.LINEAR_TILE)
    # TP4 shard kernels
    k_qkv_tp4 = orig_v.linear_kernel(3 * 256, 1024, True, False, **orig_v.LINEAR_TILE)
    k_rope_tp4 = orig_v.rope_qkv_kernel(4, 64)
    k_attn_tp4_orig = orig_v.attention_kernel(4, 64, **orig_v.ATTENTION_TILE)
    k_attn_tp4_new = patched_v.attention_kernel(4, 64, **patched_v.ATTENTION_TILE)
    k_wo_tp4 = orig_v.linear_kernel(1024, 256, True, False, **orig_v.LINEAR_TILE)
    k_sw_tp4_orig = orig_v.swiglu_linear_kernel(704, 1024, **orig_v.SWIGLU_TILE)
    k_sw_tp4_new = patched_v.swiglu_linear_kernel(704, 1024, **patched_v.SWIGLU_TILE)
    k_mlp2_tp4 = orig_v.linear_kernel(1024, 704, False, False, **orig_v.LINEAR_TILE)

    # Build 32 layers of realistic weights
    def rand_w(o, i):
        return (torch.randn(o, i, generator=gen, device=DEVICE) / math.sqrt(i)).bfloat16()
    def rand_b(o):
        return (0.05 * torch.randn(o, generator=gen, device=DEVICE)).bfloat16()
    def rand_n(d):
        return (1.0 + 0.05 * torch.randn(d, generator=gen, device=DEVICE)).bfloat16()

    pw, pb = rand_w(1024, 588), rand_b(1024)
    layers = [
        dict(
            n1=rand_n(1024), qkv_w=rand_w(3072, 1024), qkv_b=rand_b(3072),
            wo_w=rand_w(1024, 1024), wo_b=rand_b(1024),
            n2=rand_n(1024), w1=rand_w(5632, 1024), w2=rand_w(1024, 2816),
        )
        for _ in range(32)
    ]
    fn = rand_n(1024)
    inv = (1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))).to(DEVICE)

    # FP64 reference (Official DeepInfer math: exact silu*up single bf16 round!)
    def run_fp64():
        hpos = torch.arange(H, device=DEVICE)[:, None].expand(H, W)
        wpos = torch.arange(W, device=DEVICE)[None, :].expand(H, W)
        ang = (torch.stack((hpos, wpos), -1).reshape(-1, 2, 1).double() * inv.double()).flatten(1)[:, None]
        cos, sin = ang.cos(), ang.sin()
        def rot(t):
            a1, a2 = t.chunk(2, -1)
            return torch.cat((a1 * cos - a2 * sin, a2 * cos + a1 * sin), -1).bfloat16().double()
        def norm64(x, w):
            return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.double()).bfloat16().double()
        x = (patches.double() @ pw.double().T + pb.double()).bfloat16().double()
        for L in layers:
            xn = norm64(x, L["n1"])
            qkv = (xn @ L["qkv_w"].double().T + L["qkv_b"].double()).bfloat16().double()
            q, k, v = (t.reshape(N, 16, 64) for t in qkv.chunk(3, -1))
            sc = torch.einsum("thd,shd->hts", rot(q), rot(k)) * (64 ** -0.5)
            att = torch.einsum("hts,shd->thd", sc.softmax(-1), v).bfloat16().double().reshape(N, 1024)
            bo = (att @ L["wo_w"].double().T + L["wo_b"].double()).bfloat16().double()
            x = (x + bo).bfloat16().double()
            xn2 = norm64(x, L["n2"])
            gu = (xn2 @ L["w1"].double().T).bfloat16().double()
            g, u = gu.chunk(2, -1)
            act = (F.silu(g) * u).bfloat16().double()
            bm = (act @ L["w2"].double().T).bfloat16().double()
            x = (x + bm).bfloat16().double()
        return norm64(x, fn)

    ref32 = run_fp64()

    def run_tl(use_patched: bool, tp: int):
        p_pad = torch.empty(N, 640, dtype=torch.bfloat16, device=DEVICE)
        pw_pad = torch.empty(1024, 640, dtype=torch.bfloat16, device=DEVICE)
        w_pad(patches, p_pad)
        w_pad(pw, pw_pad)
        state = torch.empty(N, 1024, dtype=torch.bfloat16, device=DEVICE)
        resid = torch.empty_like(state)
        normed = torch.empty_like(state)
        branch = torch.empty_like(state)
        k_patch(p_pad, pw_pad, pb, state)
        k_norm0(state, layers[0]["n1"], normed)
        k_att = (k_attn_tp4_new if use_patched else k_attn_tp4_orig) if tp == 4 else (k_attn_new if use_patched else k_attn_orig)
        k_sw = (k_sw_tp4_new if use_patched else k_sw_tp4_orig) if tp == 4 else (k_sw_new if use_patched else k_sw_orig)
        for idx, L in enumerate(layers):
            if tp == 1:
                qkv = torch.empty(N, 3072, dtype=torch.bfloat16, device=DEVICE)
                att = torch.empty(N, 1024, dtype=torch.bfloat16, device=DEVICE)
                k_qkv(normed, L["qkv_w"], L["qkv_b"], qkv)
                k_rope(qkv, inv, W)
                k_att(qkv, att)
                k_wo(att, L["wo_w"], L["wo_b"], branch)
            else:
                partials = []
                for r in range(4):
                    qkv_w = torch.cat([L["qkv_w"][p * 1024 + r * 256 : p * 1024 + (r + 1) * 256] for p in range(3)], 0).contiguous()
                    qkv_b = torch.cat([L["qkv_b"][p * 1024 + r * 256 : p * 1024 + (r + 1) * 256] for p in range(3)], 0).contiguous()
                    wo_w = L["wo_w"][:, r * 256 : (r + 1) * 256].contiguous()
                    wo_b = L["wo_b"] if r == 0 else torch.zeros_like(L["wo_b"])
                    qkv = torch.empty(N, 768, dtype=torch.bfloat16, device=DEVICE)
                    att = torch.empty(N, 256, dtype=torch.bfloat16, device=DEVICE)
                    lb = torch.empty(N, 1024, dtype=torch.bfloat16, device=DEVICE)
                    k_qkv_tp4(normed, qkv_w, qkv_b, qkv)
                    k_rope_tp4(qkv, inv, W)
                    k_att(qkv, att)
                    k_wo_tp4(att, wo_w, wo_b, lb)
                    partials.append(lb.float())
                branch = (((partials[0] + partials[1]) + partials[2]) + partials[3]).bfloat16()
            k_addnorm(state, branch, L["n2"], resid, normed)
            if tp == 1:
                act = torch.empty(N, 2816, dtype=torch.bfloat16, device=DEVICE)
                k_sw(normed, L["w1"], act)
                k_mlp2(act, L["w2"], branch)
            else:
                partials = []
                for r in range(4):
                    w1_s = torch.cat([L["w1"][p * 2816 + r * 704 : p * 2816 + (r + 1) * 704] for p in range(2)], 0).contiguous()
                    w2_s = L["w2"][:, r * 704 : (r + 1) * 704].contiguous()
                    act = torch.empty(N, 704, dtype=torch.bfloat16, device=DEVICE)
                    lb = torch.empty(N, 1024, dtype=torch.bfloat16, device=DEVICE)
                    k_sw(normed, w1_s, act)
                    k_mlp2_tp4(act, w2_s, lb)
                    partials.append(lb.float())
                branch = (((partials[0] + partials[1]) + partials[2]) + partials[3]).bfloat16()
            next_n = layers[idx + 1]["n1"] if idx + 1 < 32 else fn
            k_addnorm(resid, branch, next_n, state, normed)
        return normed

    for label, patched, tp in [
        ("CURRENT (orig vision.py, TP4)", False, 4),
        ("FIX-1   (patched vision.py, TP4)", True, 4),
        ("FIX-2   (orig vision.py, TP1/DP)", False, 1),
        ("FIX-1+2 (patched vision.py, TP1/DP)", True, 1),
    ]:
        out = run_tl(patched, tp)
        torch.cuda.synchronize()
        print(f"  {label:38s}: rel_rms={rel_rms(out, ref32):.6e}, max_abs={(out.double()-ref32).abs().max().item():.5f}")


if __name__ == "__main__":
    main()
