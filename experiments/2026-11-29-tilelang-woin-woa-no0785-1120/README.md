# TileLang Kernel Precision Alignment (`arm2-woin-woa`: Revert `0785` BF16 Round + Direct FP32→MXFP8 in `WO-A` & `wo_input`)

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

> **Status note**: Built and verified end-to-end on **`spark-ds41f:1120`** (4-node TP4 ring on GB10). Because `spark-ds41f:1126` (`candidate-74`) modified `tilelang/gemm.py` (`0835`), `tilelang/sparse_mla.py` (`0840`), and `tilelang/moe.py` (`0858`/`0865`), these patches are archived here against `1120` as a reference experiment pending rebase and GB10 silicon re-qualification on `1126`.

## 1. Why This Change Is Needed (Problem & Root Cause)

Bisecting the `0.53–1.34 nat` forward-distribution drift between `spark-ds41f:1120` and official `api.deepseek.com` (running official `DeepInfer` / `tile_kernels`) across 23 non-saturated probes and a 40-layer 5-arm GB10 GPU ablation isolated **three extra intermediate BF16 truncations** in the TileLang kernels:

1. **`tilelang/moe.py` (patch `0785`, PR #1030)**:
   - Patch `0785` inserted an extra `FP32 -> BF16 -> FP32` round inside `moe_swiglu_cast` and the long-prefill fused SwiGLU epilogue to match the offline PyTorch reference `Expert.forward`.
   - However, official `DeepInfer` (`mlp.py` -> `tile_kernels.quant.swiglu_forward_and_per_token_cast`) computes `amax` and MXFP8 `e4m3fn` directly from FP32 without intermediate BF16 rounding. That single extra round flips `85.5%–88.3%` of routed MoE BF16 outputs per layer (`rel_l1 = 1.26%–1.63%` per layer across 40 layers).
2. **`tilelang/gemm.py` (`WO-A -> WO-B`)**:
   - Both `splitk_reduce_cast` (WO-A decode) and `fp8w_bf16_gemm_cast` (WO-A prefill) truncated the FP32 WO-A output tile to BF16 before `_reference_cast` to MXFP8, whereas official `DeepInfer` (`use_fp8_einsum_output=True`) quantizes FP32 directly.
3. **`tilelang/sparse_mla.py` (`wo_input`)**:
   - Both `extend_body` and `decode_body` truncated `acc_o * L` to BF16 before inverse RoPE and MXFP8 roundtrip, whereas official `DeepInfer` (`fused_norm_rope_attn_rope_cast`) runs inverse RoPE and MXFP8 quantization directly in FP32.
   - Combined (`wo_input` + `WO-A`), the extra BF16 rounds changed **`39.08%`** of `WO-B` FP8 input bytes (`wob_rel_l1 = 3.306%`).

### Why Shared-Expert `activation.py` Was Intentionally Left Untouched
A 40-layer 8-arm ablation comparing `arm2-woin-woa` (keeping `activation.py` untouched) vs `arm4-all-di` (also removing BF16 rounding in shared-expert `activation.py`) proved that modifying `activation.py` systematically pushed `M2` positive (`+2.74σ` / `+3.78σ`), degraded multi-resolution vision KL `8–9x` (`D3/D4`), and inflated 3D coding output by `+3,600` tokens. Keeping `activation.py` untouched achieved the best parity across every dimension.

---

## 2. What the Modification Does

Three surgical TileLang patches (for `spark-ds41f:1120` vLLM tree):

1. **`vllm/0001-revert-0785-moe-swiglu-cast-bf16-round.patch`** (`vllm/models/deepseek_v4_1/tilelang/moe.py`, `+2 / -5` lines):
   - Drops the two extra `FP32 -> BF16 -> FP32` casts in the long-prefill fused SwiGLU epilogue and decode `moe_swiglu_cast`, aligning bit-for-bit with `tile_kernels.quant.swiglu_forward_and_per_token_cast`.
2. **`vllm/0002-woa-fp32-direct-mxfp8-gemm.patch`** (`vllm/models/deepseek_v4_1/tilelang/gemm.py`, `+30 / -7` lines):
   - Adds `@T.macro _reference_roundtrip_fp32_to_output` for direct FP32 -> MXFP8 -> exact BF16 output without intermediate BF16 truncation.
   - Removes the 2-line BF16 cast before `_reference_cast` in `splitk_reduce_cast` (WO-A decode) and keeps `C_shared` in `T.float32` in `fp8w_bf16_gemm_cast` (WO-A prefill).
3. **`vllm/0003-wo-input-fp32-direct-mxfp8-sparse-mla.patch`** (`vllm/models/deepseek_v4_1/tilelang/sparse_mla.py`, `+44 / -16` lines):
   - Adds `@T.macro wo_input_fp32_to_output` (pure-FP32 attention output -> FP32 inverse RoPE -> direct MXFP8 output).
   - In `extend_body`, aliases already-dead `Q_shared` (`Q_f32_lo`) and `KV_shared` (`KV_f32_hi`) via `T.view` (**`0 B` extra shared memory**, staying strictly within SM121's `99 KiB` shared-memory limit).
   - In `decode_body`, upgrades `O_shared` from `1 KiB` BF16 to `2 KiB` FP32 and calls the same macro.

---

## 3. Measured Effects (GB10 Silicon Gate + 4-Node TP4 `1120` vs Official `api.deepseek.com`)

### 3.1 GB10 Silicon Bit-Exactness & Micro-Latency
- **`gemm.py` WO-A**: `decode` vs `prefill` vs PyTorch FP32 reference = **`0` FP8 byte diffs / `0` UE8M0 scale diffs** (`4.22 us` / `63.0 us`).
- **`sparse_mla.py` `wo_input`**: `extend` vs `decode` on `block_H=16` & `block_H=32` = **`0` bit diffs**; `rel_l1` vs pure FP32 reference dropped **`2.5x`** (`0.003146 -> 0.001263`); kernel latency **`9.36 us`** vs baseline `9.41 us` (**0% slowdown**).

### 3.2 Live 4-Node TP4 Distribution & E2E Benchmark (`1120` 5-Arm Comparison vs Official `api.deepseek.com`)
Receipts: `runs/eval-arm2-m1m5-dist-2026-11-27.txt`, `runs/eval-arm2-nonsat-2026-11-27.txt`, `runs/eval-arm2-t304-2026-11-27.txt`.

| Metric | Baseline `1120` | Arm A (`no0785`) | Arm 4 (`+act+wo`) | **`arm2-woin-woa`** | Official `api.deepseek.com` |
| --- | --- | --- | --- | --- | --- |
| **M1–M5 Mean `KL_ens` (`N=22/30` pool)** | `0.09–0.12` | `0.06826` | `0.05397` | **`0.05354` (#1)** | Self-variance baseline |
| **M1–M5 inside Official 95% CI / < P95** | `1/5` | `1/5` / `4/5` | `3/5` / `5/5` | **`5/5` 95% CI & `5/5` < P95** | Reference |
| **M2 `KL_ens` / z-score** | Flipped | `0.1783` | `0.1362 (+2.74σ)` | **`0.06115 (+0.62σ)` (`-2.9x`)** | P95 `0.1553` |
| **23-probe Multi-Res Vision `D_VIS` (`N=10`)** | `0.02525` | `0.03566` | `0.05988` | **`0.02105` (#1, `-2.8x` vs Arm4)** | `0.01072` self |
| **23-probe `32K` / `160K` KL (`N=10`)** | `0.1262 / 0.0747` | `0.0177 / 0.0182` | `0.0398 / 0.0000` | **`0.00712` (#1) / `0.02136` (`-3.5x`)** | `0.0165` group self |
| **3D `T3_04 48K` Auto `geo_audit` / Roof Defects** | `1/5` (floating roof) | `4/5` (`1/5` shifted) | `2/8` (`6/8` open wall) | **`4/5 (80%)` / `0/5` roof defects** | `10/15 (66.7%)` / `0/15` |
| **`T3_04 48K` Mean Output Tokens** | `25,389` | `22,395` | `25,993` (`+3.6K`) | **`22,876` (0% inflation)** | `~22,800` |
| **Decode Speed & DSpark Acceptance** | `~97 tok/s` / `~68%` | `~97 tok/s` | `97.1 tok/s` / `68.0%` | **`~97 tok/s` / `70.06%` (`3.55` tok/step)** | Cloud |

---

## 4. Side Effects, Trade-offs & Limitations

- **Throughput / latency**: **Zero slowdown** (`sparse_mla` `9.36 us` vs `9.41 us`; single-stream decode `~97 tok/s`; `R=8` pure decode `211.2 tok/s` vs `210.0 tok/s` `1120` reference; `0` preemptions, `0` sink fallthroughs over `116,146` tokens).
- **Shared memory & VRAM**: `extend_body` adds **`0 B`** shared memory; `decode_body` adds `1 KiB` (`1 -> 2 KiB` `O_shared`); host `MemAvailable` held steady at `14–16 GiB` across all 4 nodes.
- **Determinism gate (intentional shift)**: Removing intermediate BF16 truncation intentionally shifts logits away from `1120` toward `DeepInfer` / `api.deepseek.com` (self-repeat determinism remains `KL = 0.000000` across all 5 M1–M5 and 23/23 matrix probes).
- **Not yet rebased to `spark-ds41f:1126`**: Patches `0835` (`WO-A`), `0840` (`sparse_mla`), and `0858`/`0865` (`moe.py`) in `1126` touched these same kernels. Rebase + fresh GB10 silicon verification is required before applying on `1126`.

---

## 5. Quality and Safety Gates

- `spark-ds41f:1120` 4-node soak: `0` errors, `0` preemptions, `0` sink fallthroughs, `self_kl = 0.000000`, `5/5` M1–M5 inside Official 95% CI, and `R=8` pure decode `211.2 tok/s`.
- Pending rebase & 2-boot qualification against `spark-ds41f:1126` (`0835`/`0840`/`0858`/`0865`).
