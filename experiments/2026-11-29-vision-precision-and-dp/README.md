# Align TileLang ViT `_swiglu` with Official `tile_kernels`, Disable Attention `fast_math`, and Benchmark `--mm-encoder-tp-mode data`

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

## 1. Why This Change Is Needed (Problem & Root Cause)

Auditing DeepSeek-V4.1's TileLang vision encoder (`vllm/models/deepseek_v4_1/tilelang/vision.py`) on GB10 against DeepSeek's official `tile_kernels.quant.swiglu_forward` and FP64 references revealed three compounding sources of multimodal precision loss (and unnecessary multi-image serialization):

1. **SwiGLU double-rounding + `__expf` approximation (`26.34%` BF16 bit mismatch)**:
   - `vision.py:_swiglu` computed `bf16(bf16(g * (1 / (1 + __expf(-g)))) * u)` — using fast-approximation `__expf` **and** an extra intermediate BF16 round on `silu` before multiplying by `u`.
   - DeepSeek's official `tile_kernels.quant.swiglu_forward` computes accurate FP32 `(g / (1 + expf(-g))) * u` and rounds once to BF16.
   - Measured on GB10 (`300 x 2816`), the mismatch produced **`222,510 / 844,800` (`26.34%`) differing BF16 elements** vs `tile_kernels` and inflated FP64 `rel_rms` error by `+42.8%` (`2.3689e-3` vs `1.6593e-3`).
2. **ViT attention fast-math (`TL_ENABLE_FAST_MATH: True`)**:
   - `vision.py:attention_kernel` compiled with `--use_fast_math` across all 32 ViT layers despite negligible speed savings (`0.003–0.005 ms/layer`).
3. **TP4 sharding overhead & reduction-order drift on the small ViT encoder**:
   - Under default TP4 sharding, each image runs 64 cross-rank BF16 all-reduces across 32 ViT layers (adding TP4 reduction-order rounding drift vs FP64) and serializes multi-image batches across ranks instead of encoding distinct images in parallel via `--mm-encoder-tp-mode data`.

---

## 2. What the Modification Does

1. **Kernel precision patch** — `vllm/0001-fix-dsv41-vision-disable-fast-math-align-swiglu.patch` (`+7 / -7` lines in `vllm/models/deepseek_v4_1/tilelang/vision.py`, verified `--fuzz=0` on `spark-ds41f-1126`):
   - `_swiglu`: replace `__expf` + intermediate BF16 `silu` rounding with accurate FP32 `T.ieee_fdiv(g, T.ieee_add(T.float32(1), T.exp(-g)))`, multiply by `u` in FP32, and round once to BF16 — matching official `tile_kernels` bit-for-bit.
   - `attention_kernel`: change `TL_ENABLE_FAST_MATH: True` -> `False`.
2. **Optional deployment flag** — `--mm-encoder-tp-mode data`:
   - Runs full-width ViT data-parallel across ranks (each rank encodes whole images without 64 cross-rank ViT all-reduces).
   - **Independent of the kernel patch**: the `+7 / -7` `vision.py` precision fix can be adopted standalone with zero memory change, or paired with `--mm-encoder-tp-mode data` for the lowest 32-layer error and parallel multi-image throughput.

---

## 3. Measured Effects (GB10 GPU Kernel + 32-Layer ViT 2x2 Ablation + Live 4-Node E2E)

### 3.1 GB10 Kernel & Full 32-Layer ViT 2x2 Ablation
Test script: `tests/test_vision_hotfix.py`, raw receipt: `runs/vision-kernel-ablation-2026-11-26.txt`.

| Kernel / Benchmark | Original (`__expf` + BF16 silu + `fast_math=True`) | Patched (`expf` + FP32 silu + `fast_math=False`) | Delta |
| --- | --- | --- | --- |
| **ViT SwiGLU (`300 x 2816`)** vs `tile_kernels` | `222,510 / 844,800` mismatches (**`26.34%`**) | **`0 / 844,800` (`0.0000%`, bit-identical)** | Eliminated 100% of bit drift |
| **ViT SwiGLU (`300 x 2816`)** vs FP64 | `rel_rms = 2.3689e-3` | **`rel_rms = 1.6593e-3`** | **`-30.0%` RMS error** |
| **ViT GEMV SwiGLU (`5 x 2816`)** vs `tile_kernels` | Mismatched (`__expf` + double round) | **`0 / 14,080` (`0.0000%`, bit-identical)** | Bit-identical |
| **ViT Attention (`576` patches, 16h x 64)** | `0.143 ms` | `0.146 ms` | `+0.003 ms` |
| **ViT Attention (`1024` patches, 16h x 64)** | `0.185 ms` | `0.190 ms` | `+0.005 ms` |

**Full 32-Layer ViT (`1024` dim, `16` heads, `2816` inter, `15 x 24 = 360` patches) vs FP64:**

| Arm | `rel_rms` vs FP64 | `max_abs` vs FP64 |
| --- | ---: | ---: |
| `CURRENT` (orig `vision.py`, TP4) | `2.4440e-2` | `0.14062` |
| `FIX-1` (patched `vision.py`, TP4) | `2.3812e-2` (`-2.6%`) | `0.14062` |
| `FIX-2` (orig `vision.py`, TP1 / DP) | `2.3711e-2` (`-3.0%`) | `0.14062` |
| **`FIX-1+2` (patched `vision.py`, TP1 / DP)** | **`2.3121e-2` (`-5.4%`)** | **`0.13379` (`-4.9%`)** |

### 3.2 Live 4-Node Multimodal Verification & Official `api.deepseek.com` Comparison
- **Multi-image scaling under `--mm-encoder-tp-mode data`** (recorded in PR `#1337` TEST D):
  - 1 image (`256x256`): `0.59s`
  - 2 images (`256x256`): `0.97s`
  - **5 images (`256x256`)**: **`0.93s`** (encoded in parallel across all 4 ranks).
- **Official `api.deepseek.com` logprob comparison (`1280x720`, `temp=1.0`, `thinking=disabled`)**:
  - Top-1 `Red` matches official to `0.0000` nat (`-0.0001` vs `-0.0001`).
  - `Based` logprob drift dropped from `+1.01` nat to `-0.0556` nat; Top-5 max drift dropped from `1.01` to `0.77` nat.
- **Live visual-QA coding soak (`deepseek8`)**: 68 screenshots (55x `1600x1000` + 6x `1440x900` + 3x mobile + 4 extra) processed cleanly across 172 turns with `0` errors.

---

## 4. Side Effects, Trade-offs & Limitations

1. **Text-only inference, decode throughput, and text determinism**: **Zero impact (`0%`)** — `vision.py` executes exclusively on image inputs.
2. **Per-image ViT latency (`vision.py` precision patch)**:
   - Disabling `TL_ENABLE_FAST_MATH` and replacing `__expf` adds `+0.003 ms/layer` at `576` patches and `+0.005 ms/layer` at `1,024` patches — roughly **~0.1–0.2 ms total across all 32 ViT layers** (well below noise in end-to-end request latency).
3. **Memory footprint**:
   - The **`vision.py` precision patch alone** has **zero memory delta**.
   - Enabling the optional **`--mm-encoder-tp-mode data`** flag replicates the ~0.4B ViT weights on every rank instead of sharding across TP4 (~0.6 GiB additional weight memory per rank). On 4-node TP4, host `MemAvailable` held steady at **`14–16 GiB`** throughout multi-hour mixed load; tighter-memory topologies (e.g., TP3 near startup guard limits) should check startup headroom before opting into `--mm-encoder-tp-mode data` (and can safely take the `vision.py` patch alone).
4. **Multimodal determinism gate**:
   - Because `_swiglu` intentionally fixes `26.34%` of BF16 elements to match official `tile_kernels` bit-for-bit, multimodal vision outputs will shift slightly (toward FP64 / official `api.deepseek.com`) and require refreshing the multimodal reference receipt per `docs/release-benchmark.md`. Text-only determinism gates remain 100% bit-identical.

---

## 5. How to Apply & Reproduce

1. Apply `vllm/0001-fix-dsv41-vision-disable-fast-math-align-swiglu.patch` cleanly (`patch -p1 --fuzz=0`) on `spark-ds41f-1126`.
2. Run the standalone GB10 GPU kernel & 32-layer ViT ablation inside the container (comparing original vs patched `vision.py` against `tile_kernels` and FP64):
   ```bash
   python3 tests/test_vision_hotfix.py
   ```
   Verify `SWIGLU EPILOGUE` reports `diff_bits=0/844800`, `GEMV SWIGLU` reports `diff_bits=0/14080`, and `FIX-1+2` achieves the lowest 32-layer FP64 `rel_rms` (`2.312e-2`).
3. Optionally enable ViT data parallelism on multi-node TP4 deployments via `--mm-encoder-tp-mode data`.

## 6. Quality and Safety Gates

- Text-only inference and determinism: **100% bit-identical** to `spark-ds41f-1126`.
- Multimodal precision: **0 / 844,800** (`0.0000%`) SwiGLU bit mismatch vs official `tile_kernels` (`-30.0%` FP64 RMS error); full 32-layer ViT FP64 `rel_rms` reduced `-5.4%` (`2.444e-2 -> 2.312e-2`) when paired with `--mm-encoder-tp-mode data`.
- 4-node cluster stability: `0` errors across 68 live screenshots / 172 turns, `14–16 GiB` `MemAvailable`.
