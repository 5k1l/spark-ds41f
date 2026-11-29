# Decision

Status: **promote**

Tiny `+7 / -7` line fix in `vision.py` eliminates `26.34%` BF16 bit mismatches against DeepSeek's official `tile_kernels` SwiGLU (`0 / 844,800` bit-identical, `-30%` FP64 `rel_rms`) with only `+0.003 ms` attention overhead at 576 patches, and pairs cleanly with `--mm-encoder-tp-mode data` (`-5.4%` 32-layer ViT RMS error + faster multi-image encoding). Text-only paths are completely untouched.
