# Configurable DS4.1 Token Blacklist (`VLLM_LOGIT_BLACKLIST_TOKEN_IDS`) & Heuristic Thinking Loop-Detector Toggle (`VLLM_THINKING_LOOP_DETECTOR`)

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

## 1. Why This Change Is Needed (Problem & Root Cause)

Comparing `spark-ds41f` serving behavior against official [DeepInfer](https://github.com/deepseek-ai/DeepInfer) (`eval/run_eval.py`) revealed two opt-in serving controls missing from default vLLM:

1. **DS4.1 decode token blacklist (`VLLM_LOGIT_BLACKLIST_TOKEN_IDS`)**:
   - Official `DeepInfer/eval/run_eval.py` masks specific reserved/special DS4.1 tokens (`0,2,129262,129263,129264`) during decoding via `DEEPINFER_DECODE_TOKEN_BLACKLIST`.
   - Without an equivalent TP-shard-aware logit mask in `LogitsProcessor`, long-horizon generation can sample forbidden control tokens on rare tails.
2. **Heuristic thinking loop-detector toggle (`VLLM_THINKING_LOOP_DETECTOR`)**:
   - `vllm/v1/core/sched/utils.py` runs `detect_thinking_loop()` unconditionally; official `DeepInfer` has no heuristic thinking repetition abort, and structured long reasoning traces (e.g., repetitive HTML/CSS/Three.js blueprint sections inside `<think>`) can hit false-positive early termination when the heuristic cannot be disabled.

---

## 2. What the Modification Does

Patch: `vllm/0001-feat-logit-blacklist-and-loop-detector-toggle.patch` (`+59 / -1` lines across 2 files):

1. **`vllm/model_executor/layers/logits_processor.py` (`+47` lines)**:
   - Reads comma-separated global token IDs from `VLLM_LOGIT_BLACKLIST_TOKEN_IDS` (default: empty -> **zero-cost no-op**).
   - Maps global IDs to local TP vocab-shard indices (cached per `(v_start, v_end, logits.shape[-1])`) and masks them to `-inf` right after `_apply_head` across `_get_logits`, `_get_logits_v1`, and vocab-parallel paths.
2. **`vllm/v1/core/sched/utils.py` (`+12 / -1` lines)**:
   - Adds `_heuristic_thinking_loop_detector_enabled()` reading `VLLM_THINKING_LOOP_DETECTOR` (default `"1"` -> **unchanged upstream behavior**; `"0"|"false"|"no"|"off"` disables `detect_thinking_loop()` while preserving explicit `custom_repetition` / `eos` / `max_tokens` stops).

### Recommended DS4.1 Site Env Settings (Matching Official `DeepInfer`)
```bash
export VLLM_LOGIT_BLACKLIST_TOKEN_IDS="0,2,129262,129263,129264"
export VLLM_THINKING_LOOP_DETECTOR="0"
```

---

## 3. Measured Effects (4-Node TP4 Ring Live Production Soak)

- Deployed continuously across all 4 DGX Spark nodes throughout multi-day live agentic workloads (`deepseek8` 172 turns / `600K` context; 5.5h multi-user soak across `2,005` engine samples).
- **`0` false-positive `finished_reason="repetition"` aborts** across sustained `7K–12K`-char visual-QA reasoning turns and `40K+`-char Turn-1 architectural plans.
- **`0` forbidden control-token emissions** (`0,2,129262,129263,129264`) and **0% throughput impact** (`R=8` pure decode `211.2 tok/s` vs `210.0 tok/s` baseline).

---

## 4. Side Effects, Trade-offs & Limitations

- **Default (both env vars unset)**: **Zero side effects** — `_apply_logit_blacklist` returns immediately on empty tuple and `_heuristic_thinking_loop_detector_enabled()` returns `True`, preserving 100% bit-identical upstream behavior.
- **When `VLLM_THINKING_LOOP_DETECTOR=0` is enabled**: Genuine runaway degenerate loops in `<think>` are no longer cut short by the heuristic and will instead terminate at `max_tokens` / `max_model_len` (operators should ensure reasonable client `max_tokens` bounds).
- **Startup warning**: Until registered in `vllm/envs.py`, vLLM logs harmless `Unknown vLLM environment variable` warnings for both env vars at startup.
- **Per-step cost of `VLLM_LOGIT_BLACKLIST_TOKEN_IDS`**: Negligible (5 scalar `-inf` assignments on the shard that owns each token ID, with local indices cached once).

---

## 5. Quality and Safety Gates

- Default (unset): 100% bit-identical to upstream.
- Active on 4-node TP4 cluster (`VLLM_LOGIT_BLACKLIST_TOKEN_IDS=0,2,129262,129263,129264`, `VLLM_THINKING_LOOP_DETECTOR=0`): `0` errors, `0` repetition aborts, `14–16 GiB` `MemAvailable`, `0%` decode throughput regression.
