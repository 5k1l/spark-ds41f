# Decision

Status: **promote** (opt-in env toggles; default behavior 100% unchanged)

Aligns DS4.1 decode token blacklisting (`0,2,129262,129263,129264`) and heuristic loop-detector control (`VLLM_THINKING_LOOP_DETECTOR=0`) with official `DeepInfer` while remaining bit-identical when unset.
