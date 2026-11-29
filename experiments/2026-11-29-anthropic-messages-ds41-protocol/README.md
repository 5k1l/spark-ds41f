# Align Anthropic `/v1/messages` & DeepSeek-V4.1 Tokenizer Encoding with Official `deepseek-recipe`

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

## 1. Why This Change Is Needed (Problem & Root Cause)

Side-by-side wire testing of Claude Code multi-turn tool-calling and multimodal sessions against official `api.deepseek.com` and DeepSeek's open-source [`deepseek-recipe`](https://github.com/deepseek-ai/deepseek-recipe) exposed **four concrete protocol and prompt-encoding mismatches** in `spark-ds41f-1126`:

1. **`thinking` / `output_config.effort` precedence and missing block schemas**:
   - `AnthropicCreateMessageRequest` and `AnthropicCountTokensRequest` did not accept or resolve the full Anthropic thinking/effort matrix (`thinking: {type: "enabled"|"disabled"|"adaptive", budget_tokens}`, `output_config` on `count_tokens`, `effort="none"|"minimal"|"ultra"`, and explicit `thinking.type="disabled"` overriding `effort="max"` per official `resolve_thinking_mode`).
   - Block types `document`, `tool_addition`, `server_tool_use`, and `web_search_tool_result` were missing from the protocol schema.
2. **Deferred tool loading (`tool_reference` / `tool_addition`) diverged from `deepseek-recipe`**:
   - `deepseek_v41_encoding.py` previously wrapped `tool_reference` blocks inline inside the `tool_result` text as `<tool_schema>...</tool_schema>`. Official `deepseek-recipe` instead expands `tool_reference` in a user/`tool_result` turn into a **subsequent mid-conversation system message** carrying `### Updated Tool Schemas`.
   - Mid-conversation system messages carrying `tool_addition` were unsupported/dropped.
3. **Inline images inside `tool_result.content[]` & `document` blocks**:
   - Claude Code's `Read` tool returns screenshots inside `tool_result.content[]` image blocks. Without preserving PIL `mm_data` and call-order sorting during Anthropic-to-OpenAI conversion, inline tool-result images failed to reach the vision encoder cleanly.
4. **Multi-block joining & case-sensitive billing header stripping**:
   - Joining multi-block `system` and `thinking` arrays with `""` instead of `"\n\n"` altered prompt boundaries relative to official `api.deepseek.com`.
   - Case-sensitive stripping of `x-anthropic-billing-header` allowed per-request header casing variants to leak into the system prompt and bust APC prefix caching.

---

## 2. What the Modification Does

Patch: `vllm/0001-fix-anthropic-messages-thinking-tool-reference-inline-images.patch` (verified `--fuzz=0` on top of `spark-ds41f-1126` including vLLM patch `0851`; completely orthogonal to the streaming `usage` 2x fix):

- **`vllm/entrypoints/anthropic/protocol.py` (`+22 / -4`)**:
  - Add schema support for `thinking` (`enabled`/`disabled`/`adaptive` + `budget_tokens`), `output_config` on `count_tokens`, `effort` values `none`/`minimal`/`ultra`, and content block types `document`, `tool_addition`, `server_tool_use`, `web_search_tool_result`.
- **`vllm/entrypoints/anthropic/serving.py` (`+127 / -55`)**:
  - Implement official `resolve_thinking_mode` precedence (`thinking` vs `output_config.effort`).
  - Preserve inline `tool_result` images (PIL `mm_data` + parallel call-order sorting), `document` blocks, `tool_reference`, and mid-conversation `tool_addition`.
  - Join multi-block `system` and `thinking` sections with `"\n\n"` and strip `x-anthropic-billing-header` case-insensitively.
- **`vllm/tokenizers/deepseek_v41.py` (`+30 / -3`, rebased onto `0851`)** & **`vllm/tokenizers/deepseek_v41_encoding.py` (`+78 / -16`, rebased onto `0851`)**:
  - Support mid-conversation system `tool_reference` -> `added_tools`.
  - Expand `tool_reference` blocks in user/`tool_result` turns into a subsequent mid-conversation system message carrying `### Updated Tool Schemas`, matching official `deepseek-recipe` byte-for-byte.
  - Preserve `0851`'s fixes (no empty `<think></think>` regression and `reasoning: None` preservation) verbatim.

*Deployment note*: For long multi-turn multimodal agent sessions (e.g., 50+ screenshots across 150+ turns), setting `--limit-mm-per-prompt '{"image":128}'` is recommended (`config/cluster.json` already exposes `--limit-mm-per-prompt`).

---

## 3. Measured Effects (Container Unit Suite + Live E2E vs Official `api.deepseek.com`)

### 3.1 Container Unit Suite (`tests/test_anthropic_ds41_protocol.py`: **10/10 PASS**)
- `T1`: `thinking=disabled` overrides `effort` and enters chat mode
- `T2`: `thinking=adaptive` + all `effort` values (`low`/`medium`/`high`/`max`) match official
- `T3`: `effort=none` disables thinking; omitted defaults to `75`
- `T4`: `thinking=enabled` with `budget_tokens`
- `T5`: Turn-1 `defer_loading` + case-insensitive `x-anthropic-billing-header` stripping
- `T6`: `tool_reference` renders **byte-for-byte identical** to official `deepseek-recipe`
- `T7`: Mixed `tool_result(tool_reference)` + user text matches official
- `T8`: Mid-conversation system `tool_addition` (with and without text)
- `T9`: Inline `tool_result` images + parallel call-order sorting + PIL `mm_data`
- `T10`: `document` blocks rendered cleanly

### 3.2 Live E2E Wire Matrix vs Official `api.deepseek.com`
Receipt: `runs/verify-post-hotfix-2026-11-26.txt` (**17/17 HTTP 200**).

| Check | Official `api.deepseek.com` | Local `spark-ds41f` (patched) | Result |
| --- | --- | --- | --- |
| `adaptive` + `max / high / low` (`1a–1c`) | `100 / 75 / 50` (thinking on) | `100 / 75 / 50` (`tot_in=65`, `sig=[32]`) | Exact match |
| `disabled` / `disabled+max` / `effort=none` (`1f–1h`) | `NONE` (thinking off) | `NONE` (`tot_in=39`, `th_len=0`) | Exact match |
| **Deferred `tool_reference`** (`3a` vs `3b`) | `tot_in=486`, `mcp_ida_op_17({'addr':'0x1000','secret_param':'CODE_17_XYZ'})` | **`tot_in=486`**, exact same tool call & args | **Exact token & tool-call match** |
| **Mid-conv `tool_addition`** (`4a` vs `4b`) | `tot_in=416`, calls `ToolSearch(mcp_ida_op_02)` | **`tot_in=416`**, calls `ToolSearch(mcp_ida_op_02)` | **Exact token count match** |
| **Inline `tool_result` image** (`5a` vs `5b`) | `tot_in=507` | **`tot_in=507`** (correctly identifies solid-red image `"Red"`) | **Exact token count match** |
| `document` block (`6`) & legacy model alias (`7`) | — | HTTP 200 (`OK` / `PONG`) | PASS |
| SSE streaming (`2_sse_adaptive_max`) | HTTP 200 | HTTP 200 (`94` SSE events, `th_len=947`) | PASS |

---

## 4. Side Effects, Trade-offs & Limitations

- **OpenAI `/v1/chat/completions`, GPU kernels, KV cache, and CUDA graphs**: **Zero impact** — standard OpenAI chat-completions requests without `tool_reference`/`tool_addition`, model arithmetic, greedy determinism, and throughput are untouched.
- **Intentional Anthropic prompt-encoding alignment**:
  - For `/v1/messages` clients sending multi-block `system`/`thinking` arrays or deferred `tool_reference` blocks, the rendered token sequence intentionally changes to match official `deepseek-recipe` / `api.deepseek.com` byte-for-byte.
  - Any warm APC prefix-cache blocks populated under the old `""` join or inline `<tool_schema>` format will miss once upon upgrade and cache normally thereafter under the aligned layout.
- **Composability with `0851` and the streaming `usage` 2x fix**:
  - Cleanly rebased (`--fuzz=0`) onto `spark-ds41f-1126` (`0851` preserved verbatim).
  - Touches disjoint lines from `fix/anthropic-streaming-usage-2x`, so both patches apply cleanly together in either order.
- **Per-prompt image cap**:
  - Enabling inline `tool_result` images allows multi-turn visual-QA agents to accumulate dozens of screenshots in history; operators running long multimodal sessions should raise `--limit-mm-per-prompt` (e.g., `'{"image":128}'`) to avoid hitting vLLM's default per-prompt image limit.

---

## 5. How to Apply & Reproduce

1. Apply `vllm/0001-fix-anthropic-messages-thinking-tool-reference-inline-images.patch` cleanly (`patch -p1 --fuzz=0`) on `spark-ds41f-1126`.
2. Run the self-contained container unit suite inside the vLLM container (no GPU or live server required):
   ```bash
   python3 tests/test_anthropic_ds41_protocol.py
   ```
   Confirm **10/10 PASS** (`T1..T10`).

## 6. Quality and Safety Gates

- OpenAI `/v1/chat/completions` paths, model arithmetic, and greedy determinism: **100% untouched**.
- Rebased cleanly onto `1126` (`0851` empty-think and `reasoning: None` fixes preserved verbatim).
- Container unit suite `10/10 PASS` + live E2E vs `api.deepseek.com` `17/17 HTTP 200` with exact `prompt_tokens` parity (`486`, `416`, `507`).
