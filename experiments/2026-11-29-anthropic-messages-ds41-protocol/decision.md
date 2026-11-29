# Decision

Status: **promote**

Closes all wire-level `/v1/messages` + `deepseek_v41` prompt-encoding gaps observed against `api.deepseek.com` in Claude Code multi-turn sessions (`10/10` unit tests + `17/17` live E2E checks with exact `prompt_tokens` match on `tool_reference`, `tool_addition`, and inline `tool_result` images). Rebased cleanly onto `1126` (`0851`) with `--fuzz=0`.
