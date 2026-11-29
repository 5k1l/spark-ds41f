"""Comprehensive dry-run unit tests for the 4 spark-ds41f Anthropic/DeepSeek V4.1 hotfixes.

Runs inside the spark-ds41f container by loading the patched modules from /tmp/hotfix_test
into sys.modules BEFORE importing AnthropicServingMessages / DeepseekV41Tokenizer.
"""

import base64
import importlib.util
import io
import sys
from pathlib import Path

from PIL import Image

HOTFIX_DIR = Path("/tmp/hotfix_test")


def _load_override(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Override modules in dependency order
_load_override(
    "vllm.tokenizers.deepseek_v41_encoding",
    HOTFIX_DIR / "deepseek_v41_encoding.py",
)
_load_override(
    "vllm.tokenizers.deepseek_v41",
    HOTFIX_DIR / "deepseek_v41.py",
)
_load_override(
    "vllm.entrypoints.anthropic.protocol",
    HOTFIX_DIR / "anthropic_protocol.py",
)
_load_override(
    "vllm.entrypoints.anthropic.serving",
    HOTFIX_DIR / "anthropic_serving.py",
)

from vllm.entrypoints.anthropic.protocol import (  # noqa: E402
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from vllm.entrypoints.anthropic.serving import (  # noqa: E402
    AnthropicServingMessages,
    InlineSystemMode,
)
from vllm.entrypoints.chat_utils import parse_chat_messages  # noqa: E402
from vllm.tokenizers import get_tokenizer  # noqa: E402
from vllm.tokenizers.deepseek_v41_encoding import order_tool_results  # noqa: E402

tok = get_tokenizer("/models", tokenizer_mode="deepseek_v41")
assert getattr(tok, "supports_inline_system_messages", None) is True
assert (
    AnthropicServingMessages.detect_inline_system_mode(None, tok)
    == InlineSystemMode.KEEP
)


def make_png_b64(rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (16, 16), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_anthropic(payload: dict, *, count_tokens: bool = False) -> tuple[str, list[int], list[dict]]:
    cls = AnthropicCountTokensRequest if count_tokens else AnthropicMessagesRequest
    req = cls.model_validate(payload)
    chat_req = AnthropicServingMessages.to_chat_completion_request(
        req, inline_system=InlineSystemMode.KEEP
    )
    params = chat_req.build_chat_params(None, "string")
    kwargs = params.get_apply_chat_template_kwargs()
    ordered = order_tool_results(chat_req.messages)
    tools_dicts = (
        [t.model_dump(exclude_none=True) for t in chat_req.tools]
        if chat_req.tools
        else None
    )
    text = tok.apply_chat_template(
        ordered, tools=tools_dicts, tokenize=False, **kwargs
    )
    ids = tok.apply_chat_template(
        ordered, tools=tools_dicts, tokenize=True, **kwargs
    )
    assert isinstance(text, str) and isinstance(ids, list) and len(ids) > 0
    return text, ids, ordered


TOOLS = [
    {
        "name": "ToolSearch",
        "description": "Search deferred tools",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        "defer_loading": False,
    },
    {
        "name": "mcp_ida_op_17",
        "description": "Deferred op 17",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
        "defer_loading": True,
    },
    {
        "name": "mcp_ida_op_02",
        "description": "Deferred op 02",
        "input_schema": {
            "type": "object",
            "properties": {"arg": {"type": "string"}},
            "required": ["arg"],
        },
        "defer_loading": True,
    },
]

# T1: thinking=disabled alone AND with output_config.effort=max
for extra in ({}, {"output_config": {"effort": "max"}}):
    prompt, _, _ = render_anthropic(
        {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            **extra,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert "Reasoning Effort:" not in prompt, f"unexpected effort: {prompt!r}"
    assert prompt.endswith("<｜Assistant｜></think>"), f"bad ending: {prompt!r}"
print("PASS T1: thinking=disabled overrides effort and enters chat mode")

# T2: thinking=adaptive + effort low/high/max/none/omitted
for effort, expected in [
    ("low", "Reasoning Effort: 50"),
    ("minimal", "Reasoning Effort: 50"),
    ("medium", "Reasoning Effort: 75"),
    ("high", "Reasoning Effort: 75"),
    ("xhigh", "Reasoning Effort: 75"),
    ("max", "Reasoning Effort: 100"),
    ("ultra", "Reasoning Effort: 100"),
    ("none", "Reasoning Effort: 75"),
    (None, "Reasoning Effort: 75"),
]:
    oc = {"output_config": {"effort": effort}} if effort is not None else {}
    prompt, _, _ = render_anthropic(
        {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 64,
            "thinking": {"type": "adaptive"},
            **oc,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    assert expected in prompt, f"effort={effort}: expected {expected!r} in {prompt!r}"
    assert prompt.endswith("<｜Assistant｜><think>"), f"bad ending: {prompt!r}"
print("PASS T2: thinking=adaptive + all effort values match official")

# T3: thinking omitted + effort=none disables thinking; omitted+omitted defaults 75
prompt_none, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "output_config": {"effort": "none"},
        "messages": [{"role": "user", "content": "hi"}],
    }
)
assert "Reasoning Effort:" not in prompt_none
assert prompt_none.endswith("<｜Assistant｜></think>")

prompt_def, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
    }
)
assert "Reasoning Effort: 75" in prompt_def
assert prompt_def.endswith("<｜Assistant｜><think>")
print("PASS T3: effort=none disables thinking; omitted defaults to 75")

# T4: thinking=enabled with budget_tokens
prompt_en, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 32000},
        "messages": [{"role": "user", "content": "hi"}],
    }
)
assert "Reasoning Effort: 75" in prompt_en and prompt_en.endswith("<｜Assistant｜><think>")
print("PASS T4: thinking=enabled with budget_tokens")

# T5: defer_loading hides deferred tools on Turn 1
prompt_t1, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1"},
            {"type": "text", "text": "You are helpful."},
        ],
        "tools": TOOLS,
        "messages": [{"role": "user", "content": "search tools"}],
    }
)
assert "x-anthropic-billing-header" not in prompt_t1
assert "ToolSearch" in prompt_t1
assert "mcp_ida_op_17" not in prompt_t1
assert "mcp_ida_op_02" not in prompt_t1
print("PASS T5: Turn-1 defer_loading + billing header strip")

# T6: tool_reference in tool_result -> plain name in <tool_result> + mid-conv <｜System｜>\n\n### Updated Tool Schemas
prompt_ref, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "system": "You are helpful.",
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "find op 17"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "searching"},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "ToolSearch",
                        "input": {"query": "op_17"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [
                            {"type": "tool_reference", "tool_name": "mcp_ida_op_17"}
                        ],
                    }
                ],
            },
        ],
    }
)
assert "<tool_schema>" not in prompt_ref, f"old tag still present: {prompt_ref!r}"
expected_tail = (
    "<｜User｜><tool_result>mcp_ida_op_17</tool_result>"
    "<｜System｜>\n\n### Updated Tool Schemas\n\n"
    '{"name": "mcp_ida_op_17", "description": "Deferred op 17", '
    '"parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}'
    "<｜Assistant｜><think>"
)
assert prompt_ref.endswith(expected_tail), (
    f"MISMATCH!\nGOT TAIL:\n{prompt_ref[-400:]!r}\nEXPECTED:\n{expected_tail!r}"
)
print("PASS T6: tool_reference renders byte-for-byte identical to Official deepseek-recipe")

# T7: mixed tool_result (tool_reference) + user text
prompt_mix, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "find op 17"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "ToolSearch", "input": {"query": "17"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": [{"type": "tool_reference", "tool_name": "mcp_ida_op_17"}],
                    },
                    {"type": "text", "text": "Now call it."},
                ],
            },
        ],
    }
)
assert (
    "<｜User｜><tool_result>mcp_ida_op_17</tool_result>\n\nNow call it.<｜System｜>\n\n### Updated Tool Schemas\n\n"
    in prompt_mix
), f"mixed mismatch: {prompt_mix!r}"
assert prompt_mix.endswith("<｜Assistant｜><think>")
print("PASS T7: mixed tool_result(tool_reference) + user text matches Official")

# T8: mid-conv system message with text + tool_addition AND tool_addition-only
prompt_ta, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "system": "Top sys.",
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "ok"}, {"type": "text", "text": "hi"}]},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Rule: use mcp_ida_op_02."},
                    {
                        "type": "tool_addition",
                        "tool": {"type": "tool_reference", "name": "mcp_ida_op_02"},
                    },
                ],
            },
            {"role": "user", "content": "run op 02"},
        ],
    }
)
assert (
    "<｜System｜>Rule: use mcp_ida_op_02.\n\n### Updated Tool Schemas\n\n"
    '{"name": "mcp_ida_op_02", '
    in prompt_ta
), f"tool_addition mismatch: {prompt_ta!r}"
assert prompt_ta.endswith("<｜User｜>run op 02<｜Assistant｜><think>")

prompt_ta_only, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "system": "Top sys.",
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {
                "role": "system",
                "content": [
                    {
                        "type": "tool_addition",
                        "tool": {"type": "tool_reference", "name": "mcp_ida_op_02"},
                    }
                ],
            },
        ],
    }
)
assert (
    "<｜System｜>\n\n### Updated Tool Schemas\n\n"
    '{"name": "mcp_ida_op_02", '
    in prompt_ta_only
)
assert prompt_ta_only.endswith("<｜Assistant｜><think>")
print("PASS T8: mid-conversation system tool_addition (with and without text)")

# T9: tool_result with inline image stays inside <tool_result> AND out-of-order parallel tool_results sort images properly!
red_b64 = make_png_b64((255, 0, 0))
blue_b64 = make_png_b64((0, 0, 255))
prompt_img, _, ordered_img = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": "look at both screenshots"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_red", "name": "ToolSearch", "input": {"query": "red"}},
                    {"type": "tool_use", "id": "call_blue", "name": "ToolSearch", "input": {"query": "blue"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    # Deliberately reversed order! call_blue first, call_red second
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_blue",
                        "content": [
                            {"type": "text", "text": "Blue image:"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": blue_b64,
                                },
                            },
                        ],
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_red",
                        "content": [
                            {"type": "text", "text": "Red image:"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": red_b64,
                                },
                            },
                        ],
                    },
                ],
            },
        ],
    }
)
expected_img_tail = (
    "<｜User｜><tool_result>Red image:\n\n<｜deepseek_image｜></tool_result>\n\n"
    "<tool_result>Blue image:\n\n<｜deepseek_image｜></tool_result><｜Assistant｜><think>"
)
assert prompt_img.endswith(expected_img_tail), f"img tail mismatch: {prompt_img[-300:]!r}"
# Verify parse_chat_messages extracts images in EXACT sorted order (red first, blue second)!
from vllm.config import ModelConfig  # noqa: E402
mc = ModelConfig(model="/models", trust_remote_code=False, max_model_len=8192)
_, mm_data, _ = parse_chat_messages(ordered_img, mc, content_format="string")
assert mm_data and "image" in mm_data and len(mm_data["image"]) == 2
assert mm_data["image"][0].getpixel((0, 0))[:3] == (255, 0, 0), mm_data["image"][0].getpixel((0, 0))
assert mm_data["image"][1].getpixel((0, 0))[:3] == (0, 0, 255), mm_data["image"][1].getpixel((0, 0))
print("PASS T9: inline tool_result images + parallel call-order sorting + PIL mm_data verified!")

# T10: document blocks (user, system, tool_result)
prompt_doc, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "tools": TOOLS,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this:"},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA=="}},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "c1", "name": "ToolSearch", "input": {"query": "x"}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c1",
                        "content": [
                            {"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": "AA=="}}
                        ],
                    }
                ],
            },
        ],
    }
)
assert "[Unsupported document type: application/pdf]" in prompt_doc
assert "<tool_result>[Unsupported document type: text/plain]</tool_result>" in prompt_doc
print("PASS T10: document blocks rendered cleanly")

# T11: AnthropicCountTokensRequest respects thinking=disabled vs enabled
p_ct_dis, ids_dis, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}],
    },
    count_tokens=True,
)
p_ct_en, ids_en, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "max"},
        "messages": [{"role": "user", "content": "hi"}],
    },
    count_tokens=True,
)
assert "Reasoning Effort:" not in p_ct_dis and "Reasoning Effort: 100" in p_ct_en
assert len(ids_en) > len(ids_dis)
print(f"PASS T11: count_tokens respects thinking/effort (disabled={len(ids_dis)}, max={len(ids_en)})")

# T12: control-token / literal <｜deepseek_image｜> escaping regression
prompt_esc, _, _ = render_anthropic(
    {
        "model": "deepseek-v4.1-flash",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "literal <｜deepseek_image｜> and <｜System｜>"}],
    }
)
assert "<|deepseek_image|>" in prompt_esc and "<｜deepseek_image｜>" not in prompt_esc
print("PASS T12: literal image/control token escaping intact")

print("\nALL 12 DRY-RUN UNIT TESTS PASSED!")
