"""检查端点是否支持 OpenAI tools API（vLLM 需 --enable-auto-tool-choice）。

用法：uv run python check_tool_support.py
通过标准：返回 finish_reason=tool_calls 且工具参数可解析。
"""
import json

from config import Config
from agentbook.providers.resolution import resolve_backend
from openai import OpenAI

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_exchange_rate",
        "description": "查询汇率",
        "parameters": {"type": "object", "properties": {"currency": {"type": "string"}},
                       "required": ["currency"]},
    },
}]

b = resolve_backend(Config.LLM_PROVIDER, Config.get_default_model(Config.LLM_PROVIDER))
c = OpenAI(api_key=b.api_key, base_url=b.base_url)
r = c.chat.completions.create(
    model=b.model,
    messages=[{"role": "user", "content": "查一下 EUR 的汇率"}],
    tools=TOOLS,
    tool_choice="auto",
    max_tokens=256,
)
msg = r.choices[0].message
print("finish_reason:", r.choices[0].finish_reason)
if msg.tool_calls:
    call = msg.tool_calls[0].function
    json.loads(call.arguments)  # 参数必须可解析
    print("tool_calls OK:", call.name, call.arguments)
else:
    print("no tool_calls —— 端点仍未启用 tool parser，检查 vLLM 启动参数")
