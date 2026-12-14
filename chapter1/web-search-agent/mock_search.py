"""本地 mock 搜索后端：返回预置搜索结果，零网络、零 API Key。

与 specstream/tapline/searchapi 同构的 web_search 实现，但结果来自模块顶部的
可编辑字典 MOCK_RESULTS——真实的是模型与 ReAct 循环，只有搜索内容是预置的。
适合配合 --provider mock 与本地 OpenAI 兼容端点（如 vLLM）做第一章教学演示。
"""

from typing import Any

MOCK_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "返回本地预置的搜索摘录（离线演示用）。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "简短的搜索关键词"}
            },
            "required": ["query"],
        },
    },
}

# （关键词元组, 预置结果文本）。具体条目在前：两条常见查询都含 context caching，
# 顺序颠倒会让「适用场景 计费」的错误命中定义条目。
# 命中规则：query.lower() 后，关键词全部是子串即命中，返回第一个命中的条目。
MOCK_RESULTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("适用场景", "计费"),
        "常见于多轮对话、长文档反复问答、固定系统提示等场景；"
        "命中缓存的 token 通常按更低价格计费，并能显著降低首字延迟。",
    ),
    (
        ("context caching",),
        "Context Caching 是一种上下文缓存机制：把重复使用的前缀"
        "（如长系统提示、文档）缓存在服务端，后续请求命中缓存即可复用，"
        "从而降低重复计算与费用。",
    ),
)


def search_impl(arguments: dict[str, Any], *, timeout: float) -> str | dict[str, str]:
    """按关键词匹配预置结果。timeout 接受但不使用——本后端不联网。"""
    query = arguments.get("query") if isinstance(arguments, dict) else None
    if not isinstance(query, str) or not query.strip():
        return {"error": "web_search 需要非空的 query 字符串"}
    q = query.lower()
    for keywords, text in MOCK_RESULTS:
        if all(keyword in q for keyword in keywords):
            return f"（mock 结果）{text}"
    return (
        f"（mock 结果）未找到与「{query.strip()}」相关的结果。"
        "请换一组更具体的关键词，或基于已有信息作答并说明信息不足。"
    )
