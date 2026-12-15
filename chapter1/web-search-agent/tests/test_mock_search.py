"""Offline tests for the mock search provider."""

import json

import httpx
import pytest
from openai import OpenAI

import main as cli
import mock_search
from agent import WebSearchAgent
from config import Config


def test_tool_schema_declares_web_search_with_required_query():
    fn = mock_search.MOCK_SEARCH_TOOL["function"]
    assert fn["name"] == "web_search"
    assert fn["parameters"]["required"] == ["query"]


def test_offline_query_one_hits_definition_entry():
    out = mock_search.search_impl(
        {"query": "Moonshot AI Context Caching 是什么"}, timeout=1
    )
    assert out.startswith("（mock 结果）")
    assert "上下文缓存" in out


def test_offline_query_two_hits_scenario_entry():
    out = mock_search.search_impl(
        {"query": "Context Caching 适用场景 计费"}, timeout=1
    )
    assert "多轮对话" in out and "计费" in out


def test_variant_query_with_different_suffix_still_hits():
    out = mock_search.search_impl(
        {"query": "Moonshot AI Context Caching 技术"}, timeout=1
    )
    assert "上下文缓存" in out


def test_query_matching_is_case_insensitive():
    out = mock_search.search_impl({"query": "What is CONTEXT CACHING?"}, timeout=1)
    assert "上下文缓存" in out


def test_unknown_query_returns_guidance_text():
    out = mock_search.search_impl({"query": "今天的天气"}, timeout=1)
    assert "未找到" in out


def test_blank_query_returns_error_dict():
    assert "error" in mock_search.search_impl({"query": "  "}, timeout=1)


def test_parse_tool_call_text_bare_json():
    parsed = mock_search.parse_tool_call_text(
        '{"name": "web_search", "arguments": {"query": "Context Caching 是什么"}}'
    )
    assert parsed == {"name": "web_search", "arguments": {"query": "Context Caching 是什么"}}


def test_parse_tool_call_text_tagged_with_junk_around():
    parsed = mock_search.parse_tool_call_text(
        'ronics\n<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
    )
    assert parsed == {"name": "web_search", "arguments": {"query": "x"}}


def test_parse_tool_call_text_ignores_plain_json_answers():
    assert mock_search.parse_tool_call_text('{"answer": "上下文缓存机制"}') is None
    assert mock_search.parse_tool_call_text("Context Caching 是上下文缓存机制。") is None


def test_parse_tool_call_text_arguments_as_json_string():
    parsed = mock_search.parse_tool_call_text(
        '<tool_call>{"name": "web_search", "arguments": "{\\"query\\": \\"x\\"}"}</tool_call>'
    )
    assert parsed == {"name": "web_search", "arguments": {"query": "x"}}


def test_parse_ignores_nested_tool_call_json_inside_other_objects():
    parsed = mock_search.parse_tool_call_text(
        '{"result": {"name": "web_search", "arguments": {"query": "x"}}}'
    )
    assert parsed is None


def test_parse_rejects_non_web_search_tool_names():
    parsed = mock_search.parse_tool_call_text(
        '{"name": "code_run", "arguments": {"code": "1+1"}}'
    )
    assert parsed is None


def test_mock_provider_logs_local_backend_not_kimi(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="agent"):
        WebSearchAgent(api_key="k", base_url="http://localhost:9/v1",
                       search_provider="mock")
    assert "本地 mock" in caplog.text
    assert "Kimi Formula" not in caplog.text


def test_agent_mock_fallback_parses_text_tool_call(monkeypatch, tmp_path):
    """finish_reason=stop 且 content 是工具调用文本时，循环仍执行工具并继续。"""
    model_requests = []

    def complete(request):
        payload = json.loads(request.content)
        model_requests.append(payload)
        if len(model_requests) == 1:
            # 服务端未开原生 tool calling：工具调用以文本返回，finish=stop
            message = {
                "role": "assistant",
                "content": '{"name": "web_search", "arguments": {"query": "Context Caching 是什么"}}',
            }
            finish_reason = "stop"
        else:
            evidence = payload["messages"][-1]
            assert evidence["role"] == "tool"
            assert "（mock 结果）" in evidence["content"]
            message = {"role": "assistant", "content": "综合预置结果的最终答案。"}
            finish_reason = "stop"
        return httpx.Response(
            200,
            json={
                "id": "mock-chat",
                "model": payload["model"],
                "choices": [
                    {"index": 0, "finish_reason": finish_reason, "message": message}
                ],
            },
        )

    output = tmp_path / "trace.json"
    with httpx.Client(transport=httpx.MockTransport(complete)) as http_client:
        monkeypatch.setattr(
            "agent.OpenAI", lambda **kwargs: OpenAI(http_client=http_client, **kwargs)
        )
        cli.main(
            [
                "Moonshot AI 的 Context Caching 是什么技术？",
                "--provider", "mock",
                "--api-key", "test-key",
                "--max-tokens", "2048",
                "--max-steps", "3",
                "--quiet",
                "--output", str(output),
            ]
        )

    assert len(model_requests) == 2
    saved = json.loads(output.read_text(encoding="utf-8"))
    types = [s["type"] for s in saved["trace"]]
    assert types == ["action", "observation", "answer"]


def test_agent_accepts_mock_provider_without_search_key():
    agent = WebSearchAgent(api_key="model-key", base_url="http://localhost:9/v1",
                           search_provider="mock")
    assert agent.search_provider == "mock"


def test_mock_provider_gets_local_tool_declaration():
    agent = WebSearchAgent(api_key="model-key", base_url="http://localhost:9/v1",
                           search_provider="mock")
    tools = agent._get_tools()
    assert [t["function"]["name"] for t in tools] == ["web_search"]


def test_mock_provider_uses_generic_system_prompt():
    agent = WebSearchAgent(api_key="model-key", base_url="http://localhost:9/v1",
                           search_provider="mock")
    assert "web_search" in agent._get_system_prompt()


def test_default_max_tokens_unchanged():
    agent = WebSearchAgent(api_key="k", base_url="http://localhost:9/v1",
                           search_provider="mock")
    assert agent.max_tokens == 32768


def test_max_tokens_override():
    agent = WebSearchAgent(api_key="k", base_url="http://localhost:9/v1",
                           search_provider="mock", max_tokens=2048)
    assert agent.max_tokens == 2048


def test_cli_mock_without_key_hints_local_endpoint_setup(monkeypatch, capsys):
    monkeypatch.setattr(Config, "MOONSHOT_API_KEY", "")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--provider", "mock"])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    # 提示必须给出可直接复制的完整命令形态（摘代理 + 全套参数）
    for fragment in (
        "source ../context/.env",
        "env -u",
        "--provider mock",
        "--base-url",
        "--model",
        "--api-key",
        "--max-tokens",
    ):
        assert fragment in out, f"提示缺少片段: {fragment}"
    assert "MOONSHOT_API_KEY" not in out


def test_cli_mock_provider_runs_react_loop_offline(monkeypatch, tmp_path):
    model_requests = []

    def complete(request):
        payload = json.loads(request.content)
        model_requests.append(payload)
        if len(model_requests) == 1:
            assert [t["function"]["name"] for t in payload["tools"]] == ["web_search"]
            assert payload["max_tokens"] == 2048
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "search",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": json.dumps({"query": "Context Caching 是什么"}),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            evidence = payload["messages"][-1]
            assert evidence["role"] == "tool"
            assert "（mock 结果）" in evidence["content"]
            message = {"role": "assistant", "content": "Context Caching 是上下文缓存机制。"}
            finish_reason = "stop"
        return httpx.Response(
            200,
            json={
                "id": "mock-chat",
                "model": payload["model"],
                "choices": [
                    {"index": 0, "finish_reason": finish_reason, "message": message}
                ],
            },
        )

    output = tmp_path / "trace.json"
    with httpx.Client(transport=httpx.MockTransport(complete)) as http_client:
        monkeypatch.setattr(
            "agent.OpenAI", lambda **kwargs: OpenAI(http_client=http_client, **kwargs)
        )
        cli.main(
            [
                "Moonshot AI 的 Context Caching 是什么技术？",
                "--provider", "mock",
                "--api-key", "test-key",
                "--max-tokens", "2048",
                "--max-steps", "3",
                "--quiet",
                "--output", str(output),
            ]
        )

    assert len(model_requests) == 2
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["search_provider"] == "mock"
    assert saved["answer"] == "Context Caching 是上下文缓存机制。"
