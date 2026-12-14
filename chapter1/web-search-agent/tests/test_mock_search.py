"""Offline tests for the mock search provider."""

import mock_search
from agent import WebSearchAgent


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
