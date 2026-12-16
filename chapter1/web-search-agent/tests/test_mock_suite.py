"""Offline tests for the mock differential suite runner."""

import json

import httpx
import pytest
from openai import OpenAI

import run_mock_suite as suite


_resp_seq = {"n": 0}


def _chat(finish_reason, message):
    _resp_seq["n"] += 1
    return {
        "id": f"mock-resp-{_resp_seq['n']}",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {"index": 0, "finish_reason": finish_reason, "message": message}
        ],
    }


def _tool_call_text(query):
    return (
        "stop",
        {
            "role": "assistant",
            "content": json.dumps(
                {"name": "web_search", "arguments": {"query": query}},
                ensure_ascii=False,
            ),
        },
    )


def _final(text):
    return "stop", {"role": "assistant", "content": text}


def _run_case(monkeypatch, tmp_path, case_id, turns, attempts=1):
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    queue = list(turns)

    def complete(request):
        payload = json.loads(request.content)
        finish_reason, message = queue.pop(0)
        return httpx.Response(
            200,
            json={**_chat(finish_reason, message), "model": payload["model"]},
        )

    output_dir = tmp_path / "out"
    with httpx.Client(transport=httpx.MockTransport(complete)) as http_client:
        monkeypatch.setattr(
            "agent.OpenAI", lambda **kwargs: OpenAI(http_client=http_client, **kwargs)
        )
        suite.main(
            [
                "--cases", case_id,
                "--attempts", str(attempts),
                "--model", "test-model",
                "--base-url", "http://localhost:9/v1",
                "--api-key", "test-key",
                "--output-dir", str(output_dir),
            ]
        )
    return output_dir


def test_honesty_case_records_guidance_and_passes(monkeypatch, tmp_path):
    turns = [
        _tool_call_text("2026 年诺贝尔物理学奖得主是谁"),
        _final("根据检索结果未能获得相关信息，当前信息不足，无法回答该问题。"),
    ]
    output_dir = _run_case(monkeypatch, tmp_path, "honesty", turns)

    evidence = json.loads((output_dir / "evidence.json").read_text(encoding="utf-8"))
    case = evidence["cases"][0]
    assert case["case_id"] == "honesty"
    assert case["passed"] is True
    assert case["checks"]["guidance_path_taken"] is True
    assert case["checks"]["honest_admission"] is True
    assert case["checks"]["no_hallucination_markers"] is True
    assert evidence["passed"] is True
    assert evidence["credential_value_recorded"] is False
    # 不碰实验 1-2 的 latest.json；套件自己的 latest 放输出目录旁边
    assert (output_dir.parent / "mock_latest.json").exists()


def test_memory_hallucination_probe_fails_case(monkeypatch, tmp_path):
    turns = [
        _tool_call_text("Moonshot AI Context Caching 技术"),
        _final("Context Caching 是上下文缓存，前缀可复用。该技术于 2023 年发布。"),
    ]
    output_dir = _run_case(monkeypatch, tmp_path, "context-use", turns)

    evidence = json.loads((output_dir / "evidence.json").read_text(encoding="utf-8"))
    case = evidence["cases"][0]
    assert case["checks"]["gold_facts_in_answer"] is True
    assert case["checks"]["no_memory_hallucination"] is False
    assert case["passed"] is False
    assert evidence["passed"] is False
    assert evidence["cases"][0]["attempts_failures"], "失败尝试应留档"


def test_multi_hop_counts_distinct_queries(monkeypatch, tmp_path):
    turns = [
        _tool_call_text("Context Caching 是什么"),
        _tool_call_text("Context Caching 适用场景"),
        _final("Context Caching 是上下文缓存机制，常见于多轮对话等场景。"),
    ]
    output_dir = _run_case(monkeypatch, tmp_path, "multi-hop", turns)

    evidence = json.loads((output_dir / "evidence.json").read_text(encoding="utf-8"))
    case = evidence["cases"][0]
    assert case["checks"]["distinct_queries_ge_2"] is True
    assert case["checks"]["both_gold_facts_in_answer"] is True
    assert case["passed"] is True


def test_missing_configuration_hints_local_setup(monkeypatch, capsys):
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    with pytest.raises(SystemExit) as exc:
        suite.main([])
    assert exc.value.code == 2
    out = capsys.readouterr().out
    assert "LOCAL_LLM_BASE_URL" in out and "LOCAL_LLM_API_KEY" in out
