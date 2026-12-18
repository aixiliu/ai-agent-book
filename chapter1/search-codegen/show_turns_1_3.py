#!/usr/bin/env python3
"""逐轮展开 1-3 evidence 的 api_turns（托管闭环的每次 Responses API 调用过程）

用法：
    python show_turns_1_3.py                                   # 自动选最新 evidence，概览全部轮次
    python show_turns_1_3.py validation/runs/real_<ts>/evidence.json
    python show_turns_1_3.py <path> --turn 1                   # 只看第 1 轮（0 起），不截断代码与回答
    python show_turns_1_3.py <path> --full                     # 全部轮次、不截断

托管闭环说明：搜索与代码执行发生在服务端，每轮过程 = response.output[] 数组按
type 分段（web_search_call / code_interpreter_call / message / reasoning / 引用）。
对应代码：agent.py::process_request 组装 turn；_tool_items/_citations/_output_text
抽取三类证据；run_experiment_1_3.py::output_types 做 type 序列自动检查。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

ICON = {
    "web_search_call": "🔎 搜索",
    "code_interpreter_call": "🐍 代码",
    "message": "💬 回答",
    "reasoning": "💭 思考",
    "file_search_call": "📁 文件检索",
}


def shorten(value: Any, n: int) -> str:
    text = str(value).replace("\n", " ⏎ ")
    return text if len(text) <= n else text[:n] + " …"


def load_evidence(path: str | None) -> tuple[dict, str]:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8")), path
    candidates = sorted(
        glob.glob(str(Path(__file__).parent / "validation" / "runs" / "real_*" / "evidence.json"))
    )
    if not candidates:
        sys.exit("未找到 validation/runs/real_*/evidence.json，请先跑 run_experiment_1_3.py 或传入路径")
    latest = candidates[-1]
    return json.loads(Path(latest).read_text(encoding="utf-8")), latest


def collect_turns(evidence: dict) -> list[dict]:
    """api_turns 在每个后端的 run 段下：evidence['runs'][*]['api_turns']。"""
    turns: list[dict] = []
    for run in evidence.get("runs", []):
        backend = run.get("backend", "?")
        for turn in run.get("api_turns", []):
            turn = dict(turn)
            turn["backend"] = backend
            turns.append(turn)
    return turns


def render_item(item: dict, limit: int) -> None:
    ty = item.get("type", "?")
    icon = ICON.get(ty, f"· {ty}")
    if ty == "web_search_call":
        action = item.get("action") or {}
        query = action.get("query") or action.get("queries") or ""
        print(f"   {icon}: {shorten(query, limit)}")
    elif ty == "code_interpreter_call":
        print(f"   {icon} [{item.get('status')}]")
        code = item.get("code")
        if code:
            print(f"      code  : {shorten(code, limit)}")
        outputs = item.get("outputs") or []
        for out in outputs:
            oty = out.get("type")
            if oty == "logs":
                print(f"      logs  : {shorten(out.get('logs'), limit)}")
            else:
                print(f"      output: {oty}")
    elif ty == "message":
        parts = item.get("content") or []
        for part in parts:
            text = part.get("text") if isinstance(part, dict) else str(part)
            n_ann = len((part or {}).get("annotations") or []) if isinstance(part, dict) else 0
            ann = f"（引用 {n_ann} 条）" if n_ann else ""
            print(f"   {icon}{ann}: {shorten(text, limit)}")
    elif ty == "reasoning":
        summary = item.get("summary") or []
        print(f"   {icon}: {len(summary)} 段摘要")
    else:
        print(f"   {icon}: {shorten(json.dumps(item, ensure_ascii=False), max(limit, 80))}")


def render_turn(idx: int, turn: dict, limit: int) -> None:
    request = turn.get("request") or {}
    response = turn.get("response") or {}
    print(f"\n===== turn {idx} [{turn.get('backend')}] =====")
    print(f"  model: {request.get('model')} | 耗时: {turn.get('elapsed_seconds')}s"
          + (f" | http: {turn.get('http_status')}" if turn.get("http_status") else ""))
    if turn.get("stream_event_counts"):
        print(f"  流式事件: {turn['stream_event_counts']}")
    if turn.get("error"):
        print(f"  ❌ 错误: {shorten(turn['error'], limit)}")
    user_input = request.get("input")
    print(f"  input : {shorten(user_input, limit)}")
    if request.get("previous_response_id"):
        print(f"  previous_response_id: {request['previous_response_id']}（托管闭环会话链）")
    items = response.get("output") or turn.get("output_items") or []
    if not items:
        print("  （无 output——失败/门禁轮）")
        if response.get("error"):
            print(f"  response.error: {shorten(response['error'], limit)}")
        return
    for item in items:
        render_item(item, limit)
    usage = response.get("usage") or {}
    if usage:
        print(f"  usage: {shorten(json.dumps(usage, ensure_ascii=False), 120)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="1-3 evidence 逐轮过程查看器")
    parser.add_argument("evidence", nargs="?", help="evidence.json 路径（缺省取最新）")
    parser.add_argument("--turn", type=int, help="只看第 N 轮（0 起）")
    parser.add_argument("--full", action="store_true", help="不截断长文本")
    args = parser.parse_args()

    evidence, path = load_evidence(args.evidence)
    limit = 10**9 if args.full else 120
    turns = collect_turns(evidence)

    print(f"evidence: {path}")
    print(f"实验: {evidence.get('experiment_id')} | 后端 runs: "
          f"{[r.get('backend') for r in evidence.get('runs', [])]} | api_turns 总数: {len(turns)}")
    acceptance = evidence.get("acceptance")
    if acceptance:
        print(f"acceptance: passed={acceptance.get('passed')} "
              f"| checks={shorten(json.dumps(acceptance.get('checks'), ensure_ascii=False), 160)}")

    selected = turns if args.turn is None else (
        [turns[args.turn]] if 0 <= args.turn < len(turns) else sys.exit(f"turn {args.turn} 越界，共 {len(turns)} 轮")
    )
    for i, turn in enumerate(turns):
        if args.turn is None:
            render_turn(i, turn, limit if args.full else 120)
        else:
            render_turn(i, turn, 10**9)

    if args.turn is not None:
        return 0
    print("\n提示: --turn N 看单轮全量（代码/回答不截断），--full 看全部轮次不截断")
    return 0


if __name__ == "__main__":
    sys.exit(main())
