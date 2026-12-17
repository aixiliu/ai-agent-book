#!/usr/bin/env python3
"""逐轮展开 evidence.json 的 api_turns（ReAct 交互留痕）

用法：
    uv run python show_turns.py validation/real_<ts>/evidence.json            # 展开全部臂
    uv run python show_turns.py validation/real_<ts>/evidence.json --arm full # 只看指定臂（mode 名或序号）
    uv run python show_turns.py validation/real_<ts>/evidence.json --arm 0    # 按序号
"""
import argparse
import json


def shorten(value, n=110):
    text = str(value).replace("\n", " ⏎ ")
    return text[:n] + (" …" if len(text) > n else "")


def message_line(m):
    role = m.get("role", "?")
    if role == "assistant" and m.get("tool_calls"):
        calls = [f"{tc['function']['name']}({shorten(tc['function'].get('arguments'), 60)})"
                 for tc in m["tool_calls"]]
        return f"[assistant] tool_calls: {calls}"
    if role == "tool":
        return f"[tool] {shorten(m.get('content'), 110)}"
    return f"[{role}] {shorten(m.get('content'), 110)}"


def show_turn(turn):
    print(f"\n  ===== iteration {turn.get('iteration')} =====")
    for m in turn.get("request", {}).get("messages", []):
        print("  " + message_line(m))
    choices = turn.get("response", {}).get("choices", [{}])
    ch = choices[0] if choices else {}
    mc = ch.get("message", {})
    print(f"  << finish: {ch.get('finish_reason')}")
    if mc.get("tool_calls"):
        for tc in mc["tool_calls"]:
            f = tc.get("function", {})
            print(f"  << tool_call: {f.get('name')}({shorten(f.get('arguments'), 80)})")
    else:
        print(f"  << content: {shorten(mc.get('content'), 160)}")


def main():
    ap = argparse.ArgumentParser(description="逐轮展开 evidence.json 的 api_turns")
    ap.add_argument("evidence", help="evidence.json 路径")
    ap.add_argument("--arm", default=None, help="只看某臂（mode 名或序号，缺省=全部）")
    a = ap.parse_args()

    d = json.load(open(a.evidence, encoding="utf-8"))
    outcomes = d.get("arm_outcomes", {})
    arms = d.get("arms", [])
    if not arms:
        print("(evidence 无 arms 数据——可能是失败 run，error 字段：)",
              shorten(d.get("error", d.get("arms")), 200))
        return
    for i, arm in enumerate(arms):
        mode = arm.get("mode", str(i))
        if a.arm is not None and a.arm not in (mode, str(i)):
            continue
        print(f"\n===== 臂 {i}: {mode} | outcome: {outcomes.get(mode, '?')} | "
              f"iterations: {arm.get('iterations')} | task_success: {arm.get('task_success')} =====")
        for t in arm.get("api_turns", []):
            show_turn(t)


if __name__ == "__main__":
    main()
