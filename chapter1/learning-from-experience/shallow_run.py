#!/usr/bin/env python3
"""浅跑版实验 8-1/8-2（寻宝游戏）：Q-learning 本地训练 + 本地 vLLM 一局 LLM 对局。

与官方 run_experiment_8_2.py 的差别：
- LLM 臂走本地 vLLM 端点（OpenAI 兼容），不走 Moonshot，不产出官方证据门禁
- RL 臂参数与官方一致（10k 训练 + 100 局评估，确定性环境）
- 端点信息在 evidence 中一律脱敏为 <local-endpoint>（内网地址不上库）

用法（访问内网端点必须剥离代理）：
    cd chapter1/learning-from-experience
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
        -u all_proxy -u ALL_PROXY \
        uv run python shallow_run.py

凭据从 chapter1/context/.env 读取：LOCAL_LLM_BASE_URL / LOCAL_LLM_API_KEY / MODEL_NAME。
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

load_dotenv(ROOT / "chapter1" / "context" / ".env")

from experiment import ExperimentRunner  # noqa: E402
from game_environment import TreasureHuntGame  # noqa: E402
from llm_agent import LLMAgent  # noqa: E402

REDACT = "<local-endpoint>"


def redact(value: Any, base_url: str) -> Any:
    """递归把 evidence 里的端点地址替换为占位符。"""
    if isinstance(value, str):
        out = value
        for pat in (base_url, base_url.rstrip("/"), base_url.split("//")[1]):
            if pat:
                out = out.replace(pat, REDACT)
        return out
    if isinstance(value, dict):
        return {k: redact(v, base_url) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, base_url) for v in value]
    return value


def main() -> int:
    random.seed(42)
    np.random.seed(42)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = HERE / "validation" / f"shallow_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {out_dir}")

    evidence: dict[str, Any] = {
        "kind": "shallow-run",
        "note": "浅跑记录，不构成官方 8-1/8-2 证据；LLM 臂走本地 vLLM 端点",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "rl": {},
        "llm": {},
    }

    # ---- Part 1: Q-learning（完全本地，参数与官方一致）----
    print("\n" + "=" * 60)
    print("Part 1: Q-learning（10k 训练 + 100 局评估，确定性环境）")
    print("=" * 60)
    runner = ExperimentRunner(results_dir=str(out_dir))
    rl = runner.run_rl_experiment(
        num_training_episodes=10_000,
        num_eval_episodes=100,
        verbose=False,
        stochastic=False,
        checkpoint_interval=2_000,
        learning_rate=0.2,
        discount_factor=0.99,
        epsilon_decay=0.9995,
        epsilon_min=0.1,
    )
    episode_lengths = rl.get("episode_lengths") or []
    rl_summary = {
        "q_table_size": rl.get("q_table_size"),
        "train_victory_rate": rl.get("victory_rate"),
        "eval_victory_rate": rl.get("eval_victory_rate"),
        "eval_avg_steps": rl.get("eval_avg_steps"),
        "first_training_episode_steps": episode_lengths[0] if episode_lengths else None,
        "learning_curve": rl.get("learning_curve", []),
    }
    evidence["rl"] = rl_summary
    print("\nQ-learning 摘要:", json.dumps(rl_summary, ensure_ascii=False, indent=2))

    # ---- Part 2: LLM 一局（本地 vLLM 端点）----
    base_url = (os.getenv("LOCAL_LLM_BASE_URL") or "").strip()
    api_key = os.getenv("LOCAL_LLM_API_KEY") or "local"
    model = (os.getenv("MODEL_NAME") or "qwen3-4b-local").strip()
    if not base_url:
        print("\n跳过 LLM 臂：未配置 LOCAL_LLM_BASE_URL")
        evidence["llm"] = {"skipped": True, "reason": "LOCAL_LLM_BASE_URL not set"}
    else:
        print("\n" + "=" * 60)
        print(f"Part 2: LLM 一局（本地端点，model={model}，端点已脱敏）")
        print("=" * 60)
        agent = LLMAgent(api_key=api_key, model=model, base_url=base_url, provider="moonshot")
        game = TreasureHuntGame(stochastic=False)
        t0 = time.time()
        reward, steps, done = agent.play_episode(game, verbose=True, phase="training")
        llm_summary = {
            "model": model,
            "provider": "local-vllm",
            "base_url": REDACT,
            "total_reward": reward,
            "steps": steps,
            "won": bool(done),
            "duration_s": round(time.time() - t0, 1),
            "api_calls": len(agent.api_records),
            "api_errors": sum(1 for r in agent.api_records if r.get("error")),
            "experiences_stored": len(agent.experiences),
        }
        evidence["llm"] = llm_summary
        print("\nLLM 摘要:", json.dumps(llm_summary, ensure_ascii=False, indent=2))
        (out_dir / "llm_trajectory.json").write_text(
            json.dumps(redact(agent.episode_trajectories, base_url),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / "llm_api_records.json").write_text(
            json.dumps(redact(agent.api_records, base_url),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    (out_dir / "evidence.json").write_text(
        json.dumps(redact(evidence, base_url or ""), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n✅ 浅跑完成，evidence 写入 {out_dir / 'evidence.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
