#!/usr/bin/env python
"""带位置序号的注意力热图（本地增强渲染，不改上游 visualization.py）。

轴标签 = "序号 token"，行=读取方(Query) 列=被读取方(Key)，小矩阵格内标权重百分比。
默认最后一层、16 头平均（与 attention_cli 归档口径一致）。

用法:
  ../../.venv/bin/python viz_with_index.py --no-chat-template --output heatmap_indexed_9tok.png
  ../../.venv/bin/python viz_with_index.py --layer 0 --output heatmap_indexed_layer0.png
"""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt
import seaborn as sns
import visualization  # noqa: F401  触发上游的 CJK 字体 best-effort 设置
from token_labels import decode_token_labels  # 字节级 token 的正确解码（attention_cli 同款）

MODEL = "Qwen/Qwen3-0.6B"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", default="北京 的 天气 怎么样")
    p.add_argument("--layer", type=int, default=-1, help="-1 = 最后一层")
    p.add_argument("--no-chat-template", action="store_true", help="原始提示词直入（归档口径）")
    p.add_argument("--head", type=int, default=None, help="指定头；缺省 16 头平均")
    p.add_argument("--output", default="heatmap_indexed.png")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype="auto", attn_implementation="eager"
    ).to("cpu").eval()

    if args.no_chat_template:
        ids = tok(args.prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    else:
        text = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    with torch.no_grad():
        out = model(input_ids=ids, output_attentions=True, return_dict=True)

    layer_att = out.attentions[args.layer][0].float()  # [heads, q, k]
    weights = (
        layer_att[args.head] if args.head is not None else layer_att.mean(dim=0)
    ).numpy()
    tokens = decode_token_labels(tok, ids[0].tolist())
    labels = [f"{i} {t}" for i, t in enumerate(tokens)]
    head_tag = f"head {args.head}" if args.head is not None else "16 头平均"

    n = len(tokens)
    fig, ax = plt.subplots(figsize=(max(10.0, n * 0.55), max(8.0, n * 0.5)))
    sns.heatmap(
        weights,
        cmap="viridis",
        vmin=0,
        vmax=1,
        annot=n <= 20,
        fmt=".0%",
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"fontsize": 7},
        linewidths=0.3,
        linecolor="#555",
        cbar_kws={"label": "Attention Weight"},
        ax=ax,
    )
    ax.set_title(
        f"attention layer[{args.layer}] {head_tag} · {n} tokens · prompt={args.prompt!r}\n"
        f"行=读取方(Query) 列=被读取方(Key) · 右上三角=因果屏蔽"
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"saved: {args.output}  ({n}x{n}, layer={args.layer}, {head_tag})")
    print(f"末行首列 = {weights[-1, 0]:.1%}   首列均值 = {weights[:, 0].mean():.1%}")


if __name__ == "__main__":
    main()
