"""
Loss Probe: one labelled forward pass, read the loss.
================================ =======================

Standalone companion to attention_cli.py（本机 additive，不改上游脚本）：
同样的一次前向，多传一个 labels —— 这就是「推理」与「训练」的分界线。

打印四样东西：
  * outputs.loss       平均交叉熵（自然对数尺度，8 位置平均）
  * ppl = exp(loss)    困惑度（模型等效在几个候选里纠结）
  * 乱猜基线           ln(vocab) / vocab —— loss 低于它才算学到东西
  * 逐位置拆解         HF 内置 shift（位置 i 预测第 i+1 个 token，末位无真值丢弃）

「9 位置同时算损失」的现场版（demo-2-2 笔记 Q9 练习 1）。

Examples
--------
    python attention_cli_loss_probe.py
    python attention_cli_loss_probe.py -p "北京 的 天气 怎么样" --device cpu
"""

import argparse
import math


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="attention_cli_loss_probe.py",
        description="Labelled forward pass: read loss per position.",
    )
    parser.add_argument("-p", "--prompt", default="北京 的 天气 怎么样",
                        help="Text to probe (default: %(default)r).")
    parser.add_argument("-m", "--model", default="Qwen/Qwen3-0.6B",
                        help="HF model name or local path (default: %(default)s).")
    parser.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                        help="Device to run on (default: auto-detect).")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="auto", attn_implementation="eager"
    ).to(device).eval()

    ids = tokenizer(args.prompt, return_tensors="pt",
                    add_special_tokens=False)["input_ids"].to(device)
    tokens = [tokenizer.decode([t]) for t in ids[0].tolist()]

    with torch.no_grad():
        out = model(input_ids=ids, labels=ids)   # ← 与 attention_cli 唯一差别：labels

    ce = torch.nn.functional.cross_entropy(
        out.logits[0, :-1].float(), ids[0, 1:], reduction="none")
    pred = out.logits[0, :-1].argmax(-1)

    print(f"prompt: {args.prompt!r}  tokens: {ids.shape[1]}")
    print(f"outputs.loss = {out.loss.item():.4f}  (平均交叉熵, 自然对数尺度)")
    print(f"ppl = exp(loss) = {math.exp(out.loss.item()):.2f}"
          f"   乱猜基线 ppl = vocab = {model.config.vocab_size}")
    print(f"\n逐位置（shift 后 {ce.numel()} 份；末位预测无真值，丢弃）：")
    for i, (loss_i, p) in enumerate(zip(ce.tolist(), pred.tolist())):
        nxt = i + 1
        hit = "✓" if p == ids[0, nxt].item() else "✗"
        print(f"  位置{i:>2} {tokens[i]!r:>10} → 预测 {tokenizer.decode([p])!r:>10}"
              f" (真值 {tokens[nxt]!r}) {hit}"
              f"  loss={loss_i:7.3f}  ppl={math.exp(loss_i):9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
