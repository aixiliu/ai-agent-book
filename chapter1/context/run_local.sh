#!/usr/bin/env bash
# 实验 1-1 本地模型运行包装：
# 1) 摘掉公司代理变量（内网端点不应走 HK 代理，且 httpx 无法解析 socks:// scheme）
# 2) 从 .env 读 MODEL_NAME 自动注入 --model（run_experiment 不读该 env，
#    不传会落到注册表占位符 local-model 并 404）
# 用法：./run_local.sh --provider local --modes full
cd "$(dirname "$0")"

MODEL_NAME=$(grep -E '^MODEL_NAME=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d '[:space:]')
if [ -n "$MODEL_NAME" ] && ! printf '%s\n' "$@" | grep -q -- '--model'; then
    set -- "$@" --model "$MODEL_NAME"
fi

# 默认跑实验主脚本；可用 RUN_SCRIPT=check_tool_support.py ./run_local.sh 换脚本
SCRIPT="${RUN_SCRIPT:-run_experiment_1_1.py}"

# 剥离代理 + 剥离 LOCAL_LLM_* 残留导出（shell 里 source 过旧 .env 的残留会
# 因 load_dotenv 默认不覆盖已有环境变量而压住 .env 新值——2026-12-16 实证教训）
exec env -u all_proxy -u ALL_PROXY -u http_proxy -u https_proxy \
    -u HTTP_PROXY -u HTTPS_PROXY -u NO_PROXY -u no_proxy \
    -u LOCAL_LLM_BASE_URL -u LOCAL_LLM_API_KEY -u MODEL_NAME -u MODEL_MAX_TOKENS \
    uv run python "$SCRIPT" "$@"
