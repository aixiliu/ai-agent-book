# web-search-agent 本地 mock 搜索 provider 设计

- 日期: 2026-12-14
- 状态: 待批准
- 范围: `chapter1/web-search-agent/`

## 意图

让本地 vLLM 7B（`your-local-model` @ `http://localhost:8000/v1`，即实验 1-1 的 signaling 实例）用**预置搜索结果**驱动**真实 ReAct 循环**：循环、tool_calls、上下文组装全部为真，仅 `web_search` 的返回内容为预置。零 Moonshot / 外部搜索 key，用于第一章教学演示。

## 目标 / 非目标 / 反目标

- **目标**: `--provider mock` 一条命令跑通「真模型 + 预置搜索」完整轨迹；字典可编辑加主题；未命中查询走「无结果」路径（让模型演示信息不足时的行为）。
- **非目标**: 不做真实联网；不支持多工具并行；不改任何现有 provider 的行为。
- **反目标**: 破坏实验 1-2 既有验收脚本的可复现性。

## 约束

- 实例 `max_model_len=8192`；[agent.py](../../../chapter1/web-search-agent/agent.py) 现写死 `max_tokens=32768`（L173）→ 必须可覆盖，否则首发请求即 400。
- 本机公司代理会吞内网请求 → 运行命令必须摘代理变量（`chapter1/context/run_local.sh` 的模式）。
- `tests/conftest.py` 已断外网 → mock 实现天然可测。
- 沿用仓库既有扩展模式：specstream / tapline / searchapi 各为「小模块 + 四个插入点」。

## 方案取舍

**接线方式**
- ✅ 兄弟模块 + 插入点：与仓库三次既有 provider 扩展完全同构，改动小且可叠加。
- ❌ 独立新脚本：工具分发写死在 `search_and_answer` 的 if/elif 链里，绕开需整段重写循环，复制的代码远多于插入点。

**mock 数据形态**
- ✅ 可编辑小字典（用户已选）：模块顶部字典，改几行就能加主题；未命中有兜底文案，能演示「查→无结果→换词再查」的多轮轨迹。
- ❌ 固定两条：换问题就看不到多轮搜索。
- ❌ 外置 JSON：为几个词条引入文件 IO，过重。

## 设计

1. **新文件 `mock_search.py`**：
   - `MOCK_SEARCH_TOOL`：`web_search` 函数 schema，格式对齐既有 provider 模块；
   - `MOCK_RESULTS`：模块顶部的可编辑字典（键为关键词，值为预置结果文本），初始条目沿用 `run_offline_demo` 的两条 Context Caching 结果原文；
   - `search_impl(args)`：query 对字典键做子串匹配，命中返回预置文本，未命中返回「（mock 搜索）未找到与「…」相关的结果…」。
2. **agent.py 四处插入**（均为新增分支，不动现有分支）：
   - `__init__` 白名单元组加 `"mock"`（无需搜索 key 校验）；
   - `_get_tools()` 加 `mock` 分支返回 `MOCK_SEARCH_TOOL`；
   - `search_and_answer()` 分发链加 `elif` 调 `mock_search.search_impl`；
   - `_get_system_prompt()` 的第三方 provider 元组加 `"mock"`（沿用通用搜索提示词）。
3. **max_tokens 覆盖**：`WebSearchAgent.__init__` 加可选参 `max_tokens=None`（None → 维持 32768 现状）；`main.py` 加 `--max-tokens` 传入。
4. **main.py**：`--provider` choices 加 `"mock"` + 中文帮助文本。
5. **测试**：新增 `tests/test_mock_search.py`（命中 / 未命中 / schema 合法性）；实现时确认 `test_main.py` / `test_agent.py` 是否断言 provider choices 需同步。
6. **运行命令**（写入设计，README 不动）：

   ```bash
   cd chapter1/web-search-agent
   env -u all_proxy -u ALL_PROXY -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
     python main.py "Moonshot AI 的 Context Caching 是什么技术？" \
     --provider mock \
     --base-url http://localhost:8000/v1 \
     --model your-local-model \
     --api-key "<LOCAL_LLM_API_KEY 的值>" \
     --max-tokens 2048 --max-steps 3 --output trace.json
   ```

## 留给实现者

- 未命中文案的具体措辞；
- `test_main.py` / `test_agent.py` 同步范围（实现时确认）；
- mock 观察文本是否加「（mock 结果）」前缀以便与真实返回区分（建议加，与离线轨迹的「（示例结果）」一致）。
