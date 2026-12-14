# web-search-agent mock 搜索 provider 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 chapter1/web-search-agent 加 `--provider mock`：本地 vLLM 7B（your-local-model）用预置搜索结果驱动真实 ReAct 循环，零外部搜索 Key。

**Architecture:** 照仓库既有 provider 扩展模式（specstream/tapline/searchapi）：新模块 `mock_search.py`（schema + 可编辑字典 + `search_impl`），`agent.py` 五处新增分支 + `max_tokens` 可覆盖参数，`main.py` 两个 CLI 参数。mock 的 `search_impl` 返回字符串（现有循环已兼容 str/dict 两种工具返回）。

**Tech Stack:** Python 3，pytest（`pythonpath = .`，conftest 断外网），OpenAI SDK（模型侧照常走真实端点；单测用 httpx.MockTransport 假冒）。

**Spec:** `docs/superpowers/specs/2026-12-14-web-search-agent-mock-provider-design.md`

## Global Constraints

- 先建分支再动代码：仓库当前处于 detached HEAD，执行任何任务前先 `git checkout -b feat/mock-search-provider`。
- 所有 agent.py / main.py 改动必须是**新增分支/新增参数**，不修改既有 provider 的任何行为分支。
- `mock_search.search_impl` 签名与兄弟模块一致：`search_impl(arguments: dict[str, Any], *, timeout: float)`（timeout 接受但忽略——纯本地无网络）。
- 字典初始条目 = 离线轨迹两条查询及结果原文（用户要求：先让 offline 的 2 个问题在 7B 上提问）。原文取自 `agent.py` `run_offline_demo` 的两条 observation（去掉「（示例结果）」前缀，输出时统一加「（mock 结果）」前缀）。
- 命中匹配规则：`query.lower()` 后，字典条目的**全部**关键词是其子串即命中；条目按「具体在前、宽泛在后」排序，返回第一个命中。
- 单测禁止外网（conftest 已强制）；真实端点验证放在 Task 4 手工执行。
- 提交信息用中文正文 + 常规前缀（feat/test），不加 Co-Authored-By 以外的尾注。

## Review Focus

1. **7B 的查询与字典键不完全一致**（实测 7B 提出 `"Moonshot AI Context Caching 技术"`，离线键为 `"Moonshot AI Context Caching 是什么"`）→ 只要包含 `context caching` 就应命中定义条目。测试：Task 1 `test_variant_query_with_different_suffix_still_hits`。
2. **大小写混排**（7B 可能输出 `Context Caching`）→ 匹配前必须 lower。测试：Task 1 `test_query_matching_is_case_insensitive`。
3. **空/非字符串 query** → 返回 `{"error": ...}` 而非抛异常，ReAct 循环不断。测试：Task 1 `test_blank_query_returns_error_dict`。
4. **未命中查询** → 返回可读的「无结果」文本引导模型换词或收尾，而非空串。测试：Task 1 `test_unknown_query_returns_guidance_text`。
5. **不传 max_tokens 时行为与现状一致**（Kimi 路径 max_tokens=32768 不变）→ 新参数必须默认 None。测试：Task 3 `test_default_max_tokens_unchanged`。

---

### Task 1: mock_search.py 模块（schema + 字典 + search_impl）

**Files:**
- Create: `chapter1/web-search-agent/mock_search.py`
- Test: `chapter1/web-search-agent/tests/test_mock_search.py`

**Interfaces:**
- Produces（后续任务依赖，名字与类型照抄）:
  - `MOCK_SEARCH_TOOL: dict` —— OpenAI function schema，`function.name == "web_search"`，`required == ["query"]`
  - `MOCK_RESULTS: tuple[tuple[tuple[str, ...], str], ...]` —— （关键词元组, 预置结果文本）条目，具体在前
  - `search_impl(arguments: dict[str, Any], *, timeout: float) -> str | dict[str, str]` —— 命中/未命中返回 str，空 query 返回 `{"error": str}`

- [ ] **Step 1: 建分支并写失败测试**

先 `git checkout -b feat/mock-search-provider`。测试文件按 `tests/test_searchapi_search.py` 的 import 风格（`import mock_search`），覆盖：

```python
"""Offline tests for the mock search provider."""

import mock_search

def test_tool_schema_declares_web_search_with_required_query():
    fn = mock_search.MOCK_SEARCH_TOOL["function"]
    assert fn["name"] == "web_search"
    assert fn["parameters"]["required"] == ["query"]

def test_offline_query_one_hits_definition_entry():
    out = mock_search.search_impl({"query": "Moonshot AI Context Caching 是什么"}, timeout=1)
    assert out.startswith("（mock 结果）")
    assert "上下文缓存" in out

def test_offline_query_two_hits_scenario_entry():
    out = mock_search.search_impl({"query": "Context Caching 适用场景 计费"}, timeout=1)
    assert "多轮对话" in out and "计费" in out

def test_variant_query_with_different_suffix_still_hits():
    out = mock_search.search_impl({"query": "Moonshot AI Context Caching 技术"}, timeout=1)
    assert "上下文缓存" in out

def test_query_matching_is_case_insensitive():
    out = mock_search.search_impl({"query": "What is CONTEXT CACHING?"}, timeout=1)
    assert "上下文缓存" in out

def test_unknown_query_returns_guidance_text():
    out = mock_search.search_impl({"query": "今天的天气"}, timeout=1)
    assert "未找到" in out

def test_blank_query_returns_error_dict():
    assert "error" in mock_search.search_impl({"query": "  "}, timeout=1)
```

场景条目必须排在定义条目**之前**（两条 offline 查询都含 `context caching`，顺序错了第二条查询会命中定义条目）——上面的 `test_offline_query_two_hits_scenario_entry` 钉住这一点。

- [ ] **Step 2: 跑测试确认失败**

Run: `cd chapter1/web-search-agent && python -m pytest tests/test_mock_search.py -v`
Expected: FAIL（`No module named 'mock_search'`）

- [ ] **Step 3: 实现 mock_search.py**

模块 docstring 说明「本地预置搜索结果，零网络」。结构照 `specstream_search.py`：常量 `MOCK_SEARCH_TOOL`（description 写「返回本地预置的搜索摘录（离线演示用）。」）→ `MOCK_RESULTS`（两条，文本从 `agent.py` 的 `run_offline_demo` L621-623 / L629-630 原样取，去「（示例结果）」前缀；关键词元组分别为 `("适用场景", "计费")` 和 `("context caching",)`）→ `search_impl`（blank query 检查同兄弟模块返回 `{"error": "web_search 需要非空的 query 字符串"}`；`q = query.lower()` 后按序 `all(k in q for k in keywords)`；命中返回 `f"（mock 结果）{text}"`；未命中返回 `f"（mock 结果）未找到与「{query.strip()}」相关的结果。请换一组更具体的关键词，或基于已有信息作答并说明信息不足。"`）。

- [ ] **Step 4: 跑测试确认全绿**

Run: `python -m pytest tests/test_mock_search.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add chapter1/web-search-agent/mock_search.py chapter1/web-search-agent/tests/test_mock_search.py
git commit -m "feat: 新增 mock 搜索后端模块（预置结果字典 + web_search schema）"
```

---

### Task 2: agent.py 接入 mock provider

**Files:**
- Modify: `chapter1/web-search-agent/agent.py`（L119 白名单、`_get_tools` L183 附近、L323 提示词元组、L452 reasoning 元组、L488-503 分发链、顶部 import）
- Test: `chapter1/web-search-agent/tests/test_mock_search.py`（追加 agent 级测试）

**Interfaces:**
- Consumes: Task 1 的 `MOCK_SEARCH_TOOL` / `search_impl`
- Produces: `WebSearchAgent(api_key=..., base_url=..., search_provider="mock")` 可构造、`_get_tools()` 返回 mock schema、系统提示走通用分支、循环分发到 `mock_search.search_impl`

- [ ] **Step 1: 追加失败测试**

```python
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
```

（`WebSearchAgent(api_key="model-key", search_provider="searchapi")` 是 test_searchapi_search.py 里现成的离线构造先例，mock 同理不触网。）

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_mock_search.py -v`
Expected: 新增 3 个 FAIL（`未知搜索后端: mock`）

- [ ] **Step 3: 五处插入（全部为新增，不动既有分支）**

1. 顶部 import 区：`import mock_search`（与 `import searchapi_search` 等并列）。
2. L119 白名单元组加 `"mock"`（**不加**任何搜索 key 校验分支——mock 无需 key）。
3. `_get_tools()` 在 searchapi 分支后加：`if self.search_provider == "mock": return [mock_search.MOCK_SEARCH_TOOL]`。
4. `_get_system_prompt()` L323 元组 `("parallel", "specstream", "tapline", "searchapi")` 加 `"mock"`（沿用通用提示词）。
5. `search_and_answer()` L452 的 reasoning 保留元组同加 `"mock"`；分发链在 searchapi `elif` 之后加 `elif tool_call_name == "web_search" and self.search_provider == "mock": tool_result = mock_search.search_impl(tool_call_arguments, timeout=self._request_timeout)`。

- [ ] **Step 4: 跑测试确认全绿**

Run: `python -m pytest tests/test_mock_search.py tests/test_agent.py -v`
Expected: 全部 PASS（test_agent.py 无回归）

- [ ] **Step 5: Commit**

```bash
git add chapter1/web-search-agent/agent.py chapter1/web-search-agent/tests/test_mock_search.py
git commit -m "feat: agent 接入 mock 搜索后端（白名单/工具声明/分发/通用提示词）"
```

---

### Task 3: max_tokens 可覆盖 + main.py CLI 参数

**Files:**
- Modify: `chapter1/web-search-agent/agent.py`（`__init__` 签名 L106-108、L173）
- Modify: `chapter1/web-search-agent/main.py`（`--provider` choices L153 与帮助文本、新增 `--max-tokens`、L208-214 构造透传）
- Test: `chapter1/web-search-agent/tests/test_mock_search.py`（追加 CLI 端到端离线测试）

**Interfaces:**
- Produces: `WebSearchAgent(..., max_tokens: Optional[int] = None)`（None → 32768 现状不变）；`main.py` 新增 `--max-tokens INT`（默认 None）；`--provider` 合法值增加 `mock`

- [ ] **Step 1: 追加失败的 CLI 端到端测试（离线，MockTransport）**

照 `test_searchapi_search.py::test_searchapi_cli_passes_search_evidence_to_the_model` 的 httpx.MockTransport 模式改写：无需搜索 key 环境变量，`cli.main([question, "--provider", "mock", "--api-key", "test-key", "--max-tokens", "2048", "--max-steps", "3", "--quiet", "--output", str(output)])`。断言：

- 第 1 次模型请求 `payload["tools"]` 只有 `web_search`，且 `payload["max_tokens"] == 2048`；
- 第 2 次请求末条消息 `content` 含「（mock 结果）」（str 直接作为工具消息，非 JSON）；
- 输出 JSON `saved["search_provider"] == "mock"`；
- 第 1 轮模型返回 tool_calls（query 用 `"Context Caching 是什么"`），第 2 轮返回普通 content 收尾。

同文件追加：

```python
def test_default_max_tokens_unchanged():
    agent = WebSearchAgent(api_key="k", base_url="http://localhost:9/v1",
                           search_provider="mock")
    assert agent.max_tokens == 32768

def test_max_tokens_override():
    agent = WebSearchAgent(api_key="k", base_url="http://localhost:9/v1",
                           search_provider="mock", max_tokens=2048)
    assert agent.max_tokens == 2048
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/test_mock_search.py -v`
Expected: CLI 测试 FAIL（`argument --provider: invalid choice: 'mock'`）；max_tokens 两条 FAIL（`unexpected keyword 'max_tokens'`）

- [ ] **Step 3: 实现**

- `agent.py` `__init__` 关键字参数加 `max_tokens: Optional[int] = None`；L173 改为 `self.max_tokens = max_tokens if max_tokens is not None else 32768`（注释说明 8192 上下文实例需要调小）。
- `main.py` choices 加 `"mock"`，帮助文本追加「mock=本地预置搜索结果（无需搜索 Key，配合 --base-url 指向本地 OpenAI 兼容端点）」；新增 `--max-tokens`（`type=int, default=None`，帮助注明「输出预算；8192 上下文的本地实例建议 2048」）；构造处透传 `max_tokens=args.max_tokens`。

- [ ] **Step 4: 全量测试确认绿（含既有套件同步检查）**

Run: `cd chapter1/web-search-agent && python -m pytest -v`
Expected: 全 PASS。若 `test_main.py` / `test_examples.py` 断言 provider choices 列表而失败，按新增 `"mock"` 同步其期望后重跑。

- [ ] **Step 5: Commit**

```bash
git add chapter1/web-search-agent/agent.py chapter1/web-search-agent/main.py chapter1/web-search-agent/tests/test_mock_search.py
git commit -m "feat: --provider mock 与 --max-tokens 覆盖（默认行为不变）"
```

---

### Task 4: 真实端点验证（手工，不进 pytest）

**Files:** 无代码改动；验证结果记录在会话输出中。

**Interfaces:**
- Consumes: Task 1-3 全部产物；`chapter1/context/.env` 的 `LOCAL_LLM_API_KEY`

- [ ] **Step 1: 真实跑通 offline 第 1 问（用户要求：offline 的 2 个问题在 7B 上提问）**

Run（在 chapter1/web-search-agent/ 下；摘代理 + 用 context/.env 的 key）:

```bash
set -a && source ../context/.env && set +a
env -u all_proxy -u ALL_PROXY -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
  python main.py "Moonshot AI 的 Context Caching 是什么技术？" \
  --provider mock --base-url http://localhost:8000/v1 \
  --model your-local-model --api-key "$LOCAL_LLM_API_KEY" \
  --max-tokens 2048 --max-steps 5 --output trace-real.json
```

Expected: 终端打印真实 ReAct 轨迹——💭 模型思考 → 🔧 `web_search` 调用（query 含 context caching 字样）→ 👀 观察=「（mock 结果）上下文缓存…」→ 可能第 2 轮再查（若模型问「适用场景/计费」则命中场景条目）→ ✅ 最终答案综合预置内容。`trace-real.json` 里 `api_turns` 有真实 vLLM 响应留痕。任一环节 400/超时则按 Review Focus 排查（代理变量、max_tokens）。

- [ ] **Step 2: 若模型未自发问第 2 问，补跑验证场景条目**

Run: 同上命令，问题换为 `"Context Caching 有哪些适用场景，计费如何？"`
Expected: 轨迹中出现「（mock 结果）常见于多轮对话…」观察。此项证明字典两条目都可被 7B 命中。

- [ ] **Step 3: 收尾提交（验证产物不入库）**

`trace-real.json` 不提交（含真实请求留痕，属验证产物）。确认 `git status` 只剩预期文件后，如有测试同步的遗漏修复一并提交。

---

## Self-Review 记录

- **Spec 覆盖**: 设计 6 条设计项 → Task 1（模块）Task 2（五处插入）Task 3（max_tokens+CLI+测试）Task 4（运行命令+验证）；「留给实现者」的未命中文案、前缀、测试同步已分别钉在 Task 1 Step 3 / Task 1 Step 3 / Task 3 Step 4。无缺口。
- **类型一致性**: `search_impl(arguments, *, timeout)` 三处引用一致；`MOCK_SEARCH_TOOL` 名字与 Task 2 `_get_tools` 引用一致；`max_tokens: Optional[int] = None` 与 CLI `--max-tokens` 透传一致。
- **Review Focus**: 5 条全部有对应测试（Task 1×4、Task 3×1）。
- **比例**: 计划 ≈ 设计文档长度，无代码转录（实现体只给结构要点，正文留给实现者）。
