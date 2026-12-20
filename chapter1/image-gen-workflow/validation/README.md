# validation 用例标签索引（2026-12-18 整理）

> 命名惯例：作者档保留原始 run_id（README 有引用）；本项目自有档在 demo 笔记中以语义名引用。
> 整理原则：有分析价值/被 README 引用 → 保留；中间迭代与排障重复档 → 删除（错误全文已录 demo 笔记排障节）。

| 目录 | 用例标签 | 处置 |
| --- | --- | --- |
| `real_20260821T014302Z` | 作者失败留证：kimi-k3 显式 temperature=0.3 被 400 拒（README 引用"留证保留"） | 保留 |
| `real_20260821T014534Z` | 作者：3 具体需求 × 2 路线，6 次成功（README 引用） | 保留 |
| `real_20260821T020405Z` | 作者：2 宽泛需求 × 2+1 路线，5 次成功（README 引用） | 保留 |
| `real_20260821T034800Z` | 作者中间迭代（4 runs，README 未引用） | **删除** |
| `real_20260821T035022Z` | 作者中间迭代（6 runs，README 未引用） | **删除** |
| `real_20260821T035902Z` | 作者碎片测试（仅 1 run native_gemini_pro） | **删除** |
| `real_20260821T040450Z` | **作者正式档：15/15 全成**（README 引用 + sha256；含耳机海报 negative_prompt 文案丢失案例与 actual_prompt 嵌套扩写） | 保留 |
| `real_20261218T081129Z` | 本项目首跑 0/15：proxy socks scheme 三类失败（错误全文已录 demo 排障节，archive 无增量信息） | **删除** |
| `real_20261218T081534Z` | v1 全剥代理重跑 0/15：改写通/生图断（排障矩阵第二格，结论已录 demo） | **删除** |
| `real_20261218T083624Z__v2-mixed-4of15` | **v2 通过档 4/15（第 5 张 windowsill 已手动轮询恢复）**：workflow 5 图全齐（评分表首战对象，demo Phase B/C 实测记录） | 保留 |
| `latest.json` | runner 维护的最新档指针 | 保留 |

> 注：删除与保留的判定依据见 demo 笔记「Phase B/C 实测记录」与「排障」节；`outputs/` 目录（成图与 calls）按 .gitignore 不入库。
