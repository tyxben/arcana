# Arcana

**面向生产环境的轻量 Python Agent Runtime —— 硬预算预检与零依赖 SQLite 跨重启续跑、缓存感知多模型计费、大输出无损分页回取与安全 MCP 工具隔离。**

[English](./README.md) | 简体中文 | [在线文档](https://tyxben.github.io/arcana/) | [更新日志](./CHANGELOG.md) | [设计宪章](./CONSTITUTION.md)

[![PyPI](https://img.shields.io/pypi/v/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![Python](https://img.shields.io/pypi/pyversions/arcana-agent)](https://pypi.org/project/arcana-agent/)
[![License](https://img.shields.io/github/license/tyxben/arcana)](./LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/tyxben/arcana/ci.yml?label=tests)](https://github.com/tyxben/arcana/actions)
[![Coverage](https://img.shields.io/codecov/c/github/tyxben/arcana)](https://codecov.io/gh/tyxben/arcana)

---

![Arcana v1.5.0 硬预算熔断暂停与 SQLite 跨重启恢复演示](./docs/assets/arcana-demo.gif)

*无需任何 API Key，一条命令在本地复现上图完整流程：*

```bash
pip install arcana-agent
python examples/21_budget_pause_resume_showcase.py
```

---

## 为什么做 Arcana

大多数 Agent 框架写 Demo 很爽，但一旦跑进 20 轮以上的真实生产任务，最先崩掉的永远是这四件事：

1. **账单失控，停了又白跑**：要么事后才发现超预算，要么触顶直接抛异常崩溃，把前面十几分钟的工具上下文全丢光。
2. **大工具输出撑爆上下文或静默丢字**：读一个 200KB 的代码或日志文件，直接把窗口打满；硬截断又会让模型凭空瞎编中间内容。
3. **MCP 与工具接入缺少安全底线**：MCP Server 连接失败泄露孤儿进程、`inputSchema` 驼峰字段丢失、或者外部 MCP 工具静默覆盖本地需人工审批的高危工具。
4. **国内/海外多模型切换碎片化**：在 Claude、OpenAI、Gemini 与 DeepSeek、Kimi、MiniMax、GLM、Ollama 之间切换时，缓存计费、推理模型 `max_tokens`、流式中断记账各自踩坑。

Arcana 把运行时当作 **Agent OS** 来设计：**策略归模型**（一次调用能答完就直接回答，需要时才进多轮工具循环），**边界归运行时**——预算、上下文窗口、权限、护栏、子进程隔离、Checkpoint 与不可篡改 JSONL Trace 全部由运行时硬兜底，并由 **2,200+ 自动化测试**与可执行宪章不变量锁死。

---

## 30 秒快速上手

```bash
pip install arcana-agent                   # 核心包（内置 DeepSeek / OpenAI / Kimi / MiniMax / GLM / Ollama）
pip install arcana-agent[anthropic]        # + Anthropic Claude（兼容 anthropic SDK v2+）
pip install arcana-agent[all-providers]    # 全部模型提供商
```

```python
import asyncio
import arcana

async def main():
    result = await arcana.run("总结这份线上故障时间线", api_key="sk-xxx")
    print(result.output)
    print(f"费用: ${result.cost_usd:.4f} | Tokens: {result.tokens_used}")

asyncio.run(main())
```

一行参数切换国内外主流模型——工具、硬预算、结构化输出契约完全复用：

```python
# Claude（支持 Claude 3 / 4 / 4.5 / 4.6 / 4.7 / 5 缓存读写折扣计费）
result = await arcana.run(
    "审查这段代码改动",
    provider="anthropic",
    model="claude-sonnet-4-6",
    api_key="sk-ant-xxx",
)

# DeepSeek / Kimi / MiniMax / GLM / OpenAI / Gemini / Ollama
result = await arcana.run("审查这段代码改动", provider="deepseek", api_key="sk-xxx")
```

---

## v1.5.0 生产级硬能力

- **Pre-Flight 硬预算与窗口封顶**：发请求前自动估算输入（含工具参数、消息 framing、多字节非 ASCII 与十六进制/Base64 高熵启发式，并按服务端实际 `prompt_tokens` 动态校准），同步钳制单次 `max_tokens` 不越过上下文窗口、Token 余额与 USD 余额；响应一返回即刻落账，流式提前 `aclose()` 或工具中途取消也不丢已计费 Token。
- **按真实模型与缓存折扣计费**：内置 Claude 3–5（Opus / Sonnet / Haiku / Fable / Mythos）、GPT-4o/4.1/5、o1/o3/o4、Gemini 2.0/2.5/3、DeepSeek、Kimi、MiniMax 费率与 prompt cache 读写折扣；私有或新模型可通过 `register_model_capabilities()` 注册。
- **零 Redis / Temporal 的断点续跑（SQLite）**：配置 `on_budget_exceeded="pause"` + `SQLiteStorageBackend("./state.db")`，预算触顶时先落盘 SHA-256 校验快照再优雅暂停；进程重启后用全新 `Runtime` 调用 `resume(run_id, additional_budget=..., response_format=...)` 无损续跑，Pydantic 结构化校验与 JSONL Trace 时间线完整衔接。
- **大输出无损外溢与分段 `recall`**：L0–L3 分级工作集压缩 + 硬窗口上限；支持超大工具输出外溢留存，并通过 `recall(ref, offset, limit)` 逐页精确取回原文，即使在 12k 小窗内也能 100% 还原 200KB 文件。
- **MCP 与工具生产加固**：`PermissionPolicy`、`GuardrailDecision`（`fnmatch` 匹配）、默认剥离 `*_API_KEY`/`*_SECRET` 的 `SubprocessBackend`；MCP 支持 `BaseException` 子进程回滚、重名服务拒绝、禁止覆写本地工具、保留 `inputSchema` 驼峰字段与 JSON Schema union 类型校验。

---

## 坦诚选型对比：什么时候该选 Arcana？

| 维度 | **Arcana** | LangGraph | PydanticAI | OpenAI / Claude 官方 SDK |
|---|---|---|---|---|
| **核心心智模型** | 带硬边界的 Python Runtime（策略归模型） | 显式状态机图编排 DSL | 类型安全 Agent + 依赖注入 | 厂商原生 Agent 循环 |
| **硬预算预检 + 跨重启续跑** | 开箱即用（零依赖 SQLite） | 有持久化，预算熔断需自建 | 有 Usage 限额，无内置 SQLite 暂停续跑 | 偏单厂商，无跨模型 USD 暂停续跑 |
| **多模型缓存精准计费** | 内置 8 家（原生一等支持 DeepSeek/Kimi/MiniMax/GLM） | 需接外部平台 | 需接外部平台 | 偏单厂商 |
| **大输出与上下文上限控制** | L0–L3 压缩 + 外溢留存 + 分页 `recall` | 手写 Reducer | 手写 History Processor | 厂商内置或手写 |
| **MCP 与工具安全隔离** | 权限策略 + 护栏 + 子进程剥离密钥 + MCP 防覆写回滚 | 需自定义中间件 | 工具 Hook + MCP 客户端 | 适配各自生态 |
| **最适合谁** | 需要多模型自由切换、严控成本与安全边界的生产长任务 Agent | 需要严格确定性 DAG 编排与可视化图调试的团队 | 强绑定 Pydantic / Logfire 的类型优先应用 | 深度绑定单一模型厂商的团队 |

**什么时候不该选 Arcana**：如果你核心诉求是拖拽式可视化画布、严格逐节点图编排 DSL，或者全栈绑定单一云厂商托管平台，LangGraph 或厂商官方 SDK 会更顺手。如果你想要纯 Python、国内外模型无缝混用、以及能离线验证的硬预算与重启恢复保证，Arcana 就是为此而生的。

---

## 核心代码示例

### 1. 硬预算暂停 + SQLite 跨重启恢复（保留结构化输出）

```python
from pydantic import BaseModel
from arcana.storage import SQLiteStorageBackend

class AuditReport(BaseModel):
    risk_level: str
    findings: list[str]

runtime = arcana.Runtime(
    providers={"anthropic": "sk-ant-xxx", "deepseek": "sk-xxx"},
    tools=[fetch_metrics],
    budget=arcana.Budget(max_cost_usd=0.50, max_iterations=10),
    on_budget_exceeded="pause",
    storage=SQLiteStorageBackend("./arcana_state.db"),
    trace=True,
)

result = await runtime.run("排查账单服务延迟飙升", response_format=AuditReport)
if result.status == "paused":
    # 同进程或重启后的全新 Runtime 均可无损恢复：
    result = await runtime.resume(
        result.run_id,
        additional_budget=arcana.Budget(max_cost_usd=1.00, max_iterations=10),
        response_format=AuditReport,
    )
print(result.parsed.risk_level, f"${result.cost_usd:.4f}")
```

### 2. 带语义提示的工具、护栏与子进程密钥隔离

```python
from arcana.contracts import GuardrailAction, GuardrailDecision, GuardrailEntry
from arcana.tool_gateway import SubprocessBackend

@arcana.tool(
    when_to_use="查询指定服务的实时延迟与错误率",
    what_to_expect="返回 p99 延迟和错误率文本",
    side_effect="read",  # 只读工具自动并发，写工具自动串行
)
def fetch_metrics(service: str) -> str:
    return f"{service}: p99=42ms, err=0.01%"

def block_destructive(req):
    if "rm -rf" in str(req.arguments):
        return GuardrailDecision(
            guardrail_name="block_destructive",
            action=GuardrailAction.BLOCK,
            reason="策略禁止执行破坏性删除命令。",
        )
    return GuardrailDecision(
        guardrail_name="block_destructive",
        action=GuardrailAction.ALLOW,
        reason="ok",
    )

runtime = arcana.Runtime(
    providers={"deepseek": "sk-xxx"},
    tools=[fetch_metrics],
    guardrails=[GuardrailEntry(guardrail=block_destructive, matcher="shell_*")],
)
backend = SubprocessBackend(timeout_ms=10_000)  # 默认剥离 *_API_KEY / *_SECRET
```

### 3. 多 Agent 协作（不强绑拓扑，共享预算与 Trace）

```python
async with runtime.collaborate(budget=arcana.Budget(max_cost_usd=2.0)) as pool:
    researcher = pool.add("researcher", system="只收集可验证的一手事实。")
    writer = pool.add("writer", system="输出简洁可执行的技术简报。")

    findings = await researcher.send("对比 SQLite WAL 与 Postgres 做 Agent Checkpoint 的取舍")
    brief = await writer.send(f"基于以下事实整理一页结论：\n{findings.content}")
```

---

## 精选可运行示例

推荐优先跑这 4 个脚本（前两个**不需要任何 API Key**）：

- [`examples/21_budget_pause_resume_showcase.py`](./examples/21_budget_pause_resume_showcase.py) — **零密钥一镜到底演示**：缓存折扣计费、硬 USD 预算暂停、SQLite 跨重启 `resume(..., response_format=...)` 与统一 Trace（加 `--live` 可跑真实模型）。
- [`examples/17_context_benchmark.py`](./examples/17_context_benchmark.py) — **零密钥基准测试**：L0–L3 上下文压缩保真度与 Token 节省实测。
- [`examples/19_durable_sqlite_pause_resume.py`](./examples/19_durable_sqlite_pause_resume.py) — 真实模型下的双进程 SQLite 暂停/续跑。
- [`examples/20_safe_tools_and_skill_evolution.py`](./examples/20_safe_tools_and_skill_evolution.py) — `SubprocessBackend` 密钥剥离、护栏与离线 `SKILL.md` 进化提案。

更多示例见 [`examples/README.md`](./examples/README.md)。

---

## 支持的模型提供商

**Anthropic (Claude)** | **OpenAI** | **Google Gemini** | **DeepSeek** | **Kimi (Moonshot)** | **MiniMax** | **GLM (智谱)** | **Ollama**

需要 **Python 3.11+**，MIT 协议开源。
