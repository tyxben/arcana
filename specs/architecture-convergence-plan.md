# Arcana 架构现状体检与收敛规划

**Status**: Accepted (Rev 4.1 — 全部 Open Questions 已决议；路线图拆分为 `v1.4.0` / `v1.5.0` / `v1.6.0` / `v2.0.0` 四个版本，见 §5 与 §7)  
**Date**: 2026-12-07  
**Baseline**: `v1.3.1`（commit `13a79ab`，`1,910 passed`，`mypy src/` 165 files clean，`ruff` clean）  
**Related**: `specs/memory-design.md`（上下文与记忆设计；M0–M4 已纳入 §5 版本落点）  
**Scope**: 完全立足当前仓库的真实代码状态与近期生产/多模型踩坑经验，制定务实的工程重构与模块收敛规划；**不以远期概念（如 Agent OS 愿景）作为前提**。

---

## 1. 背景与现实定位

经过 `v1.3.0` / `v1.3.1` 密集的多模型真实跑测（OpenAI / DeepSeek / Anthropic / Gemini 3 / Kimi）与问题修复后，仓库的功能覆盖已经比较全，但在修复过程中暴露出明显的结构性摩擦：**改动扩散面大、同一套 Agent 存在多处各自拼装的构造点、恢复路径与主路径行为漂移、历史模块体量偏重**。

如果抛开宏大定位，只看 Arcana **今天实际在做什么**，它本质上是一个：

> **多模型 Python Agent Runtime**：负责流式调用与 Fallback、工具权限与沙箱执行、上下文压缩、预算暂停/恢复、以及全链路 Trace 排障。

本文档围绕三个朴素的工程目标做收敛规划：
1. **单一构造与单一循环**：消灭 4 处独立拼参造成的配置漏传，以及 `astream()` / `resume()` 双循环漂移；
2. **核心代码一眼能看懂**：把约 2,000 行的巨型单文件拆成职责单一的小模块，修通能力表（如 `context_window`）断线；
3. **不背没人用的历史债**：在严格遵守 `specs/v1.0.0-stability.md` 稳定性契约的前提下，厘清模块去留与废弃窗口。

---

## 2. 当前代码体检（事实与数据）

### 2.1 包体量分布

当前 `src/arcana/` 共 **165 个 Python 文件，37,160 行代码**：

| 包 / 目录 | 文件数 | 代码行数 (LOC) | 占比 | 现状简评 |
|---|---:|---:|---:|---|
| `runtime/` | 32 | 7,953 | 21.4% | 其中 **17 个文件 / 3,016 行** 是已废弃的 V1 引擎代码 |
| `contracts/` | 28 | 4,315 | 11.6% | 数据契约层，基础扎实，但存在 1 处向 `context/` 的反向运行期依赖 |
| 顶层模块 (`runtime_core.py`, `_session.py`, `_chat_session.py`, `sdk.py`, `__init__.py`) | 5 | 3,827 | 10.3% | `runtime_core.py` 单文件 2,159 行；拆出的 `_session.py`/`_chat_session.py` 仍有反向耦合 |
| `gateway/` | 9 | 3,180 | 8.6% | 多 Provider 适配与重试/Fallback 核心 |
| `cli/` | 3 | 2,698 | 7.3% | `cli/main.py` 1,873 行 + `cli/dx.py` 825 行 |
| `eval/` | 11 | 2,662 | 7.2% | **两套并行评测系统**：V2 的 `EvalGate`（`baseline.py`，CLI 在用）与 V1 的 `EvalRunner`（`runner.py`，仅测试与旧文档在用），且各有一组同名 `EvalCase`/`EvalResult`/`EvalReport` |
| `tool_gateway/` | 10 | 1,954 | 5.3% | 权限、Guardrail、重试与 `SubprocessBackend`，边界较清晰 |
| `context/` | 2 | 1,879 | 5.1% | `builder.py` 单文件 1,874 行，承载过多混合职责 |
| `graph/` | 17 | 1,663 | 4.5% | `StateGraph` 顶层导出且被用户版 `docs/guide/stability.md` 列为稳定；仅 1 个 example；`LLMNode` 绕开预算与 Trace |
| `mcp/` | 9 | 1,246 | 3.4% | MCP 客户端、动态发现与权限准入 |
| `trace/` | 4 | 987 | 2.7% | JSONL 读写、Bundle 与回放 |
| `memory/` | 7 | 932 | 2.5% | 仅 `run_memory.py` 接入 `Runtime`，其余子模块几乎孤立；稳定性文档未归类 |
| `rag/` | 6 | 776 | 2.1% | 仅被 `memory/` 引用，1 个 example 使用；稳定性文档未归类 |
| `storage/` | 4 | 659 | 1.8% | 存储抽象与 `SQLiteStorageBackend`，干净 |
| `utils/` | 5 | 557 | 1.5% | 通用工具与 `models.py` 模型能力表（但 `context_window` 未被任何调用方读取） |
| `observability/` | 3 | 519 | 1.4% | 仅被 `cli`/`eval` 用；**注意：`MetricsHook` 实现的是 V1 `RuntimeHook` 协议**；稳定性文档未归类 |
| `routing/` | 3 | 495 | 1.3% | 意图路由（规则 + LLM 快路径分流） |
| `experimental/` | 2 | 480 | 1.3% | `subagents.py`；稳定性文档未归类（按名称应属 Experimental） |
| `multi_agent/` | 4 | 377 | 1.0% | `AgentPool` / `Channel` / `SharedContext`（`Runtime.collaborate → AgentPool` 属稳定面） |
| `streaming/` | 1 | 1 | 0.0% | 空壳目录（仅 1 行 docstring，全仓零引用） |

### 2.2 巨型文件与高复杂度类

| 位置 | 体量 / 复杂度 | 混杂的职责 |
|---|---|---|
| `src/arcana/runtime_core.py` (`Runtime` 类 `L361-L2142`) | **2,159 行**（单类 1,782 行，15 构造参数，**26 个公开方法**） | Provider 初始化、MCP 接入、Tool/Skill 注册、Budget 账本、事件总线、`run`/`resume`/`stream`/`chat`/`chain`/`run_batch`/`graph`/`collaborate`/`memory` |
| `src/arcana/runtime/conversation.py` (`ConversationAgent`) | **2,007 行**（`__init__` **31 个参数**，`astream()` `L299-L1103` 单方法 **805 行**） | 预算检查、上下文构建与压缩、流式调用、结构化输出兜底、工具派发、`ask_user`/认知拦截、重复调用检测、Checkpoint、诊断注入、Trace 发射 |
| `src/arcana/context/builder.py` (`WorkingSetBuilder`) | **1,874 行**（26 个私有方法） | Token 估算、Skill 选择与注入、L0–L3 保真度压缩、LLM 摘要、Pin/Unpin 状态、tool_call 消息成对修复 |
| `src/arcana/cli/main.py` | **1,873 行** | 所有 CLI 子命令与终端输出逻辑集中在单文件 |
| `src/arcana/gateway/providers/openai_compatible.py` | **1,321 行** | 兼容 OpenAI / DeepSeek / Kimi / GLM / Gemini 3 多种方言与流式解析 |

### 2.3 已核实的全部 6 条反向 / 循环依赖

靠函数内 lazy import 掩盖的运行期反向耦合完整清单：

1. **`contracts` → `context`**（打破底层契约零业务依赖）
   - `src/arcana/contracts/llm.py:108`：`Message.token_count` 导入 `arcana.context.builder._content_text, estimate_tokens`。
2. **`runtime` → `runtime_core`**（下层执行核心反引上层门面）
   - `src/arcana/runtime/conversation.py:908` 与 `src/arcana/runtime/_conversation_checkpoint.py:366` 导入 `arcana.runtime_core.strip_code_fences`。
3. **`runtime_core` ↔ `sdk`**（门面层与顶层 SDK 双向互引）
   - `src/arcana/runtime_core.py:1922,1971` 导入 `arcana.sdk._FunctionToolProvider`；
   - `src/arcana/sdk.py:481-482` 导入 `arcana.runtime_core.Runtime, RuntimeConfig, Budget`。
4. **`_session` → `runtime_core`**（拆出模块反引门面）
   - `src/arcana/_session.py:71` 导入 `arcana.runtime_core.Budget`；
   - `src/arcana/_session.py:257` 导入 `arcana.runtime_core.strip_code_fences`。
5. **`_session` → `sdk`**（内部会话模块反引顶层 SDK）
   - `src/arcana/_session.py:140` 导入 `arcana.sdk.build_content_blocks`。
6. **`_chat_session` → `sdk`**（内部对话会话模块反引顶层 SDK）
   - `src/arcana/_chat_session.py:210` 导入 `arcana.sdk.build_content_blocks`；
   - `src/arcana/_chat_session.py:487` 导入 `arcana.sdk._FunctionToolProvider`。

---

## 3. 核心架构痛点归纳（均已核实到具体缺陷）

这些问题不是“代码洁癖”，而是当前正在线上/实测中制造真实 Bug 的结构根因：

1. **4 处各自手工拼参的 `ConversationAgent` 构造点（而非单条透传链）**
   - 生产代码里存在 **4 处独立构造 `ConversationAgent`** 的入口：`src/arcana/_session.py:214`、`src/arcana/_chat_session.py:464`、`src/arcana/runtime_core.py:842`（`Runtime.resume`）、`src/arcana/runtime_core.py:1002`（`Runtime.stream`）（此外 `eval/baseline.py` 有 5 处 CI 基线用例直接构造，属有意的底层测试，不纳入工厂）。
   - **已经存在的现役 Bug（Runtime 级配置漏传）**：`Runtime.resume`（`runtime_core.py:842-860`）构造 `WorkingSetBuilder` 时未传 `strategy`、`skill_registry`、`max_skills`（恢复后 `ContextStrategy` 与 Skill 注入失效），构造 `ConversationAgent` 时未传 `cognitive_primitives`、`pin_budget_fraction`、`trace_include_prompt_snapshots`、`trace_include_turn_content`、`tool_calling_hint`、`tool_calling_hints`。
     - 注：`timeout_ms` / `max_tokens` / `temperature` 已由 `Runtime._resolve_model_config` 写入 `ModelConfig`，并经 checkpoint 的 `_arcana_run_config`（`_conversation_checkpoint.py:108-116`）在 resume 时恢复，**不属于漏传**；`checkpoint_interval` / `checkpoint_on_error` / `checkpoint_budget_thresholds` 在 4 处构造点均未传、`RuntimeConfig` 也未暴露，属统一默认值，同样不是 resume 特有缺陷。
   - **单次运行参数未持久化（工厂无法单独修复）**：`_arcana_run_config` 只保存 provider / model / temperature / max_tokens / timeout_ms / system_prompt / response_format_schema；单次调用传入的 `skills=[...]`（显式 Skill 选择）、`auto_route`、`max_turns`、`tools` 均未落盘，resume 后必然丢失，需扩展快照。
   - **`Runtime.stream` 与 `run()` 语义不一致**：`stream()` 不传 `state_manager` / `on_budget_exceeded` / `response_format_schema`，导致 `Runtime(on_budget_exceeded="pause")`（`runtime_core.py:410`）在 stream 中被**静默忽略**、直接抛异常（违背宪章 Principle 6 “No Silent Semantic Downgrade”）；且 `RUN_COMPLETE` 事件（`conversation.py:1097-1103`）不携带终态，消费方无法区分 completed / failed / paused。
   - **结论**：仅仅抽象一个 `RunOptions` 防不住 4 处各自拼装的漏项，**必须先收敛成唯一的 Agent 工厂方法**。

2. **`resume_conversation()` 与 `astream()` 双循环严重漂移（实为现役功能缺陷）**
   - `conversation.py:299` 的 `astream()` 与 `_conversation_checkpoint.py:143` 的 `resume_conversation()` 各自维护一套 turn loop。
   - 经逐行比对，当前 `resume_conversation()` **实际缺失了 6 项 `astream()` 已具备的核心行为**：
     1. 周期性 / 预算阈值 / 错误触发的中间 checkpoint（`should_checkpoint` 从未调用）；
     2. `turn_start` / `turn_end` 生命周期事件（仅发射了 `llm_request`/`llm_response`）；
     3. `TURN` 级 Trace 事件写入（`_trace_turn` 从未调用）；
     4. 重复工具调用（spin-loop）检测与 `[Runtime observation]` 注入；
     5. 工具失败诊断简报注入（`_diagnose_tool_failure` → `ErrorDiagnosis`）；
     6. `assessment.failed` 时写入 `state.last_error`（当前 `L418` 仅改了 `status=FAILED`）。
   - **结论**：合并双循环**不是纯重构，而是会补齐上述 6 项行为的 Bugfix**，必须按 Bugfix 规格配齐回归测试。

3. **模型能力表 `context_window` 无人读取，多处硬编码 `128_000`**
   - `src/arcana/utils/models.py:36-190` 已经细致维护了各模型的窗口大小（Claude 200k、Kimi K2 / GPT-5 256k、Gemini 2.5/3 & GPT-4.1 1M），但**全仓没有任何代码读取该字段**。
   - 相反，`128_000` 被硬编码在 **5 处核心路径**（`cognitive.py:231` 仅为参数默认值，运行时由 `conversation.py:223` 传入 `context_builder.budget.total_window` 自动跟随，无需改动）：
     - `src/arcana/runtime_core.py:854`（`Runtime.resume`）
     - `src/arcana/runtime_core.py:993`（`Runtime.stream`）
     - `src/arcana/_session.py:204`（`Session`）
     - `src/arcana/_chat_session.py:404`（`ChatSession`：代码试图读 `provider.profile.context_window`，但 `ProviderProfile`（`openai_compatible.py:247`）**并无此字段**，`getattr` 永远回落到 128k）
     - `src/arcana/runtime/conversation.py:103`（`ConversationAgent.__init__` 默认值）
   - **直接后果**：Gemini（1M）、GPT-4.1（1M）、Claude（200k）等大窗口模型被锁死在 128k，提前压缩、损失信息。
   - **但 128k 同时是事实上的成本护栏**：`ContextStrategy` 的压缩阈值按窗口**比例**计算（<50% 不压缩、50–75% 压缩中段、75–90% LLM 摘要）。若直接换成 1M 窗口，历史要到约 500k token 才开始压缩，而 `arcana.Budget` 默认 `max_tokens=500_000`（累计），一两次调用即可耗尽预算、单轮成本成倍上升。因此修复必须同时引入**绝对上限**，不能单纯放开。
   - **成本护栏本身也不可靠**：`TokenUsage.cost_estimate`（`contracts/llm.py:131-137`）对所有模型统一按 `$0.15/M` 输入、`$0.60/M` 输出估算，不区分模型单价，也不计缓存折扣；`BudgetTracker.add_usage`（`gateway/budget.py:129-139`）按原始 `total_tokens` 累加。所以 `max_cost_usd` 挡不住大窗口带来的真实花费，目前真正起保护作用的只有 token 上限。
   - 默认用满 1M 窗口还违背宪章第 3 条禁令“No Context Hoarding”（“context window is working memory, not a warehouse”）。

4. **V1 引擎移除的真实影响面被低估**
   - V1 并非孤立死代码，仍拖着两处现役模块和一份过时契约文档：
     - `src/arcana/eval/runner.py:20,32`：`EvalRunner` 的 `agent_factory: Callable[[], Agent]` 直接绑定在 V1 `Agent` 上；而 CLI `arcana eval` 实际使用的是基于 V2 的 `EvalGate`（`eval/baseline.py`，`cli/main.py:1806`）。两套系统并行，且 `baseline.py` 自定义的 `EvalCase`/`EvalResult`/`EvalReport` dataclass 与稳定契约 `contracts.eval` 中的同名 Pydantic 模型（`evolution` / `gate` 依赖的那套）重名；
     - `src/arcana/observability/hooks.py:43-48`：`MetricsHook` 实现的是 V1 `RuntimeHook` 协议（`runtime/hooks/base.py`），V1 移除后将直接失效；
     - `engine=` 参数位于 `v1.0.0-stability.md` 稳定面（`v1.3.0` 已发出 `DeprecationWarning`）；
     - **`arcana.contracts.runtime.RuntimeConfig` 被 `v1.0.0-stability.md` §1.4 列为稳定契约**，而它正是 V1 配置类（同文件还有 `StepType` / `StepResult` / `PolicyDecision`），删除 V1 前必须单独走废弃周期，并在迁移说明中与顶层 `arcana.RuntimeConfig`（`runtime_core.RuntimeConfig`）区分；
     - `specs/v2.0.0-stability.md` §4.1 仍写着“V1 未废弃、未排入 v2.0”，与 `v1.3.0` 的真实废弃状态已经脱节。

5. **稳定性契约对模块收敛存在硬约束（不可拍脑袋合并或删除）**
   - `specs/v1.0.0-stability.md` §1.2 明文承诺 `Runtime.collaborate(...) → AgentPool` 属于 **v1.0.0 稳定公共面**；而 `experimental/subagents.py` 不在稳定面内。因此多 Agent 长期主入口只能锚定 `AgentPool`。
   - `StateGraph` / `START` / `END` 在 `src/arcana/__init__.py:12-14` 顶层导出（同时挂有 `Runtime.graph()` / `make_llm_node()` / `make_tool_node()`），且**用户版 `docs/guide/stability.md:50` 已将 `arcana.StateGraph` 列为稳定面**，quickstart 也有完整的 Graph Orchestration 章节。内部规范 `v1.0.0-stability.md` §1.1 虽未列出（`AgentPool` / `Tool` / `StreamEvent` 同样存在规范与指南不一致），但对用户而言它就是承诺过的稳定接口，只能走“废弃 → 移除/外拆”。
   - `graph/` 还是一条**绕开预算与 Trace 的旁路**：`LLMNode`（`graph/nodes/llm_node.py:57`）直接调用 `gateway.generate(request, config)`，`Runtime.make_llm_node()` 只注入 gateway 与 model_config，不经过 `BudgetTracker`、不带 trace context；并自带一套与 `StateManager` 平行的 checkpointer。
   - `rag/` / `memory/` / `observability/` / `graph/` / `experimental/` 在 `v1.0.0-stability.md` 中**既不在 §1 稳定清单、也不在 §2 内部清单**，属未归类状态，需补齐分级（见附录 A）。

6. **805 行单方法与 ~2,000 行巨型文件拖慢所有日常改动**
   - `astream()`（805 行）、`WorkingSetBuilder`（1,874 行）、`Runtime`（1,782 行）把控制流、策略、协议适配混在一起，局部改动风险极高。

---

## 4. 目标依赖架构（不做大重写，只理顺边界）

遵循“**单向依赖、唯一构造工厂、薄门面、核心执行器小而可测**”原则：

```mermaid
flowchart TD
    subgraph L0["L0: 纯工具与底层契约 (零上层业务依赖)"]
        utils["utils (tokens / text / hashing / models)"]
        contracts["contracts (纯 Pydantic Schema, 含 Budget 等基础契约)"]
        contracts --> utils
    end

    subgraph L1["L1: 核心执行内核 (Core Runtime)"]
        storage["storage (Memory / SQLite)"]
        trace["trace (Writer / Reader / Bundle)"]
        gateway["gateway (Providers / Registry / BudgetTracker)"]
        tool_gw["tool_gateway (Gateway / Permission / Subprocess / FunctionTool)"]
        context["context (Builder / Compression / SkillInjector)"]
        runtime["runtime (统一 V2 Turn Loop / Checkpoint / Diagnosis)"]
    end

    subgraph L2["L2: 对外门面与统一装配层"]
        helpers["_config / _content (内部基础数据与内容块辅助，仅依赖 L0)"]
        factory["_agent_factory (唯一 ConversationAgent + WorkingSetBuilder 装配点)"]
        rt_core["runtime_core (薄门面: Runtime + 资源生命周期)"]
        sessions["_session / _chat_session (仅依赖 L0/L1、helpers 与 factory，绝不反引 runtime_core/sdk)"]
        orch["_orchestration (chain / batch 独立执行器)"]
        sdk["sdk (arcana.run / @arcana.tool 顶层入口)"]
        sdk --> rt_core
        rt_core --> factory
        rt_core --> sessions
        rt_core --> orch
        rt_core --> helpers
        sessions --> factory
        sessions --> helpers
        factory --> helpers
    end

    subgraph L3["L3: 可选扩展与离线工具 (单向依赖内核)"]
        mcp["mcp"]
        multi["multi_agent (以 AgentPool 为稳定主入口)"]
        eval["eval (收敛为单一 V2 评测底座 / 门禁 / 离线演进)"]
        cli["cli (排障与交互命令)"]
    end

    L1 --> L0
    L2 --> L1
    L3 --> L2
    L3 --> L1
```

**四条硬性依赖红线（由 `tests/test_architecture_boundaries.py` 静态 AST 锁死）**：
1. `utils/` 与 `contracts/` 不得 import 任何 `context` / `runtime` / `gateway` / `tool_gateway` / `runtime_core` / `_session` / `_chat_session` / `_config` / `_content` / `sdk`；且 `utils/` 自身不得 import `contracts/`（保持为零内部依赖的最底层，当前即满足）；
2. `runtime/` 与 `tool_gateway/` 不得反向 import `runtime_core`、`_session`、`_chat_session` 或 `sdk`；
3. `runtime_core`、`_session`、`_chat_session`、`_config`、`_content` 均不得反向 import `sdk`；`_session` / `_chat_session` / `_config` / `_content` 均不得运行时反向 import `runtime_core`（且 `_config` / `_content` 仅允许依赖 L0 `utils/` 与 `contracts/`）；
4. `runtime/` 不得 import `eval/`（单向约束；`eval` 依赖 `runtime` 属正常方向，当前即满足）。

---

## 5. 四阶段收敛路线图

### 版本落点总览

| 版本 | 定位 | 包含内容 | 粗估 |
|---|---|---|---|
| `v1.4.0` | 修复行为缺陷 + 开启废弃窗口 | PR 1.1–1.3（含 `max_context_tokens` 默认 200k）；Step 2：stream 对齐与 `StreamEvent.status`、全部前置废弃警告、`LLMNode` 预算修复、稳定性分级与宪章修订、`pytest -m live` 烟雾矩阵；`AgentPool` 通用机制下沉（为 `subagents` 毕业做准备）；**记忆 M0（记忆 bug 修复）+ M1（可寻址压缩）** | ~16–19 天 |
| `v1.5.0` | 内部重构 + 开发体验 | PR 1.4；Step 2b：评测系统收敛、`MetricsCollector` 迁移、`subagents` 毕业、`cost_estimate` 按模型计价、移出 Experimental 档模块、Wire Trace、`arcana chat`；**记忆 M2（按信息类型压缩）+ M3（任务账本）** | ~15–18 天 |
| `v1.6.0` | 长期记忆 | **记忆 M4（有出处的长期记忆）**，见 `specs/memory-design.md` §6 | ~4–5 天 |
| `v2.0.0` | 执行破坏性删除 | Step 3 中所有 Stable-Deprecated 项 | — |

> 划分原则：会改变运行时行为的修复，以及 `v2.0` 之前必须开始倒计时的废弃警告，放进 `v1.4`；纯内部重构与开发体验工具放到 `v1.5`。live 烟雾矩阵留在 `v1.4`，因为 `v1.4` 改了行为，正需要它验收。

### Step 1：止血、补齐现役缺陷与拆层（不改公开 API）

> **目标**：按依赖顺序拆为 4 个独立 PR，每步均可单独验证、合入与回滚。重点调整了执行顺序：**先把 4 处构造点收成唯一工厂并修通 `context_window`（PR 1.2），再以 Bugfix 规格合并 `astream`/`resume` 循环（PR 1.3），最后拆大文件（PR 1.4）**。PR 1.1–1.3 随 `v1.4.0` 发布；PR 1.4 是纯重构，随 `v1.5.0` 发布。

#### PR 1.1 — 斩断全部 6 条反向依赖 + 架构守卫测试（预计 1 天，纯重构）
- `estimate_tokens` / `_content_text` → `src/arcana/utils/tokens.py`（修 `contracts/llm.py:108`，原路径保留 re-export）。
- `strip_code_fences` → `src/arcana/utils/text.py`（修 `conversation.py:908`、`_conversation_checkpoint.py:366`、`_session.py:257`）。
- `build_content_blocks` → 内部模块 `src/arcana/_content.py`（修 `_session.py:140`、`_chat_session.py:210`，`sdk.py` 保留 re-export）。不放 `utils/`：它返回 `contracts.llm.ContentBlock`，放进 `utils/` 会让最底层反向依赖 `contracts/`。
- `_FunctionToolProvider` → `src/arcana/tool_gateway/function_tool.py`（修 `runtime_core.py:1922,1971`、`_chat_session.py:487`）。
- `Budget`（及 `ChainStep` / `ChainResult` / `BatchResult` 等门面层数据类型）→ 内部模块 `src/arcana/_config.py`（修 `_session.py:71`；`runtime_core.py` 与 `arcana` 顶层保持完全兼容 re-export）。**不放进 `contracts/`**：`contracts/runtime.py` 是待废弃的 V1 契约文件；`contracts/llm.py:140` 已有一个默认值不同的同名 `Budget`；且 `arcana.contracts.*` 整体属稳定面，放进去会扩大稳定承诺。下划线模块按 `v1.0.0-stability.md` §2 属内部。
- 删除空壳目录 `src/arcana/streaming/`（全仓零引用）。
- 新增 `tests/test_architecture_boundaries.py`，**显式将 `_session.py`、`_chat_session.py`、`_config.py`、`_content.py` 纳入守卫扫描范围**，锁死全部 4 条依赖红线。

#### PR 1.2 — 统一 `ConversationAgent` 工厂 + 修 resume 漏传 + 扩展 checkpoint 快照 + 接入 `context_window`（预计 2–2.5 天，含 Bugfix 与行为变更）
- 新建统一装配器 `build_conversation_agent(...)`（搭配分组配置 `RunOptions`、`CheckpointOptions`、`TraceOptions`），**强制替代全部 4 处手工构造点**：
  1. `src/arcana/_session.py:214`
  2. `src/arcana/_chat_session.py:464`
  3. `src/arcana/runtime_core.py:842`（`Runtime.resume`）
  4. `src/arcana/runtime_core.py:1002`（`Runtime.stream`）
- **同步修复现役 Bug 1（`Runtime.resume` 漏传 Runtime 级配置）**：恢复后的 `WorkingSetBuilder` 接入 `strategy`、`skill_registry`、`max_skills`，`ConversationAgent` 完整继承 `cognitive_primitives`、`pin_budget_fraction`、`trace_include_*`、`tool_calling_hint(s)`；补回归测试验证恢复后 `ContextStrategy` 与 Skill 注入生效。
- **扩展 checkpoint 快照，持久化单次运行参数**：`_arcana_run_config` 新增显式 `skills`、`auto_route`、`max_turns`、`tools` 名单（工具函数本体不可序列化，只存名单，用于 resume 时校验与告警）；否则单靠工厂恢复不了这些参数。
- **工厂需覆盖 stream 路径**：`Runtime.stream` 的暂停与结构化输出接线在 Step 2 第 4 项落地（涉及 `StreamEvent` 契约新增字段），PR 1.2 的工厂接口需预留 `on_budget_exceeded` / `state_manager` / `response_format_schema` 入参。
- **同步修复现役 Bug 2（`128_000` 硬编码），带成本护栏**：在工厂内统一通过 `resolve_context_window(model_config)` 解析窗口：`显式覆盖 → get_model_capabilities(model_id).context_window → 128_000 兜底`，再取 `min(结果, max_context_tokens)`。`max_context_tokens` 是新增配置（放在 `RuntimeConfig` 或 `ContextStrategy`），**默认 `200_000`**：Claude / o 系列正好用满，DeepSeek 等 128k 模型不受影响，Gemini / GPT-4.1 / GPT-5 / Kimi 封顶在 200k，压缩起点从约 64k 提到约 100k。设为 `None` 表示显式 opt-in“用满模型窗口”（适合长文档分析，也可单次调用覆盖）；此时若 `Budget.max_tokens` 小于实际窗口，发一次性警告。模型能力表只作上界。替换 `runtime_core.py:854,993`、`_session.py:204`、`_chat_session.py:404`、`conversation.py:103` 的硬编码（`cognitive.py:231` 自动跟随，无需改）。`ProviderProfile` 目前没有 `context_window` 字段，如需 provider 级覆盖须先补字段。CHANGELOG 按**行为变更**记录并说明成本影响。

#### PR 1.3 — `fix(runtime)`: 合并 `resume_conversation()` 与 `astream()` 双循环（预计 2–3 天，**按 Bugfix 处理**）
- 抽出共享的 `_StructuredOutputFinalizer` 与统一循环驱动 `_run_loop(state, messages, ...)`，使 `resume_conversation()` 直接复用主循环逻辑。
- **明确记录并测试本次 Bugfix 在 `resume()` 中新增恢复的 6 项能力**：
  1. 恢复期间的周期性 / 预算阈值 / 错误 checkpoint；
  2. `turn_start` / `turn_end` 生命周期事件发射；
  3. `TURN` 级 Trace 落盘；
  4. 重复工具调用（spin-loop）检测与 `[Runtime observation]` 注入；
  5. 工具调用失败后的诊断注入（`_diagnose_tool_failure` → `ErrorDiagnosis`）；
  6. `assessment.failed` 时正确填充 `state.last_error`。
- 配套测试：针对上述 6 项在 `tests/test_budget_pause_resume.py` 或新单测中逐项断言（覆盖暂停前触发与恢复后触发两种场景）。

#### PR 1.4 — 拆解三大巨型文件（预计 3–4 天，纯重构，`v1.5.0`）
- **拆 `runtime/conversation.py`（2,007 行 → 主控约 500 行）**：拆出 `_structured_output.py`、`_tool_runner.py`（工具派发 + `ask_user`/认知拦截 + spin-loop 检测）、`_direct_answer.py`。
- **拆 `context/builder.py`（1,874 行 → 3~4 个 300–500 行模块）**：拆出 `context/compression.py`（L0–L3 压缩 + tool_call 原子分组保护）、`context/skill_injection.py`、`context/builder.py`（工作集装配）。
- **拆 `runtime_core.py`（2,159 行 → 门面约 700 行）**：拆出 `_provider_setup.py`（Provider 构建与能力配置）和 `_orchestration.py`（`chain` / `run_batch`）。

---

### Step 2：行为修复与废弃窗口（`v1.4.0`）

> **核心原则**：所有计划在 `v2.0.0` 移除的稳定面能力，必须在 `v1.4.0` 完成替代实现与 `DeprecationWarning`，不能拖到 `v2.0.0` 才发现没走完废弃周期。

1. **V1 解耦准备**
   - **`MetricsHook` / `BudgetWarningHook`（已决议：随 V1 废弃，不改写）**：两者只实现了 V1 `RuntimeHook` 的 `on_step_complete` 协议，除测试外没有使用者。`v1.4.0` 发出 `DeprecationWarning`，`v2.0.0` 删除。V2 已有等价能力：每轮指标走 `Runtime.on("llm_response" / "turn_end")` 或 trace，预算告警走 checkpoint 预算阈值与预算暂停。文档补一段基于 `Runtime.on(...)` 统计指标的示例。
   - **同步更新 `specs/v2.0.0-stability.md`**：将 §4.1（过时的“V1 未废弃”）移入 §3“已启动废弃的 v2.0 候选移除项”，并补齐 `engine=` 稳定面参数、`contracts.runtime.RuntimeConfig` 稳定契约及 `v1.3.0` 废弃起点记录；同时登记 graph、`MetricsHook` 与 Experimental 档模块的废弃计划。
   - **`AgentPool` 通用机制下沉**（`subagents` 毕业第一步，见 Step 2b 第 4 项）：把按 agent 收窄权限、单任务预算上限、trace 标记 `source_agent` / `bundle_id` 三项机制下沉到 `AgentPool`，`SubagentService` 改为基于这些机制实现。`AgentPool.add()` 只新增可选参数，属 minor 变更。
2. **完成 `v2.0` 所需的全部前置 `DeprecationWarning`**
   - **`TraceEvent.role` / `AgentRole`**：新增 `TraceEvent.agent_name: str | None`，仅对**非 `SYSTEM`** 的 `role` 取值发出 `DeprecationWarning`。框架内部有 8 处使用 `AgentRole.SYSTEM`（`state_manager.py:147`、`graph/` 等），不能让用户看到框架自身触发的警告，内部调用点同步迁移到 `agent_name`。以此履行 `v2.0.0-stability.md` §3.1 的承诺。
   - **`graph/`（已决议：方案 C）**：`v1.4.0` 对 `arcana.StateGraph` / `START` / `END` / `arcana.graph` 包级导出（如 `append_reducer`）/ `Runtime.graph()` / `make_llm_node()` / `make_tool_node()` 统一发出 `DeprecationWarning`，并提供迁移说明（改用独立包 `arcana-graph`，或改用 `chain()` / 普通 Python 控制流）。废弃期内**冻结新功能**，但修复预算旁路：`LLMNode` 接入 `BudgetTracker` 与 trace context（安全兜底，v2.0 前仍有用户在跑）。`v2.0.0` 从主包移出为独立扩展包。
   - **`arcana.contracts.runtime.RuntimeConfig`（V1 配置契约）**：`v1.4.0` 发出 `DeprecationWarning`，迁移说明要讲清它与顶层 `arcana.RuntimeConfig` 的区别。
   - **Experimental 档模块**（按附录 A）：`rag/`、`memory/` 旧子模块、`experimental/` 在 `v1.4.0` 发出警告，依 Constitution v3.8 已可在后续 minor（`v1.6.0+`）移出主包，不必等到 `v2.0.0`。
3. **Checkpoint 显式化 + 多模型真实烟雾测试常态化**
   - 基于 PR 1.2 扩展后的快照：resume 时如果原运行 `tools` 名单里有工具未在当前 Runtime 注册，给出明确告警或错误，而不是静默退化。
   - 固化 5 家 Provider（OpenAI / DeepSeek / Anthropic / Gemini 3 / Kimi）的 `pytest -m live` 烟雾矩阵（流式、工具、write 确认、结构化输出 + 工具、fallback、预算硬截断、大窗口不误压缩且成本与预算无异常、stream 与 run 终态一致、SQLite Pause/Resume）。
4. **`Runtime.stream` 与 `run()` 语义对齐（已决议）**
   - **预算暂停**：`stream()` 遵守 Runtime 级 `on_budget_exceeded`，也允许单次调用覆盖；接入 `state_manager`。暂停时以 `RUN_COMPLETE` 结束，携带 `status="paused"` 和可恢复的 `run_id`。恢复沿用非流式的 `Runtime.resume()`；`resume(stream=True)` 等 PR 1.3 合并循环后再评估，不进 `v1.4`。
   - **`StreamEvent` 新增 `status: str | None = None` 字段**（带默认值的字段新增，按 `v1.0.0-stability.md` 属 minor 变更）：`RUN_COMPLETE` 必须填 `completed` / `failed` / `paused`，`failed` 时同时填 `error`。这也修复了当前 `max_turns` 耗尽时同样以空 content 的 `RUN_COMPLETE` 结束、消费方分不清成败的问题。
   - **结构化输出（只做“最终结果结构化”）**：`stream()` 接受 `response_format`。中间的文本和工具事件照常流出；终轮格式化沿用 `astream` 现有的非流式 `generate`，不会重复推送 chunk。`RUN_COMPLETE.content` 为校验后的 JSON 字符串，`metadata["structured_output"]` 为 dict，由调用方自行 `Model.model_validate(...)`。校验失败的语义与 `run()` 的 `on_parse_error` 一致。**不做**流式部分 JSON 解析。
   - **`ChatSession` 暂不跟进**：多轮会话的暂停语义另议；但当 Runtime 配置了 `on_budget_exceeded="pause"` 时，chat 须发出一次性警告并写入文档，不得静默忽略。
   - **验收**：同一目标分别走 `run()` 和 `stream()`，在预算暂停与 `response_format` 两种场景下，终态、答案、`run_id` 都一致。
5. **稳定性分级落地**（按附录 A）
   - 将附录 A 的分级写入 `specs/v1.0.0-stability.md` 与 `docs/guide/stability.md`，并把 §1.1 与用户指南对齐（补入 `AgentPool` / `Tool` / `StreamEvent(Type)` 等指南已承诺的名字）。
   - 新增 Experimental 档位会修改 §5–§6 的版本与废弃规则，按 `v2.0.0-stability.md` §1 的约定需要**单独走宪章修订**（Amendment 7）；只是把未归类模块归入现有的 Stable / Internal 档则不需要。
6. **上下文与记忆：M0 + M1**（详见 `specs/memory-design.md` §4.1、§6）
   - **M0 记忆 bug 修复**：跨 run 记忆的中文分词（当前中文相关度恒为 0）；pin 状态进 checkpoint（当前 resume 后静默丢失）；剪枝改用 `ToolResult.success` 而非字符串匹配；停止把模型回答 `answer[:300]` 当作事实存储，并收紧 `_extract_key_facts` 启发式抽取（仅扫描用户 `goal` 不再扫 `answer`、收窄姓名/偏好触发词并遇标点停且限长、`importance` 降至 `0.5` 并写入 `metadata["source"] = "user_stated"`）。
   - **M1 可寻址压缩**：消息标注所属轮次并在 `resume()` 时重建 `CognitiveHandler._turn_log`（确保即使未开 prompt snapshot，resume 后仍可召回暂停前轮次）；统一的 `arcana:` 压缩标记仅在 `recall_enabled=True` 时附带 `recall(...)` 提示（未开启时仅输出 `ref` 供审计，绝不诱导调用未启用工具）；`RecallRequest` 新增可选 `ref`（预留 `t7#c2` 子轮次格式并补校验器）；LLM 摘要逐条标注出处轮次；`MessageDecision` 新增 `ref`；补充“压缩后大海捞针”与“resume 后召回”评测用例。建议在 PR 1.3 之后进行；如 `v1.4.0` 排期偏紧，M1 整体顺延至 `v1.5.0`（因新增稳定契约字段须走 minor 版本，不可放进 `v1.4.1`；M0 不顺延）。

---

### Step 2b：内部重构与开发体验（原规划 `v1.5.0`，按实交付拆分为 `v1.5.0` 生产加固与 `v1.6.0` 架构收敛）

> **实际交付核对（2026-12-28 更新）**：受 `v1.4.1` 外部 PyPI dogfooding 与真实生产业务（`roboot`）暴露的优先痛点驱动，**`v1.5.0` 实际交付了以下生产运行时加固项**：
- **Actual delivered (`v1.5.0` + post-`v1.5.0` hardening)**: `ModelCapabilities` 按模型单价与 prompt cache 折扣计费、Pre-Flight 硬预算与上下文窗口封顶、MCP 生产加固、分段 `recall(ref, offset, limit)` 与原文存储解耦、统一 `resume`/`chat` 结构化输出契约、`Runtime.reset_budget()` / `register_tool()` / `tool_names`、统一 `_Authority` 权限派生与跨全入口差分验证、Constitution v3.8 批准（Amendment 7 Part 1）、全仓 6 个大文件拆解（全仓 ≤ 1,150 行守卫）、`_RunLog` 作为 primary recall/checkpoint 底座以及线性磁盘 `O(T)` 增量 checkpoint。
- **顺延至后续 minor（`v1.6.0+` / `v1.7.0`）**：两套评测系统收敛（`EvalGate -> contracts.eval.EvalReport`）、`MetricsCollector` 并入 `eval/`、`SubagentService` 毕业为 `AgentPool.delegate()/as_tool()`、M2 确定性按类型摘要、M3 `ledger` 认知原语（须先批准 Draft Amendment 8），以及依 Constitution v3.8 移出 `Experimental` 模块。

1. **PR 1.4：拆解巨型文件**（`builder.py` / `conversation.py` / `runtime_core.py` 已在 `v1.4.1` 初步拆分；其余 6 个超 1,100 行大文件含 `context/compression.py`、`cli/main.py`、`runtime_core.py`、`openai_compatible.py`、`_tool_runner.py`、`eval/gate.py` 已于 post-`v1.5.0` 架构收口全部拆完并加全仓 ≤ 1,150 行守卫）。
2. **收敛两套评测系统（已决议）**：以已经基于 V2、且被 CLI 使用的 `EvalGate`（`eval/baseline.py`）为底座，改为产出稳定契约 `contracts.eval.EvalReport`，使 `evolution` / `gate` 可直接消费。
   - `baseline.py` 中的同名 dataclass **直接删除，不留别名**：`arcana.eval.*` 按 §2 属 Internal，这些类也没有从 `arcana.eval` 导出，使用方只有仓库内的 `tests/eval/test_eval_gate.py` 和 CLI，随 PR 一并修改；CHANGELOG 记在 “Removed (internal)” 下。
   - V1 的 `EvalRunner` 随 V1 在 `v2.0.0` 删除（属 Internal，可不发警告，但在 CHANGELOG 中预告）。
   - 收敛后的底座即 Step 4 `eval verify` 的基础。
3. **`MetricsCollector` 并入 `eval/`**；`observability/` 包在 `v2.0.0` 随 `MetricsHook` 一并移除。
4. **`subagents` 毕业为 `AgentPool` 方法（已决议）**：在 `v1.4.0` 机制下沉的基础上，以新增方法的形式提供 `AgentPool.delegate(name, task)` 与 `AgentPool.as_tool(name)`（对稳定 API 属新增，minor 变更），保留隔离执行、禁止递归、单任务预算等语义。`arcana.experimental.subagents` 保留一个版本的别名后移除。对外只剩 `runtime.collaborate()` 一个入口；隔离委托作为独立方法存在，不和协作语义混在一起。
5. **`cost_estimate` 按模型计价**：在 `ModelCapabilities` 中增加输入 / 输出 / 缓存读取单价，`TokenUsage.cost_estimate` 与 `BudgetTracker` 按模型单价和缓存折扣计费。这是 `max_context_tokens=None`（用满模型窗口）成为可靠选项的前提。
6. **移出 Experimental 档模块**：`rag/`、`memory/` 旧子模块（Constitution v3.8 已批准 Amendment 7 Part 1 四级稳定性模型，且 `v1.4.0` 起已发出警告）。
7. **实用排障工具（保持克制）**
   - **Normalized Wire Trace**：Provider 级标准化请求/响应摘要（模型、工具数、模式、耗时、原始错误码；原始 HTTP payload 仅 opt-in 且默认脱敏）。
   - **最小 `arcana chat` CLI**：装包后直接命令行验证模型连通性、工具确认与流式输出。
8. **上下文与记忆：M2 + M3**（详见 `specs/memory-design.md` §4.2、§4.3、§6）
   - **M2 按信息类型压缩 + 统一 Append-Only Session Log**：在 PR 1.4 拆出的 `context/compression.py` 上实现确定性摘要（保留路径、标识符、数字、错误行）、识别已被取代的工具结果，并将 `messages` + `_turn_log` + `_arcana_compactions` 收口为单一 Append-Only 会话日志与投影视图（延续 `v1.4.0` 借鉴 DeepSeek Harness 落地的 `CompactionOp` + `Inline & Spill`）。
   - **M3 任务账本**：新增模型撰写、框架托管的 `ledger` 认知原语（初期归 Experimental 档），常驻 L0、随 checkpoint 持久化；需要在 Draft Amendment 8（`specs/constitution-amendment-8-task-ledger.md`）验收批准后同步修订 Principle 9。
9. **Harness 工具层与可选观测原语（借鉴 DeepSeek Harness / Super Agent，遵循宪章边界）**
   - **`ToolResult` 规范输出与模型视图分离**：支持工具提供 `render_for_llm`，审计与程序读取结构化数据，LLM 读取精简视图。
   - **长耗时工具后台降级 + 可选 Watchdog 观测器**：配合 `AgentPool.delegate()` 提供非阻塞后台任务句柄与停滞/循环/超时信号订阅钩子（严格遵循 Principle 8：只发观测信号、绝不强加默认多 Agent 拓扑或自动重启策略）。
   - **可选 PTC（Programmatic Tool Calling / Code Mode，归 `v1.6.0` 评估）**：基于现有 `SubprocessBackend` + `PermissionPolicy` 评估 opt-in 沙箱脚本编排多工具调用模式，不替代标准工具调用。

---

### Step 3：模块盘点与减法（`v1.4` 决策并走废弃期，`v2.0.0` 执行）

严格区分 **稳定契约受约束项** 与 **内部可自由清理项**：

| 模块 / 契约 | 体量 | 稳定性契约约束 | 建议动作 | 决策状态 |
|---|---:|---|---|---|
| V1 引擎（`runtime/agent.py`, `step.py`, `policies/`, `reducers/`, `verifiers/`, `progress.py`, `hooks/`）+ `engine="adaptive"` + `runtime/factory.py` + `contracts/runtime.py` | 17 文件 / **3,016 行**（另有 `factory.py` 85 行、`contracts/runtime.py` 94 行） | `engine=` 与 `contracts.runtime.RuntimeConfig` 均属稳定面；前者已于 `v1.3.0` 发 `DeprecationWarning`，后者尚未 | `v1.4` 发出 `contracts.runtime.RuntimeConfig` 与 `MetricsHook` 废弃警告并更新文档；`v1.5` 完成评测系统收敛；**`v2.0.0` 移除** | **已确定** |
| `streaming/` | 1 文件 / 1 行 | 无（空壳） | **PR 1.1 直接删除** | **已确定** |
| `TraceEvent.role` / `AgentRole` | 契约字段 | `v1.0.0-stability.md` §1.4 稳定契约 | `v1.4.0` 新增 `agent_name` + 发 `DeprecationWarning`；**`v2.0.0` 移除** | **已确定** |
| `Runtime.collaborate → AgentPool` + `experimental/subagents.py` | 6 文件 / 857 行 | **`Runtime.collaborate → AgentPool` 属于 `v1.0.0-stability.md` §1.2 稳定面**；`experimental/subagents` 非稳定面 | **长期主入口锁定为 `AgentPool`**；`v1.4` 下沉权限收窄 / 单任务预算 / trace 来源标记机制，`v1.5` 毕业为 `AgentPool.delegate()` / `as_tool()`，`experimental.subagents` 保留一个版本别名后移除 | **已确定** |
| `graph/`（`StateGraph`, `START`, `END`, `Runtime.graph()`） | 17 文件 / **1,663 行** | 顶层导出，且用户版 `docs/guide/stability.md` 列为稳定 → 归入 Stable-Deprecated | **方案 C**：`v1.4` 冻结功能 + 修预算/Trace 旁路 + 发 `DeprecationWarning`；`v2.0` 移出为独立包 `arcana-graph` | **已确定** |
| `rag/` + `memory/` 旧子模块（`episodic`/`long_term`/`working`） | 12 文件 / **~1,400 行** | 稳定性文档未归类 → 按附录 A：`rag/` 与 `RunMemoryStore`（经 `Runtime(memory=...)`）归 Experimental，旧子模块归 Internal | 只保留已接入 `Runtime` 的 `RunMemoryStore` + `StorageBackend`；其余 `v1.4` 发警告，最早 `v1.5` 移出 | **已确定** |
| `observability/`（`hooks.py` + `metrics.py`） | 3 文件 / 519 行 | 稳定性文档未归类 → 按附录 A 归 Internal；`MetricsHook` 绑定 V1 `RuntimeHook` | `MetricsHook` / `BudgetWarningHook` 随 V1 废弃（`v1.4` 警告，`v2.0` 删除）；`MetricsCollector` 于 `v1.5` 并入 `eval/` | **已确定** |
| `eval/` 两套评测系统（`EvalRunner` V1 / `EvalGate` V2） | 2 文件 / 657 行 | `contracts.eval` 属稳定契约；`eval.*` 实现属 Internal | `v1.5` 以 `EvalGate` 为底座产出 `contracts.eval.EvalReport`，`baseline.py` 同名 dataclass 直接删除；`EvalRunner` 随 V1 在 `v2.0` 删除 | **已确定** |

**瘦身预期**：完成 Step 1 拆层 + Step 3 减法后，代码体量预计从 **37.1k LOC 降至 ~25k–27k LOC**，顶层子包从 **20 个收敛至 ~10–12 个**，核心单文件控制在 ~700 行以内。

---

### Step 4：务实对待“离线自进化”（延后、基于收敛后的 V2 评测底座、小闭环验证）

- **前置依赖**：必须等 Step 1（核心循环与 Context 解耦）和 Step 2b（评测系统收敛到 V2 底座，不再跑 V1 `Agent`，排期 `v1.6.0+`）完成后再启动。
- **最小试点范围**：只做两个工具验证真实收益，不先搭大框架：
  1. `arcana eval verify <proposal_id>`：基于收敛后的 V2 评测底座在临时隔离目录真正跑 Baseline vs Candidate 对比与安全检查（替换当前手工传参的 `evaluate_proposal`）；
  2. `arcana eval apply / rollback`：受控落地 Skill 版本快照与一键回滚。
- 先在 2–3 个真实业务 Skill 上验证能否稳定降低线上失败率或成本，有明确 ROI 后再决定是否建设自动聚类（`harvest`）和演进档案库（`archive`）。

---

## 6. 明确不做的事与风险控制

- **不做推倒重写**：现有 1,910 项测试、多模型兼容经验与安全不变量是高价值资产，全程小步渐进收敛。
- **不做过度微拆分**：拆文件以“职责边界清晰、单文件 300–700 行、可独立单测”为度。
- **严守 semver 稳定性契约**：Step 1 不破坏任何对外签名；所有涉及稳定面（`engine=`、`contracts.runtime.RuntimeConfig`、`TraceEvent.role`、`StateGraph` 等 graph 公开名字）的破坏性删除，必须先在 `v1.4.0` 完整走完 `DeprecationWarning` + 迁移指南，再到 `v2.0.0` 执行。
- **行为变更显式化**：PR 1.2（`context_window` 接线、快照扩展）、PR 1.3（resume 补齐 6 项行为）和 Step 2 的 stream 语义对齐都会改变运行时行为。CHANGELOG 必须单列“行为变更”并说明影响，尤其是大窗口模型的成本变化。
- **增量验收**：每个 PR 必须通过 `ruff check .`、`mypy src/`（strict）和全量 `pytest`（含新增边界守卫测试与 `resume()` / `context_window` 回归测试），且不产生 `checkpoints/` / `traces/` 污染。

---

## 7. 决议记录

### 7.1 已决议

| 议题 | 决议 |
|---|---|
| Step 1 PR 顺序 | PR 1.1 清理 6 条反向依赖 + 边界守卫测试 → PR 1.2 统一工厂 + 修 resume 漏传 + 扩展快照 + `context_window`（带上限）→ PR 1.3 以 Bugfix 规格合并双循环 → PR 1.4 拆分巨型文件（`v1.5`） |
| 版本范围 | `v1.4.0` = 行为修复 + 废弃窗口；`v1.5.0` = 内部重构 + 开发体验；`v2.0.0` = 执行删除（见 §5 版本落点总览） |
| `graph/` 去留 | **方案 C**：`v1.4` 冻结功能 + 修预算/Trace 旁路 + 发废弃警告；`v2.0` 移出为独立包 `arcana-graph` |
| `Runtime.stream` 语义 | 支持预算暂停与“最终结果结构化”；`StreamEvent` 新增 `status` 字段；`ChatSession` 暂不跟进，但不得静默忽略 Runtime 级暂停配置 |
| `max_context_tokens` | 默认 `200_000`；`None` 表示显式 opt-in 用满模型窗口，开启时若预算覆盖不了窗口则发警告；用满大窗口要在 `v1.5` 按模型计价之后才算可靠 |
| 未归类模块分级 | 采用附录 A 的四档方案；新增 Experimental 档需要走宪章修订 |
| 多 Agent 主入口 | `AgentPool`（由稳定契约决定） |
| `subagents` 收编 | 两步走：`v1.4` 把通用机制下沉到 `AgentPool`，`v1.5` 毕业为 `AgentPool.delegate()` / `as_tool()`，退休 experimental 模块 |
| `MetricsHook` | 随 V1 废弃，不改写；以 `Runtime.on(...)` 示例替代；`MetricsCollector` 于 `v1.5` 并入 `eval/` |
| 评测系统 | `v1.5` 以 V2 的 `EvalGate` 为底座收敛，产出 `contracts.eval.EvalReport`；`baseline.py` 同名 dataclass 直接删除，不留别名 |
| 上下文与记忆 | 定位为“可逆压缩 + 有出处的记忆 + 模型撰写的任务账本”；按 `specs/memory-design.md` 分 M0–M4 落地（`v1.4`：M0/M1；`v1.5`：M2/M3；`v1.6`：M4） |
| 自进化 | 延后到 `v1.5` 评测系统收敛之后，以 `eval verify + apply/rollback` 最小闭环试点 |

### 7.2 落地前需核实的事项

1. **长上下文定价**：Gemini / Claude 等在超过 200k 后是否仍有更高的长上下文单价档位，以落地时的官方定价为准。它影响 `max_context_tokens` 默认值的成本论证，但不改变“默认不用满窗口”的结论。
2. **宪章修订**：Amendment 7 Part 1（新增 `Experimental` 档位）已于 2026-12-28 正式批准合入 `CONSTITUTION.md` v3.8；未实现的 `ledger` 认知原语已拆为 Draft Amendment 8（`specs/constitution-amendment-8-task-ledger.md`），待 M3 实现与测试通过后再批准。
3. **`Runtime(memory=...)` 分级**：已在 `docs/guide/configuration.md` 中文档化。落地 PR 需确认是否已有外部用户依赖，以决定归 Experimental 还是 Stable（见附录 A 注）。

---

## 附录 A：稳定性分级草案

> 待通过 Step 2 第 5 项写入 `specs/v1.0.0-stability.md` 与 `docs/guide/stability.md`。本附录只是提案，不直接修改已生效的稳定性规范。

| 档位 | 承诺 | 归入范围 |
|---|---|---|
| **Stable** | 破坏性改动只能在大版本进行 | `v1.0.0-stability.md` §1 现有内容；补入用户指南已承诺的 `arcana.AgentPool`、`arcana.Tool`、`arcana.StreamEvent`、`arcana.StreamEventType`；`StreamEvent.status`（v1.4 新增） |
| **Stable-Deprecated** | 仍受稳定承诺，但已排期移除；至少提前一个 minor 发 `DeprecationWarning` 并附迁移说明 | V1 引擎（`engine=`、`arcana.contracts.runtime.RuntimeConfig` 及同文件的 V1 契约）；`TraceEvent.role` / `AgentRole`；graph 公开名字（`arcana.StateGraph` / `START` / `END`、`arcana.graph` 包级导出如 `append_reducer`、`Runtime.graph()` / `make_llm_node()` / `make_tool_node()`） |
| **Experimental**（新增，需宪章修订） | 可以在 minor 版本中改动或移除，但必须记入 CHANGELOG，建议提前一个版本发警告 | `arcana.experimental.*`（`subagents` 于 `v1.5` 毕业后移除）；`Runtime(memory=...)` / `Runtime.memory` / `RunMemoryStore`；`arcana.rag.*` |
| **Internal** | 无承诺 | `v1.0.0-stability.md` §2 现有内容；新增 `arcana.observability.*`、`arcana.memory` 中未接线的子模块（`episodic` / `long_term` / `working`）、`arcana.graph` 的子模块（`nodes` / `prebuilt` / `checkpointer` / `executor` 等） |

> [!NOTE]
> `Runtime(memory=...)` 已在 `docs/guide/configuration.md` 中有文档化用法。落地 PR 需要确认它归 Experimental 还是 Stable：如果已有外部用户依赖，倾向归 Stable。
