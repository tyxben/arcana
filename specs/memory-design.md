# Arcana 上下文与记忆设计（Memory Design）

**Status**: Draft for Review
**Date**: 2026-12-07
**Baseline**: `v1.3.1`（commit `13a79ab`）
**Related**: `specs/architecture-convergence-plan.md`（Rev 4）；`CONSTITUTION.md` Prohibition 3、Principle 2 / 6 / 9；`specs/constitution-amendment-4-cognitive-passive-surfacing.md`；`specs/cognitive-primitives-roadmap.md`

---

## 0. 一句话结论

Arcana 不靠堆大窗口取胜，而是做 **“可逆压缩 + 有出处的记忆 + 模型自己维护的任务状态”**：

- 被压缩的内容**永远找得回来**；
- 每一条记忆都**说得清从哪来、有多可信**；
- 长任务中真正要留住的**目标、决议、已核实事实**有一等公民的位置，探索过程可以放心地忘掉。

这三点建立在 Arcana 已有、而多数框架没有的底子上：分级压缩、`recall` / `pin` 认知原语、带哈希校验的完整 trace，以及宪章里的上下文出处原则。

---

## 1. 设计立场：什么是记忆

> **记忆 = 在需要的那一刻，把正确的信息以足够的保真度、带着出处和可信度，重新放回工作上下文的能力。**

存储是容易的部分。一个记忆系统的好坏取决于四个性质：

| 性质 | 含义 | 反例 |
|---|---|---|
| **可找回**（Recoverable） | 被压缩或遗忘的内容，能通过明确的指针回到原文 | 一段丢了行号、也找不到原文的摘要 |
| **有出处**（Attributed） | 知道它来自用户、工具观察，还是模型推断 | 把模型上一次的回答当成事实注入 |
| **有可信度**（Epistemic status） | 区分“已核实”“假设”“用户陈述” | 把未核实的猜测和代码事实混在一起 |
| **按需相关**（Relevant） | 只在当前推理需要时进入上下文 | 把整段历史塞进每次调用 |

这与宪章完全同向：Prohibition 3 “No Context Hoarding”（窗口是工作记忆，不是仓库），Principle 2 “Context Provenance Is Mandatory”，Principle 6 “No Silent Semantic Downgrade”（压缩改变了可表达的内容就必须可见）。

---

## 2. 记忆分层模型

| 层 | 作用 | Arcana 现有组件 | 现状 | 目标 |
|---|---|---|---|---|
| **工作记忆**（Working） | 当前这次调用里的上下文 | `WorkingSetBuilder`（L0–L3 分级压缩、pin） | 底子好，但压缩不可寻址 | 可寻址、按信息类型压缩 |
| **情景记忆**（Episodic） | 本次 run 发生过什么 | 内存中的轮次记录 + trace（`recall` 的两个数据源） | 完整，但只能按轮次号访问，模型不知道该召回哪一轮 | 压缩标记直接给出召回指针 |
| **任务状态**（Task state） | 目标、决议、已核实事实、待办 | **缺失**（pin 最接近，但只保护原文、不可结构化修订） | — | 新增模型撰写的任务账本 |
| **语义记忆**（Semantic） | 跨 run 的用户与项目事实 | `RunMemoryStore` | 中文检索失效；模型输出被当成事实；没有出处 | 带出处与可信度、检索可用 |
| **程序记忆**（Procedural） | 怎么做事 | Skills + `eval/evolution` 原型 | 另行规划 | 不在本文范围（见收敛计划 Step 4） |

---

## 3. 现状诊断（均已核对代码）

| # | 问题 | 证据 | 影响 |
|---|---|---|---|
| G1 | **压缩标记不带召回指针，且 resume 后召回断链** | `recall` 要求传 `turn`（`contracts/cognitive.py:33-40`），但三种标记都不带轮次：`[compressed] {前80字}`（`context/builder.py:934`）、`[tool result pruned, was ~N tokens]`（`:442`）、`[Earlier conversation — LLM summary]`（`:1683`）；`Message` 不记录所属轮次（`contracts/llm.py:90-102`）；且 `CognitiveHandler._turn_log` 仅存于内存（`runtime/cognitive.py:246,312-316`），resume 后新跑一轮时 `max_turn > 0` 会直接跳过 trace 兜底、返回 `found=False` | `recall` 能力存在却接不上，模型只能猜轮次；暂停恢复后无法召回暂停前轮次 |
| G2 | **LLM 摘要不注明出处轮次** | `_compress_with_llm`（`builder.py:1544`）产出的摘要是一整段文本 | 摘要里的结论无法回溯核实 |
| G3 | **剪枝靠字符串判断成败** | 内容里出现 `"error"` / `"failed"` 就不剪（`builder.py:434`），而 `ToolResult` 本有 `success` 字段（`contracts/tool.py:152-160`） | 成功结果只要提到 “error handling” 就永远保留；失败结果措辞不同就被剪掉 |
| G4 | **截断按字符数取开头** | L1 取前 300 字、L2 取前 80 字（`builder.py:903-938`） | 开头常是样板文字，路径、数字、结论被截掉 |
| G5 | **pin 状态不进 checkpoint** | `PinState` 只存在于 `CognitiveHandler` 内存中；`_arcana_run_config`（`_conversation_checkpoint.py:108-116`）不含 pin；resume 时新建 agent，pin 全部丢失 | 模型明确要求保护的内容，在 resume 后静默消失（违背 Principle 6） |
| G6 | **没有任务状态层** | 只有消息级压缩；pin 受预算上限约束，且只能整段保护、不能结构化修订 | 长任务里的决议与已核实事实，和探索过程一起被压缩 |
| G7 | **跨 run 检索对中文完全失效** | `_tokenize` 用 `\w+`（`memory/run_memory.py:303-306`），整句中文被切成一个 token。实测：事实“我喜欢用Python写后端服务”，查询“帮我用Python写一个后端接口”，相关度 **0.0**（同义英文为 0.25） | 中文用户的长期记忆形同虚设 |
| G8 | **模型输出被当成事实存储，且启发式抽取误抽严重** | `store_run_result` 把 `answer[:300]` 存为 `Result: …`（`run_memory.py:120-147`）；`MemoryFact` 没有出处 / 可信度字段（`:17-27`）；`_extract_key_facts`（`:309-327`）同时扫描 `goal + answer` 且以最高权重 `importance=0.7` 存库，含 `我是`/`i am`/`我用` 等高频宽泛触发词，既会误抽模型自述（如 `"I am happy to help"`），中文又因无空格被 `\S+` 吞到句尾或因必填 `\s+` 匹配不到 | 模型答错一次会自我强化幻觉；宽泛触发词会往长期记忆写入高权重垃圾 |
| G9 | **记忆注入块没有逐条出处，且会被当成普通消息压缩** | 注入块只有标题 `[Memory from previous interactions]`（`run_memory.py:178`）；第 0 轮注入后被写回消息列表（`runtime/conversation.py:469-470`），之后像对话一样参与压缩 | 记忆的权威性和普通对话混淆；被压缩后也无从召回 |
| G10 | **没有记忆专项评测** | `EvalGate` 只有一条通用的压缩用例（`eval/baseline.py:305`） | 改进无法量化，回归无法发现 |

---

## 4. 设计

### 4.1 可寻址压缩（Addressable Compression）— 修 G1 / G2

**目标**：任何被降级的内容，标记本身就告诉模型“原文在哪、怎么取回”。

**1）轮次与位置标注 + resume 重建 `_turn_log`**
- `Message` 新增私有属性 `_turn: int | None`、`_origin_index: int | None`（`PrivateAttr`，不进入 schema，**不影响稳定契约**）。`ConversationAgent` 在追加消息时写入当前轮次。
- `serialize_messages` / `restore_messages` 在内部字典中额外保存这两个值，使 checkpoint 与 resume 后仍可寻址（内部格式，无兼容义务）。
- **`resume_conversation()` 必须重建 `CognitiveHandler._turn_log`**：恢复带 `_turn` 的消息后，按 `_turn` 分组回灌进 `_turn_log`。否则 resume 后只要执行新轮次，`max_turn > 0` 会让 `handle_recall` 直接跳过 `_recall_from_trace` 兜底（且默认 `trace_include_prompt_snapshots=False` 本就无快照），导致暂停前的轮次全部返回 `found=False`。

**2）统一的压缩标记格式（受 `recall_enabled` 门控）**

所有标记以 `arcana:` 前缀开头，表明是框架撰写的说明（Amendment 4 的出处要求）。**注意：`cognitive_primitives` 默认为空，未开启 `recall` 时绝不能在标记里出现 `recall(...)` 提示**，否则会诱导模型调用不存在的工具并触发 `TOOL_NOT_FOUND`。`WorkingSetBuilder` 新增 `recall_enabled: bool = False` 参数：

- 当 `recall_enabled=True` 时，直接附带召回方式：

```text
[arcana:compressed ref=t7 level=L2 was≈1240tok · recall(turn=7)] <digest>
[arcana:tool-pruned ref=t7 tool=file_read was≈8000tok · recall(turn=7, include="tool_calls")] <digest>
[arcana:summary turns=3-12 · 每条结论后注明出处轮次，可用 recall(turn=N) 取回原文]
- 决定采用方案 C（t5）
- `runtime_core.py:842` 漏传 skill_registry（t9，已核实）
```

- 当 `recall_enabled=False` 时，仅保留可审计的 `ref` 指针，不提示未启用工具：

```text
[arcana:compressed ref=t7 level=L2 was≈1240tok] <digest>
[arcana:tool-pruned ref=t7 tool=file_read was≈8000tok] <digest>
[arcana:summary turns=3-12 · 每条结论后注明出处轮次]
```

**3）`recall` 支持按引用召回（预留消息级粒度）**
- `RecallRequest` 新增可选字段 `ref: str | None = None`（如 `"t7"`）；`turn` 改为 `int | None = None`，通过 `model_validator` 校验：至少提供其一，两者同时提供且冲突时返回校验错误。对稳定契约 `contracts.cognitive` 来说，新增可选字段并放宽入参约束属 minor 变更；`RecallResult.turn` 保持必填 `int`（按 `ref` 解析出轮次填入），不破坏现有消费方静态类型。
- **`ref` 格式预留子轮次粒度**：M1 先实现轮次级 `"t7"`，格式层面预留 `"t7#c2"`（或按 `tool_call_id` 过滤），以便后续单轮并行调用多个大工具时能精准召回单个结果，避免把整轮所有大结果一次拉回。

**4）摘要必须标注出处轮次**
- LLM 摘要的提示词要求每条结论标注来源轮次；框架校验引用的轮次是否真实存在，不存在的引用删除，并记录到 trace。
- 摘要内容仍由框架发起的 LLM 调用产生：它属于压缩机制（Principle 6 允许、但必须可见），不是认知原语，因此不受 Principle 9 “框架不得替模型摘要”的约束。

**5）Trace 对齐**
- `MessageDecision`（`contracts/context.py:92-109`）新增 `ref: str | None`，使 `CONTEXT_DECISION` 事件与压缩标记一一对应。这是给稳定契约新增带默认值的字段，属 minor 变更。

### 4.2 按信息类型压缩（Information-aware Digest）— 修 G3 / G4

**目标**：保留级别降低时，丢掉的是“废话”，留下的是“可行动的信息”。

- **成败判断用结构化字段**：工具结果消息新增私有属性 `_tool_success`（在 `_add_tool_messages` 中由 `ToolResult.success` 写入）。剪枝规则改为“失败的工具结果不剪”，删除字符串匹配。
- **确定性摘要**（不调用 LLM）：L1 / L2 的 `<digest>` 由规则抽取：
  - 优先保留：文件路径与行号、URL、标识符（`snake_case` / `CamelCase` / 带反引号的代码）、带单位的数字、错误与异常行、`key: value` 形式的行；
  - 取头部和尾部，而不是只取头部（很多工具输出的结论在尾部）；
  - 预算内按上述优先级填充。
- **识别“已被取代”的内容**：相同工具 + 相同参数的旧结果（例如同一个文件读了两次），旧的那次标记为 superseded，最先降级。可复用 `astream` 中重复调用检测已有的调用键。
- L0–L3 分级阶梯保持不变，只改每一级里“留什么”。

### 4.3 任务账本（Task Ledger）— 修 G5 / G6

**目标**：给长任务一个由模型撰写、框架托管的结构化状态。

**宪章约束（硬性）**
- 账本内容**只由模型撰写**；框架只负责存储、渲染、持久化，**从不自动生成、改写或摘要账本内容**（Principle 9；同 `cognitive-primitives-roadmap.md` 中否决 “Auto-summarize on commit” 的理由）。
- 以拦截工具的形式**提供，但不强制**使用；框架不会提示模型“你该更新账本了”。
- 渲染时明确标注出处：`[Task ledger — authored by assistant]`，不得冒充用户意图或系统策略（Principle 2）。

**数据结构**（新增于 `contracts.cognitive`，初期归 Experimental 档）

```python
class LedgerItem(BaseModel):
    id: str                      # 框架分配，如 "d3" / "f7"
    text: str                    # 模型撰写
    status: Literal["verified", "assumed", "user_stated", "open"] | None = None
    refs: list[str] = []         # 如 ["t9", "t12"]，可被 recall
    why: str | None = None       # 决议的理由

class TaskLedger(BaseModel):
    goal: str | None = None
    decisions: list[LedgerItem] = []
    facts: list[LedgerItem] = []
    open_questions: list[LedgerItem] = []
    next_steps: list[LedgerItem] = []
```

**原语**：单个拦截工具 `ledger`，操作为 `add` / `revise` / `remove` / `view`，参数为 `section` 加 `item`。只用一个工具，避免占用过多工具位。

**预算**：`ledger_budget_tokens`（默认约 2k，或按窗口比例计算）。超出上限时返回结构化反馈，请模型自行合并条目；**框架不截断**。

**渲染与持久化**
- 每次构建上下文时，账本渲染在 L0（紧跟 system prompt 之后），**永不压缩**。
- 存放在 `AgentState.working_memory["_arcana_ledger"]`，随 checkpoint 自动持久化，resume 后自然恢复。
- 每次修改发出 `COGNITIVE_PRIMITIVE` trace 事件并记录差异，可审计。

**顺带修 G5**：`PinState` 同样存入 `working_memory["_arcana_pins"]`，resume 时恢复。这一条不依赖账本，可单独先做。

**和其他原语的关系**

| 原语 | 关系 |
|---|---|
| `pin` | pin 保护的是**原文**，不可修订；账本保存的是**结构化、可修订的状态**。两者并存 |
| `recall` | 账本条目的 `refs` 可以直接交给 `recall` 取回原文 |
| `anchor`（路线图） | `status="assumed"` 的事实天然是 anchor 的监视对象；未来 anchor 可以直接引用账本条目 |
| 语义记忆 | run 结束时，状态为 `verified` / `user_stated` 的条目是长期记忆的高质量候选（见 4.4） |

### 4.4 有出处的长期记忆（Attributed Semantic Memory）— 修 G7 / G8 / G9

`memory/` 按附录 A 归 Experimental 档，可以在 minor 版本中调整。

**1）`MemoryFact` 增加出处与可信度**

```python
source: Literal["user_stated", "user_confirmed", "tool_observed",
                "assistant_inferred", "imported"]
evidence_ref: str | None   # 如 "run:r_ab12#t7"，可回溯到 trace
confidence: float | None
supersedes: str | None     # 被本条取代的旧事实 id
```

**2）写入路径**
- **停止**把 `answer[:300]` 作为 `Result:` 事实存储；M0 阶段同步收紧 `_extract_key_facts` 启发式抽取（宁少勿错）：
  - **只从用户 `goal` 抽取**，不再扫描模型 `answer`；
  - 姓名只认窄触发词（`我叫` / `我的名字是` / `my name is`，删掉宽泛的 `我是` / `i am` / `i'm`），捕获限制为 1–12 个汉字或字母、遇标点即停；
  - 偏好只认明确触发词（`我喜欢用` / `我习惯用` / `我偏好` / `i prefer`，删掉宽泛的 `我用` / `i use` / `i like` / `i work with`），遇标点即停并限制长度；
  - `importance` 从 `0.7` 降至 `0.5`，并在 `metadata` 中标注 `source="user_stated"` 为 M4 出处字段铺路；到 M4 时由新的出处化写入路径接管（或彻底退休旧正则）。
- 新的写入来源（M4 起），按可信度从高到低：
  1. 显式 API `runtime.memory.store(..., source=...)`；
  2. run 结束时，账本中状态为 `verified` / `user_stated` 的条目（自带 `refs`）；
  3. 可选的 LLM 抽取（默认关闭、计入预算），产出的事实标为 `assistant_inferred`。
- 每次写入发出已有的 `MEMORY_WRITE` trace 事件。

**3）检索**
- **分词修复**：拉丁文字按词切分，CJK 文字按字符二元组（bigram）切分，不引入新依赖。
- 打分加入出处权重：`user_confirmed` > `user_stated` > `tool_observed` > `assistant_inferred`。
- 可选的 embedding 检索：在 `StorageBackend` 旁定义一个 `EmbeddingIndex` 协议，作为可选依赖提供，默认不启用。

**4）注入**
- 注入块逐条标注出处，例如：`- [user_stated · 2026-12-01 · run:r_ab12] 偏好用 Python 写后端`。整个块标注为框架撰写。
- **不再写回消息列表，且单次 run 内冻结前缀**：每次 run 开始时从存储查询并渲染一次记忆块，冻结为该次 run 的静态上下文块（放在 system prompt 之后、conversation messages 之前），每轮装配时原样放入 L0，既不参与对话压缩，又避免 run 中途重查导致排序微调击穿 provider 的 prompt prefix cache。
- **冲突处理**：用户新的陈述取代旧事实（`supersedes`）；无法判断时，把冲突作为带标注的证据呈现给模型，**不自动裁决**（Amendment 4）。

### 4.5 记忆专项评测 — 修 G10

在 `EvalGate` 中加入以下用例（v1.5 收敛后的评测底座同样适用）：

| 用例 | 验证点 | 指标 |
|---|---|---|
| 压缩后大海捞针 | 早期轮次的关键值（路径 / 数字）被压缩后，模型能否通过标记里的指针召回 | 召回成功率、召回调用次数 |
| 中途推翻决议 | 第 N 轮推翻早先的决议后，最终答案是否遵循新决议 | 一致率 |
| resume 连续性 | 暂停后恢复，pin 与账本是否完整保留，且暂停前被压缩轮次能否在未开 prompt snapshot 时继续 `recall` | 保留率与召回率（应为 100%） |
| 跨 run 偏好（中 / 英） | 上一个 run 用户陈述的偏好，下一个 run 能否检索到 | 命中率 |
| 出处安全 | `assistant_inferred` 的内容不会以事实口吻注入 | 违规次数（应为 0） |
| 压缩效率 | 与基线相比节省的 token | 节省比例，且上述指标不回退 |

---

## 5. 宪章与稳定性对齐

| 设计点 | 宪章依据 | 稳定性影响 |
|---|---|---|
| 统一压缩标记、`arcana:` 前缀 | P2 出处、P6 不得静默降级、Amendment 4 框架内容须标注 | 无（标记文本不属于契约） |
| `Message._turn` 等私有属性 | — | 无（`PrivateAttr` 不进入 schema） |
| `RecallRequest.ref` | P9（增强已实现的原语） | `contracts.cognitive` 新增可选字段，属 minor |
| `MessageDecision.ref` | P6（压缩决策可审计） | `contracts.context` 新增带默认值的字段，属 minor |
| 任务账本 | P9：模型撰写、提供而不强制；P2：标注为 assistant 撰写 | 新增契约，初期归 Experimental 档（Constitution v3.8 已确立）；**Principle 9 的原语清单修订已拆为 Draft Amendment 8** |
| pin / 账本进 checkpoint | P6（模型要求保护的内容不得静默丢失） | 无（`working_memory` 为内部格式） |
| `MemoryFact` 出处 | P2 出处、Prohibition 3 | `memory/` 属 Experimental 档，可在 minor 中调整 |
| 冲突以证据呈现、不自动裁决 | Amendment 4 | 无 |

---

## 6. 实施路线

| 里程碑 | 内容 | 版本 | 依赖 | 粗估 |
|---|---|---|---|---|
| **M0 记忆 bug 修复** | 中文分词（G7）；pin 进 checkpoint（G5）；剪枝改用 `success` 字段（G3）；停止把 `answer[:300]` 当事实存并收紧 `_extract_key_facts`（仅扫 `goal`、窄触发词 + 标点截断 + 限长、`importance=0.5`、`metadata["source"]="user_stated"`）（G8 止血） | `v1.4.0` | 无 | 1.5–2 天 |
| **M1 可寻址压缩 + 前缀缓存保活（及 opt-in Inline/Spill）** | 轮次标注、`resume` 重建 `_turn_log`、`recall_enabled` 门控的统一标记、`recall(ref=)`（含校验器与 `t7#c2` 子轮次格式）、摘要标注出处、`MessageDecision.ref`；借鉴 DeepSeek Harness 补充 `CompactionOp` 固化投影（避免每轮重调摘要与击穿 KV Cache，二次合并保留前序 `turns_covered`）、Phase 0 低水位保缓存（`tool_result_prune_min_utilization=0.35` + 批次推进）、Anthropic 历史 `cache_control` 断点；以及默认关闭（opt-in）的同前缀 LLM 摘要（`prefix_cache_compaction=False`）与大工具入口 `Inline & Spill`（`tool_result_spill_chars=None`，仅在开启 `recall` 且 `mode != "off"` 时生效，`_verbatim_content` 受上限保护且 `recall` trace 遵守 `trace_include_turn_content`），计划在 `v1.5.0` 进一步评估是否默认开启 | `v1.4.0`（已完成） | PR 1.3 | 2–3 天 |
| **M1.5 分段 `recall` 与 `_RunLog` / 增量 Checkpoint 收口** | `RecallRequest(offset, limit)`、`RecallResult` 分页契约、原文存储上限与小窗口解耦、默认页宽预留 JSON 包装余量与 32K 封顶、`_RunLog` 作为 primary recall 与 canonical checkpoint 底座、线性磁盘 `O(T)` 增量 checkpoint 与全仓 `compression.py` 拆解 | `v1.5.0` + post-`v1.5.0` 收口（已完成） | M1 | — |
| **M2 按信息类型确定性压缩** | 在已拆解的 `context/` 模块上实现按信息类型（代码/日志/错误/JSON）确定性摘要与识别已被取代的工具结果 | 下一 minor（`v1.6.0+`） | `compression.py` 拆分（已完成） | 1.5–2 天 |
| **M3 任务账本** | `ledger` 原语（拟归 Experimental，须在实现验证后批准 Draft Amendment 8）、L0 渲染、checkpoint 持久化、trace、评测 | `v1.6.0`（从原 `v1.5.0` 顺延） | Principle 9 修订（Amendment 8 批准） | 3–4 天 |
| **M4 有出处的长期记忆** | `MemoryFact` 出处字段、从账本写入、出处加权检索、独立注入块、可选 embedding | `v1.7.0`（从原 `v1.6.0` 顺延） | M3；按模型计价（已于 `v1.5.0` 完成） | 4–5 天 |
| **M5 评测持续扩充** | 每个里程碑同步补充 §4.5 的对应用例 | 持续 | — | — |

> 对版本工期的影响：`v1.4.0` 增加约 4–5 天，`v1.5.0` 增加约 5–7 天；新增的 `v1.6.0` 以 M4 为主。如果 `v1.4` 偏紧，M1 可以整体顺延到 `v1.5`，M0 不建议顺延（都是现存 bug）。

---

## 7. 成功标准

- 压缩后大海捞针的召回成功率显著高于当前基线（当前标记不带指针，基线预计很低；M1 落地时先测出基线再定目标值）。
- resume 后 pin 与账本保留率 100%。
- 中文跨 run 偏好命中率与英文持平。
- `assistant_inferred` 内容以事实口吻注入的次数为 0。
- 在以上指标不回退的前提下，长任务的平均每轮输入 token 下降。

---

## 8. 开放问题

1. **账本原语命名**：`ledger`、`notes` 还是 `task_state`？倾向 **`ledger`**，强调“可修订、可审计的账”，与 `pin`（原文保护）区分开。
2. **账本预算口径**：固定 token 数（如 2k），还是按窗口比例计算？倾向**固定上限加小窗口兜底**，如 `min(2_000, int(effective_window * 0.05))`，兼顾小窗口不被挤爆与大窗口不无限膨胀。
3. **embedding 后端**：作为可选依赖（`arcana[embedding]`），还是只定义协议、由用户自带实现？倾向**只定义 `EmbeddingIndex` 协议并附一个参考实现**，不将重量级向量依赖拉进主包。
4. **跨 run 召回**：`recall` 是否允许按 `run:<id>#t7` 召回**以前 run** 的原文（数据来自 trace）？这会扩大原语语义，且默认 `trace_include_turn_content` 与 `trace_include_prompt_snapshots` 均为 `False`（默认落盘 trace 本不含消息原文），建议先明确隐私/落盘前提，在 M4 之后再评估。
5. **LLM 记忆抽取**：默认关闭是否合适？倾向**默认关闭**，开启时计入 `BudgetTracker` 并在 trace 中标明 `assistant_inferred` 出处。
6. **`recall` 默认开关策略（新增）**：当前 `cognitive_primitives` 默认为空，意味着多数用户在默认配置下拿不到“可逆压缩”的召回能力（压缩标记只能隐藏 `recall(...)` 提示）。M1 落地后应评估是否保持显式 opt-in，或在后续版本将 `recall` 设为默认启用。
