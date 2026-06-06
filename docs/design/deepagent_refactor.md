# DeepAgent 混合架构设计说明

## 1. 重构目标
- 将单文件演示代码拆分为可测试、可扩展的模块化结构。
- 打通 `记忆 → 规划 → 工具/RAG → 反思 → 重规划` 闭环。
- 支持以“AI 科技资讯结构化 Markdown 输出”为标准业务案例。

## 2. 目标目录结构
```text
src/deepagent/
  config/
  llm/
  memory/
  tools/
  planning/
  reflection/
  agents/
  domain/news_digest/
  cli/
```

## 3. 关键能力映射

### 3.1 记忆
- 文件: `src/deepagent/memory/conversation.py`
- 能力: 保留有限窗口对话消息，并在执行子任务时注入 Prompt 上下文。

### 3.2 RAG 检索
- 文件: `src/deepagent/memory/knowledge_base.py`
- 能力: 提供可预测的 token-overlap 检索，实现基础 RAG 增强上下文。

### 3.3 工具调用
- 文件: `src/deepagent/tools/manager.py`, `src/deepagent/tools/news_sources.py`
- 能力: 工具注册、执行、异常抛出与降级日志；默认接入 web 与 academic 搜索。

### 3.4 规划
- 文件: `src/deepagent/planning/planner.py`
- 能力: JSON-first 任务分解，失败时回退单任务计划。

### 3.5 自我纠错
- 文件: `src/deepagent/reflection/reflector.py`
- 能力: 结果质量反思 + 失败建议，编排器可按建议触发重规划重试。

## 4. 编排流程
```mermaid
flowchart TD
    userInput[UserInput] --> planCreate[PlannerCreatePlan]
    planCreate --> subtaskExec[ExecuteSubtasks]
    subtaskExec --> toolUse[OptionalToolUse]
    subtaskExec --> ragRead[OptionalRAGContext]
    toolUse --> llmGen[LLMGeneration]
    ragRead --> llmGen
    llmGen --> reflectCheck[ReflectQualityGate]
    reflectCheck -->|pass| memoryWrite[MemoryWrite]
    reflectCheck -->|fail| replanRetry[ReplanRetry]
    replanRetry --> subtaskExec
```

## 5. 端到端案例设计（AI 资讯）
- 业务模块: `src/deepagent/domain/news_digest/`
- 输出模型: `NewsDigest`, `NewsItem`
- 输出格式: Markdown（标题、摘要、分组条目、来源链接、可信度、不确定性）
- 质量门禁:
  - 至少包含来源字段
  - 结构化模型可通过 Pydantic 校验
  - 反思失败时可重试一次（由 `max_retries` 控制）

## 6. 可观测性建议
- 当前已将关键异常路径迁移到 `logging`。
- 建议后续增加事件日志字段：
  - `task_id`, `subtask_id`, `tool_name`, `latency_ms`, `retry_count`, `reflection_success`

## 7. 回滚策略
- 已移除单文件入口，主干仅保留模块化实现与 CLI 入口。
- 如需回滚，建议通过历史 tag 恢复，而不是在主干保留双实现。
