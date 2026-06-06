# AI 科技资讯结构化 Markdown 案例

## 任务目标
输入：

`请获取最新科技 AI 资讯，并整理成结构化、条理清晰的 Markdown 文档`

输出：
- 摘要概览
- 分组资讯条目（模型/应用等）
- 每条包含来源与可信度
- 风险与不确定性

## 执行流程
```mermaid
flowchart TD
    taskInput[TaskInput] --> sourceFetch[SourceFetch]
    sourceFetch --> dedup[Deduplicate]
    dedup --> structure[BuildNewsDigestSchema]
    structure --> markdown[RenderMarkdown]
    markdown --> reflection[ReflectionGate]
    reflection -->|pass| done[DeliverResult]
    reflection -->|fail| retry[RetryWithImprovement]
    retry --> structure
```

## 关键实现文件
- 编排器：`src/deepagent/agents/orchestrator.py`
- 案例服务：`src/deepagent/domain/news_digest/service.py`
- Markdown 渲染：`src/deepagent/domain/news_digest/renderer.py`
- CLI：`src/deepagent/cli/main.py`

## 运行方式
```bash
PYTHONPATH=src python -m deepagent.cli.main \
  --query "获取最新科技AI资讯并整理成结构化Markdown文档" \
  --output outputs/ai_news_digest.md
```

## 产出示例结构
```markdown
# 最新 AI 科技资讯简报

## 摘要概览
- ...

## 模型
### ...
- 来源: [Arxiv](...)
- 可信度: 0.75

## 风险与不确定性
- ...
```

## 失败重试策略
- 若反思结果 `success=false`，编排器会带入 `improvement` 重跑计划。
- 若外部搜索失败，服务层会返回低可信度占位结果并标记不确定性。
