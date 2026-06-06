# DeepAgent Demo（混合架构重构版）

本仓库已完成硬清理，唯一实现路径为模块化 DeepAgent：`src/deepagent/`。

新版采用「模块化 + 流水线」混合架构，重点打通：

- 记忆（Conversation Memory）
- RAG 检索（Knowledge Base）
- 工具调用（Tool Manager + 默认检索工具）
- 规划（Planner）
- 自我纠错（Reflector + Replan）

并提供端到端案例：
“获取最新 AI 科技资讯并输出结构化 Markdown”。

## 目录概览

```text
src/deepagent/
  agents/orchestrator.py
  memory/{conversation.py,knowledge_base.py}
  planning/{models.py,planner.py}
  reflection/reflector.py
  tools/{manager.py,news_sources.py,registry.py}
  domain/news_digest/{models.py,service.py,renderer.py}
  cli/main.py
docs/
  design/deepagent_refactor.md
  case/ai_news_digest_walkthrough.md
tests/
```

## 快速开始

### 1) 创建环境

```bash
conda env create -f environment.yml
conda activate deepagent
```

### 2) 配置密钥

```bash
export MINIMAX_API_KEY="your-api-key"
```

### 3) 运行 AI 资讯案例

```bash
PYTHONPATH=src python -m deepagent.cli.main \
  --query "获取最新科技AI资讯并整理成结构化Markdown文档" \
  --output outputs/ai_news_digest.md
```

运行入口统一为模块方式：`python -m deepagent.cli.main`。

## 架构与案例文档

- 设计文档：`docs/design/deepagent_refactor.md`
- 案例文档：`docs/case/ai_news_digest_walkthrough.md`

## 质量检查

```bash
pytest -q
ruff check .
mypy src tests
```

## 许可证

MIT
