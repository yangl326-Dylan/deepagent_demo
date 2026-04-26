# DeepAgent Demo

基于LangChain的DeepAgent智能Agent案例，展示ReAct、Tool Use、Memory、Planning、Reflection等核心设计模式。

## 功能特点

- **ReAct Agent** - 推理执行模式
- **Tool System** - 工具调用能力
- **Memory System** - 对话记忆与向量知识检索
- **Planning** - 任务分解与规划
- **Reflection** - 执行反思与自我纠错

## 快速开始

### 1. 创建环境

```bash
conda env create -f environment.yml
conda activate deepagent_demo
```

### 2. 设置API Key

```bash
export MINIMAX_API_KEY="your-api-key"
```

### 3. 运行

```bash
python deepagent.py
```

## 环境要求

- Python 3.12
- Conda
- MiniMax API Key

## 许可证

MIT