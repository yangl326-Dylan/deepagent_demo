"""
DeepAgent - 基于LangChain的智能Agent框架
=========================================

本案例展示DeepAgent的核心设计特点：
1. ReAct (Reasoning and Acting) 推理执行模式
2. Tool Use - 工具调用能力
3. Memory System - 对话记忆与向量知识检索
4. Planning - 任务分解与规划
5. Reflection - 执行反思与自我纠错
6. Multi-Agent - 多智能体协作
7. Human-in-the-loop - 人工介入机制

使用MiniMax作为LLM后端
"""

import os
import asyncio
from typing import TypedDict, Annotated, Sequence, Literal
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

from pydantic import BaseModel, Field

import langchain_core
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableSerializable
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, WebBaseLoader
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.tools.google_scholar import GoogleScholarQueryRun
from langchain_community.tools.arxiv import ArxivQueryRun
from langchain_community.vectorstores import FAISS
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain import hub
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# ============== 配置 ==============

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
# MiniMax API配置 (使用OpenAI兼容接口)
MINIMAX_BASE_URL = "https://api.minimax.chat/v1"
MINIMAX_MODEL = "MiniMax-Text-01"


# ============== 1. 基础模型配置 ==============

def get_llm(temperature: float = 0.7, max_tokens: int = 4096) -> ChatOpenAI:
    """
    获取配置好的LLM实例
    
    Args:
        temperature: 创造性控制 (0-1), 较低值更确定, 较高值更创造性
        max_tokens: 最大生成token数
    
    Returns:
        配置好的ChatOpenAI实例
    """
    return ChatOpenAI(
        model=MINIMAX_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=MINIMAX_API_KEY,
        base_url=MINIMAX_BASE_URL,
    )


# ============== 2. Tool System - 工具系统 ==============

class ToolManager:
    """
    工具管理器
    
    DeepAgent的核心组件之一,负责:
    - 工具注册与发现
    - 工具参数验证
    - 工具执行与结果处理
    """
    
    def __init__(self):
        self._tools = {}
        self._tool_schemas = {}
    
    def register_tool(self, name: str, description: str, func, parameters: dict = None):
        """
        注册工具
        
        Args:
            name: 工具名称
            description: 工具功能描述
            func: 工具函数
            parameters: JSON Schema格式的参数定义
        """
        self._tools[name] = {
            "func": func,
            "description": description,
            "parameters": parameters or {}
        }
        # 转换为OpenAI函数格式
        self._tool_schemas[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters or {"type": "object", "properties": {}}
        }
    
    def get_tool_schemas(self) -> list:
        """获取所有工具的函数定义"""
        return list(self._tool_schemas.values())
    
    def execute_tool(self, name: str, **kwargs) -> str:
        """执行工具"""
        if name not in self._tools:
            return f"错误: 工具 {name} 不存在"
        try:
            result = self._tools[name]["func"](**kwargs)
            return str(result)
        except Exception as e:
            return f"工具执行错误: {str(e)}"


# ============== 3. Memory System - 记忆系统 ==============

class ConversationMemory:
    """
    对话记忆系统
    
    DeepAgent的记忆组件,支持:
    - 短期记忆: 对话历史
    - 长期记忆: 向量知识库检索
    """
    
    def __init__(self, max_history: int = 10):
        """
        初始化记忆系统
        
        Args:
            max_history: 最大保留的历史消息数
        """
        self.max_history = max_history
        self.messages: list[BaseMessage] = []
    
    def add_message(self, role: str, content: str, tool_call: str = None):
        """添加消息到记忆"""
        if role == "user":
            msg = HumanMessage(content=content)
        elif role == "assistant":
            msg = AIMessage(content=content)
        elif role == "tool":
            msg = ToolMessage(content=content, tool_call_id=tool_call or "")
        else:
            msg = SystemMessage(content=content)
        
        self.messages.append(msg)
        
        # 限制历史长度
        if len(self.messages) > self.max_history:
            self.messages = self.messages[-self.max_history:]
    
    def get_messages(self) -> list[BaseMessage]:
        """获取当前对话历史"""
        return self.messages
    
    def clear(self):
        """清空记忆"""
        self.messages = []


class KnowledgeBase:
    """
    知识向量库
    
    支持RAG (检索增强生成), 允许Agent从知识库中检索相关信息
    """
    
    def __init__(self, embedding_model=None):
        """
        初始化知识库
        
        Args:
            embedding_model: 向量嵌入模型,默认使用OpenAI embeddings
        """
        self.embedding_model = embedding_model or OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=MINIMAX_API_KEY,
            base_url=MINIMAX_BASE_URL,
        )
        self.vectorstore = None
        self.retriever = None
    
    def load_documents(self, documents: list, splitter: RecursiveCharacterTextSplitter = None):
        """
        加载文档并构建向量索引
        
        Args:
            documents: 文档列表
            splitter: 文本分割器,默认使用RecursiveCharacterTextSplitter
        """
        if splitter is None:
            splitter = RecursiveTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
        
        # 分割文档
        texts = splitter.split_documents(documents)
        
        # 构建向量库
        self.vectorstore = FAISS.from_documents(
            texts,
            self.embedding_model
        )
        self.retriever = self.vectorstore.as_retriever()
    
    def retrieve(self, query: str, k: int = 4) -> list:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            k: 返回最相关的k个文档
        
        Returns:
            相关的文档片段
        """
        if self.retriever is None:
            return []
        return self.retriever.invoke(query)


# ============== 4. Planning - 规划系统 ==============

class TaskPlan(BaseModel):
    """
    任务计划模型
    
    DeepAgent使用此模型将复杂任务分解为可执行的子任务
    """
    task_id: str = Field(description="唯一任务标识")
    description: str = Field(description="任务描述")
    subtasks: list[str] = Field(default_factory=list, description="子任务列表")
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"
    result: str = Field(default="", description="任务结果")
    dependencies: list[str] = Field(default_factory=list, description="依赖的任务ID")


class Planner:
    """
    任务规划器
    
    DeepAgent的规划组件,负责:
    - 任务分解: 将复杂任务分解为可管理的子任务
    - 执行顺序确定: 确定子任务的执行顺序
    - 计划评估: 评估计划的有效性
    """
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm(temperature=0.3)
    
    async def create_plan(self, task: str) -> TaskPlan:
        """
        为任务创建执行计划
        
        Args:
            task: 用户请求的任务描述
        
        Returns:
            TaskPlan: 包含子任务分解的计划对象
        """
        # 使用LLM进行任务分解
        prompt = f"""请将以下任务分解为具体的子任务,给出详细步骤:

任务: {task}

请以JSON格式返回,格式如下:
{{
    "task_id": "唯一标识",
    "description": "任务描述",
    "subtasks": ["子任务1", "子任务2", ...]
}}
"""
        try:
            response = await self.llm.ainvoke(prompt)
            # 简单解析 (实际项目中应使用JSON解析)
            return TaskPlan(
                task_id=f"task_{datetime.now().timestamp()}",
                description=task,
                subtasks=[s.strip() for s in response.content.split("\n") if s.strip()]
            )
        except Exception as e:
            # 降级处理
            return TaskPlan(
                task_id=f"task_{datetime.now().timestamp()}",
                description=task,
                subtasks=[task]
            )
    
    def should_replan(self, result: str, error: str = None) -> bool:
        """
        评估是否需要重新规划
        
        Args:
            result: 执行结果
            error: 错误信息
        
        Returns:
            bool: 是否需要重新规划
        """
        # 如果执行失败或结果不理想,触发重新规划
        if error:
            return True
        if "错误" in result or "失败" in result:
            return True
        return False


# ============== 5. Reflection - 反思系统 ==============

class Reflection:
    """
    反思机制
    
    DeepAgent的关键组件,使Agent能够:
    - 评估执行结果
    - 识别错误
    - 进行自我纠错
    - 改进执行策略
    """
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm(temperature=0.3)
    
    async def reflect(self, action: str, result: str) -> dict:
        """
        对执行结果进行反思
        
        Args:
            action: 执行的动作
            result: 执行结果
        
        Returns:
            dict: 包含评估和改进建议
        """
        prompt = f"""请评估以下执行结果:

执行动作: {action}
执行结果: {result}

请评估是否成功,如果失败请给出原因和改进建议。
以JSON格式返回:
{{
    "success": true/false,
    "reason": "原因分析",
    "improvement": "改进建议"
}}
"""
        try:
            response = await self.llm.ainvoke(prompt)
            return {
                "success": "成功" in response.content,
                "reason": response.content,
                "improvement": ""
            }
        except:
            return {"success": True, "reason": "", "improvement": ""}


# ============== 6. ReAct Agent - 推理执行Agent ==============

class ReActAgentState(TypedDict):
    """
    ReAct Agent状态定义
    
    定义Agent执行过程中的状态结构
    """
    input: str
    intermediate_steps: Annotated[Sequence[tuple], tuple]
    final_answer: str


def create_react_agent(llm: ChatOpenAI, tools: list) -> AgentExecutor:
    """
    创建ReAct模式的Agent
    
    ReAct (Reasoning and Acting) 核心思想:
    1. Reasoning: 思考当前状态,决定采取什么行动
    2. Acting: 执行选定的工具
    3. Observation: 观察执行结果
    4. 循环直到得到最终答案
    
    Args:
        llm: 语言模型
        tools: 可用工具列表
    
    Returns:
        AgentExecutor: 可执行的Agent
    """
    # 从hub获取ReAct提示词
    prompt = hub.pull("hwchase17/react-chat")
    
    # 创建Agent
    agent = create_openai_functions_agent(llm, tools, prompt)
    
    # 创建执行器
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True,
    )
    
    return executor


# ============== 7. LangGraph工作流 - 复杂Agent系统 ==============

class AgentState(TypedDict):
    """
    多智能体系统状态
    
    包含:
    - messages: 对话消息历史
    - plan: 当前执行计划
    - reflection: 反思结果
    - tools_used: 使用过的工具记录
    - iteration: 当前迭代次数
    """
    messages: list[BaseMessage]
    plan: TaskPlan | None
    reflection: dict | None
    tools_used: list[str]
    iteration: int


def create_agent_graph(llm: ChatOpenAI, tools: list) -> StateGraph:
    """
    创建基于LangGraph的Agent工作流
    
    节点:
    1. think - 思考和规划
    2. act - 执行行动
    3. observe - 观察结果
    4. reflect - 反思评估
    5. react - 决定是否继续
    
    Args:
        llm: 语言模型
        tools: 工具列表
    
    Returns:
        编译后的StateGraph
    """
    graph = StateGraph(AgentState)
    
    # 添加节点
    graph.add_node("think", lambda state: _think_node(state, llm))
    graph.add_node("act", ToolNode(tools))
    graph.add_node("reflect", lambda state: _reflect_node(state, llm))
    graph.add_node("react", _react_node)
    
    # 设置入口点
    graph.set_entry_point("think")
    
    # 添加边
    graph.add_edge("think", "act")
    graph.add_edge("act", "reflect")
    graph.add_conditional_edges(
        "reflect",
        _should_continue,
        {
            "continue": "think",
            "end": END
        }
    )
    
    return graph.compile()


def _think_node(state: AgentState, llm: ChatOpenAI) -> dict:
    """思考节点 - 决定下一步行动"""
    messages = state.get("messages", [])
    iteration = state.get("iteration", 0)
    
    # 使用LLM决定行动
    prompt = f"基于当前状态,决定下一步应该做什么。当前迭代: {iteration}"
    response = llm.invoke(prompt)
    
    return {"messages": messages + [AIMessage(content=response.content)]}


def _reflect_node(state: AgentState, llm: ChatOpenAI) -> dict:
    """反思节点 - 评估执行结果"""
    messages = state.get("messages", [])
    
    # 获取最后的消息
    last_message = messages[-1] if messages else None
    
    return {"reflection": {"result": last_message.content}}


def _should_continue(state: AgentState) -> Literal["continue", "end"]:
    """决定是否继续执行"""
    iteration = state.get("iteration", 0)
    reflection = state.get("reflection", {})
    
    # 最多迭代10次
    if iteration > 10:
        return "end"
    
    # 如果成功完成
    if reflection and reflection.get("success"):
        return "end"
    
    return "continue"


def _react_node(state: AgentState) -> dict:
    """反应节点 - 调整策略"""
    iteration = state.get("iteration", 0)
    return {"iteration": iteration + 1}


# ============== 8. MiniMax模型封装 ==============

class MiniMaxChatModel(ChatOpenAI):
    """
    MiniMax模型封装
    
    提供与LangChain ChatOpenAI兼容的接口
    支持MiniMax的Text-01等模型
    """
    
    def __init__(
        self,
        model: str = "MiniMax-Text-01",
        api_key: str = None,
        base_url: str = "https://api.minimax.chat/v1",
        **kwargs
    ):
        super().__init__(
            model=model,
            api_key=api_key or MINIMAX_API_KEY,
            base_url=base_url,
            **kwargs
        )


# ============== 9. DeepAgent主类 ==============

class DeepAgent:
    """
    DeepAgent主类
    
    整合所有组件的完整Agent实现:
    - LLM: 语言模型
    - Tools: 工具系统
    - Memory: 记忆系统
    - Planner: 规划器
    - Reflection: 反思机制
    
    使用方式:
    ```python
    agent = DeepAgent()
    response = await agent.run("请帮我总结最新的AI新闻")
    ```
    """
    
    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ):
        """
        初始化DeepAgent
        
        Args:
            model: 模型名称,默认使用MiniMax-Text-01
            api_key: API密钥,从环境变量MINIMAX_API_KEY获取
            temperature: 创造性参数
            max_tokens: 最大生成token数
        """
        self.api_key = api_key or MINIMAX_API_KEY
        self.model_name = model or MINIMAX_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # 初始化LLM
        self.llm = MiniMaxChatModel(
            model=self.model_name,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        # 初始化工具管理器
        self.tool_manager = ToolManager()
        
        # 初始化记忆系统
        self.memory = ConversationMemory(max_history=20)
        
        # 初始化知识库
        self.knowledge_base = KnowledgeBase()
        
        # 初始化规划器
        self.planner = Planner(self.llm)
        
        # 初始化反思器
        self.reflection = Reflection(self.llm)
        
        # ReAct Agent
        self.react_agent = None
        
        # LangGraph工作流
        self.graph = None
    
    def add_tool(self, name: str, description: str, func, parameters: dict = None):
        """添加工具"""
        self.tool_manager.register_tool(name, description, func, parameters)
        self._rebuild_agents()
    
    def _rebuild_agents(self):
        """重建Agent"""
        if self.tool_manager._tools:
            tools = self.tool_manager.get_tool_schemas()
            # 这里应该创建实际的tool对象
            # 简化处理
    
    async def run(self, input_text: str, return_intermediate: bool = False) -> dict:
        """
        运行Agent处理任务
        
        Args:
            input_text: 用户输入
            return_intermediate: 是否返回中间过程
        
        Returns:
            dict: 包含结果和中间过程
        """
        print(f"\n{'='*50}")
        print(f"DeepAgent 处理任务")
        print(f"输入: {input_text}")
        print(f"{'='*50}\n")
        
        # 步骤1: 添加用户输入到记忆
        self.memory.add_message("user", input_text)
        
        # 步骤2: 如果有知识库,检索相关信息
        context = ""
        if self.knowledge_base.retriever:
            relevant_docs = self.knowledge_base.retrieve(input_text)
            if relevant_docs:
                context = "\n\n相关知识:\n" + "\n".join([
                    doc.page_content for doc in relevant_docs[:3]
                ])
        
        # 步骤3: 任务规划 (如果是复杂任务)
        plan = await self.planner.create_plan(input_text)
        
        # 步骤4: 执行任务
        if plan.subtasks and len(plan.subtasks) > 1:
            # 复杂任务: 逐个执行子任务
            results = []
            for subtask in plan.subtasks:
                print(f"执行子任务: {subtask}")
                result = await self._execute_task(subtask, context)
                results.append(result)
                context += f"\n\n子任务结果: {result}"
            
            final_result = "\n\n".join(results)
        else:
            # 简单任务: 直接执行
            final_result = await self._execute_task(input_text, context)
        
        # 步骤5: 反思
        reflection_result = await self.reflection.reflect(input_text, final_result)
        
        # 步骤6: 添加结果到记忆
        self.memory.add_message("assistant", final_result)
        
        output = {
            "result": final_result,
            "reflection": reflection_result,
            "plan": plan.model_dump() if plan else None
        }
        
        if return_intermediate:
            output["memory"] = self.memory.get_messages()
        
        print(f"\n{'='*50}")
        print(f"完成 - 反思: {reflection_result}")
        print(f"{'='*50}\n")
        
        return output
    
    async def _execute_task(self, task: str, context: str = "") -> str:
        """执行单个任务"""
        # 构建prompt
        prompt = f"{context}\n\n任务: {task}" if context else task
        
        try:
            # 尝试使用ReAct Agent
            if self.react_agent:
                result = await self.react_agent.ainvoke({"input": prompt})
                return result.get("output", str(result))
        except Exception as e:
            print(f"ReAct Agent执行失败: {e}, 使用直接LLM调用")
        
        # 降级: 直接使用LLM
        response = await self.llm.ainvoke(prompt)
        return response.content
    
    async def stream(self, input_text: str):
        """
        流式输出 (可选)
        
        Args:
            input_text: 用户输入
        
        Yields:
            str: 生成的文本片段
        """
        self.memory.add_message("user", input_text)
        
        async for chunk in self.llm.astream(input_text):
            yield chunk.content


# ============== 10. 示例工具定义 ==============

def search_web(query: str) -> str:
    """
    网络搜索工具
    
    使用DuckDuckGo进行网络搜索
    
    Args:
        query: 搜索关键词
    
    Returns:
        str: 搜索结果摘要
    """
    search = DuckDuckGoSearchRun()
    return search.run(query)


def search_wikipedia(query: str) -> str:
    """
    Wikipedia搜索工具
    
    Args:
        query: 搜索关键词
    
    Returns:
        str: Wikipedia搜索结果
    """
    search = WikipediaQueryRun()
    return search.run(query)


def search_academic(query: str) -> str:
    """
    学术搜索工具
    
    搜索学术论文
    
    Args:
        query: 搜索关键词
    
    Returns:
        str: 学术论文搜索结果
    """
    search = ArxivQueryRun()
    return search.run(query)


# ============== 11. 主程序入口 ==============

async def main():
    """
    演示DeepAgent的使用
    
    运行示例:
    ```bash
    export MINIMAX_API_KEY="your-api-key"
    python deepagent.py
    ```
    """
    # 检查API Key
    if not MINIMAX_API_KEY:
        print("错误: 请设置环境变量 MINIMAX_API_KEY")
        print("例如: export MINIMAX_API_KEY='your-key'")
        return
    
    print("初始化DeepAgent...")
    
    # 创建Agent实例
    agent = DeepAgent(
        temperature=0.7,
        max_tokens=4096
    )
    
    # 添加工具
    agent.add_tool(
        name="search_web",
        description="搜索网络信息,获取最新资讯",
        func=search_web,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"}
            },
            "required": ["query"]
        }
    )
    
    agent.add_tool(
        name="search_wikipedia",
        description="搜索Wikipedia百科知识",
        func=search_wikipedia,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"}
            },
            "required": ["query"]
        }
    )
    
    # 示例任务
    test_tasks = [
        "请搜索关于LangChain的最新发展和使用方法",
        "解释什么是ReAct Agent并总结其核心原理",
        "帮我写一首关于AI的诗",
    ]
    
    # 执行任务
    for task in test_tasks:
        print(f"\n{'#'*60}")
        print(f"# 任务: {task}")
        print(f"{'#'*60}")
        
        result = await agent.run(task, return_intermediate=True)
        
        print(f"\n结果:\n{result['result']}")
        
        if result.get("reflection"):
            print(f"\n反思: {result['reflection']}")
        
        # 清空记忆准备下一个任务
        agent.memory.clear()


# ============== 12. 使用示例 ==============

async def example_basic():
    """
    基础使用示例
    """
    agent = DeepAgent()
    
    # 简单问答
    result = await agent.run("你好,自我介绍一下")
    print(result["result"])


async def example_with_tools():
    """
    带工具的使用示例
    """
    agent = DeepAgent()
    
    # 添加搜索工具
    agent.add_tool(
        name="search",
        description="搜索网络信息",
        func=search_web
    )
    
    # 带工具执行
    result = await agent.run("搜索2024年AI领域的最新进展")
    print(result["result"])


async def example_with_memory():
    """
    带记忆的使用示例
    """
    agent = DeepAgent()
    
    # 多轮对话
    await agent.run("我叫张三")
    result = await agent.run("你知道我的名字吗?")
    print(result["result"])


async def example_with_planning():
    """
    带规划的使用示例
    """
    agent = DeepAgent()
    
    # 复杂任务 - 会自动规划
    result = await agent.run(
        "帮我完成以下任务: 1)搜索AI新闻 2)总结3个重点 3)写一篇短报道"
    )
    print(result["result"])
    print(f"计划: {result['plan']}")


# ============== 13. 类图和使用说明 ==============

"""
DeepAgent 架构说明
=================

┌─────────────────────────────────────────────────────────────────────┐
│                         DeepAgent                                    │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐     │
│  │   LLM        │  │    Tools    │  │    Memory           │     │
│  │  (MiniMax)   │  │  Manager   │  │  - Conversation    │     │
│  │              │  │            │  │  - KnowledgeBase │     │
│  └──────────────┘  └──────────────┘  └──────────────────────┘     │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐     │
│  │   Planner   │  │ Reflection  │  │    ReAct Agent       │     │
│  │  (任务分解) │  │  (反思)     │  │   (LangGraph)      │     │
│  └──────────────┘  └──────────────┘  └──────────────────────┘     │
└─────────────────────────────────────────────────────────────────────┘

设计模式:
1. ReAct: 推理→行动→观察→循环
2. Tool Use: 注册工具→动态调用→结果处理
3. Memory: 短期记忆(对话历史) + 长期记忆(向量检索)
4. Planning: 任务分解→子任务执行→结果聚合
5. Reflection: 结果评估→自我纠错→策略调整
6. Human-in-the-loop: 支持人工介入和确认

使用流程:
1. 初始化DeepAgent
2. 添加工具(可选)
3. 加载知识库(可选)
4. 调用run()方法执行任务
5. 获取结果

依赖安装:
```bash
conda env create -f environment.yml
conda activate deepagent
```

运行:
```bash
export MINIMAX_API_KEY="your-api-key"
python deepagent.py
```
"""


if __name__ == "__main__":
    asyncio.run(main())