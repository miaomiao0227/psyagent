"""
B 方案：LangGraph 适配层。

定位
----
**这是 A 方案（原生 ReAct）的可选替代引擎，不是替代品。**
两者共用同一套 `Role` / `ToolRegistry` / `TraceRecorder` / `MeasurementView`，
只替换"谁来驱动循环"这一件事。

    core.py   原生 ReAct —— 零依赖，逻辑全部自己控制，便于讲解与调试
    graph.py  LangGraph —— 提供状态图、检查点、人工介入、可视化

为什么两个都要
------------
招聘 JD 常见两种表述：
    "熟悉 Agent 原理，能自己实现工具调用循环"
    "使用过 LangChain / LangGraph / LlamaIndex 等框架者优先"
只答一个都不完整。自己写证明懂原理，用框架证明能对接生态。

设计约束
--------
· **LangGraph 未安装时本模块仍可导入**，只是 `build_graph()` 会抛异常。
  这样 CI 和离线自检不受影响。
· 图的节点与 A 方案的循环步骤一一对应，便于对照阅读：
      agent(调模型) -> should_continue? -> tools(执行工具) -> agent ...
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from .core import DEFAULT_DATA_NOTE, Role
from .providers import LLMProvider, ProviderError, ToolCall
from .trace import TraceRecorder

LANGGRAPH_AVAILABLE = False
_LANGGRAPH_IMPORT_ERROR = ""
try:  # pragma: no cover - 取决于运行环境
    from langgraph.graph import END, StateGraph  # type: ignore

    LANGGRAPH_AVAILABLE = True
except ImportError as exc:  # pragma: no cover
    _LANGGRAPH_IMPORT_ERROR = str(exc)


class AgentState(TypedDict, total=False):
    """LangGraph 的状态定义。

    与 A 方案循环里的局部变量一一对应：
        messages        -> messages 列表
        total_tokens    -> 累计 token
        steps           -> 当前步数
        warnings        -> 护栏触发记录
        stopped_reason  -> 终止原因
    """

    messages: list[dict[str, Any]]
    total_tokens: int
    steps: int
    warnings: list[str]
    stopped_reason: str
    answer: str
    _pending_tool_calls: list[ToolCall]


@dataclass
class GraphConfig:
    max_steps: int = 8
    max_total_tokens: int = 200_000
    verbose: bool = True
    enable_checkpoint: bool = False   # 需要 langgraph.checkpoint 时再开


class LangGraphRunner:
    """用 LangGraph 驱动同一个 ReAct 循环。"""

    def __init__(
        self,
        role: Role,
        provider: LLMProvider,
        registry,
        view,
        config: GraphConfig | None = None,
    ) -> None:
        if not LANGGRAPH_AVAILABLE:
            raise RuntimeError(
                "LangGraph 未安装，无法使用 B 方案引擎。\n"
                f"  导入错误: {_LANGGRAPH_IMPORT_ERROR}\n"
                "  安装: pip install langgraph\n"
                "  或者改用 A 方案: from psyagent.agents.core import Agent"
            )
        self.role = role
        self.provider = provider
        self.registry = registry
        self.view = view
        self.config = config or GraphConfig(max_steps=role.max_steps)
        self._recorder: TraceRecorder | None = None
        self._seen_calls: dict[tuple[str, str], int] = {}
        self._graph = self._build()

    # ---------------- 图构建 ---------------- #
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("agent", self._node_agent)
        g.add_node("tools", self._node_tools)
        g.set_entry_point("agent")
        g.add_conditional_edges(
            "agent",
            self._route_after_agent,
            {"tools": "tools", "end": END},
        )
        g.add_edge("tools", "agent")
        return g.compile()

    # ---------------- 节点实现 ---------------- #
    def _node_agent(self, state: AgentState) -> AgentState:
        """节点1：调模型，决定是调工具还是给结论。"""
        step = state.get("steps", 0) + 1
        tools_schema = self.registry.openai_schemas(only=self.role.tools)
        try:
            resp = self.provider.complete(
                state["messages"], tools=tools_schema,
                temperature=self.role.temperature, tag=f"{self.role.name}:step{step}",
            )
        except ProviderError as exc:
            if self._recorder:
                self._recorder.add_step(step, error=str(exc))
            return {**state, "steps": step, "stopped_reason": "provider_error",
                    "answer": f"[LLM 调用失败] {exc}"}

        usage = resp.usage or {}
        total = state.get("total_tokens", 0) + int(usage.get("total_tokens") or 0)
        if self._recorder:
            self._recorder.add_step(
                step=step, thought=resp.text, llm_elapsed_ms=resp.elapsed_ms,
                usage=usage, finish_reason=resp.finish_reason,
            )
        if self.config.verbose and resp.text:
            print(f"  [{self.role.name} 第{step}步] 思考: {resp.text.strip()[:100]}")

        messages = list(state["messages"])
        messages.append(LLMProvider.assistant_message(resp.text, resp.tool_calls))

        warnings = list(state.get("warnings", []))
        stopped = state.get("stopped_reason", "")
        if total > self.config.max_total_tokens:
            warnings.append(f"token 预算耗尽（{total} > {self.config.max_total_tokens}）")
            stopped = "token_budget_exceeded"
        if step >= self.config.max_steps and resp.tool_calls:
            warnings.append(f"步数达上限 {self.config.max_steps}")
            stopped = stopped or "max_steps_reached"

        return {
            **state,
            "messages": messages,
            "steps": step,
            "total_tokens": total,
            "warnings": warnings,
            "stopped_reason": stopped,
            "answer": resp.text if not resp.tool_calls else state.get("answer", ""),
            "_pending_tool_calls": resp.tool_calls,  # 供路由与工具节点使用
        }

    def _route_after_agent(self, state: AgentState) -> str:
        if state.get("stopped_reason") in ("provider_error", "token_budget_exceeded", "max_steps_reached"):
            return "end"
        pending = state.get("_pending_tool_calls") or []
        return "tools" if pending else "end"

    def _node_tools(self, state: AgentState) -> AgentState:
        """节点2：执行工具，把结果作为 tool 消息回灌。"""
        calls = state.get("_pending_tool_calls") or []
        messages = list(state["messages"])
        for tc in calls:
            key = (tc.name, str(sorted(tc.arguments.items())))
            self._seen_calls[key] = self._seen_calls.get(key, 0) + 1
            if self._seen_calls[key] > 2:
                messages.append(
                    LLMProvider.tool_message(
                        tc.id,
                        {"ok": False, "error": f"你已用相同参数调用过 {tc.name} 两次，请换工具或给结论。"},
                    )
                )
                if self._recorder:
                    self._recorder.add_tool_call(
                        self._recorder.steps[-1], tc.name, tc.arguments, False, error="重复调用被拦截"
                    )
                continue

            t0 = time.time()
            result = self.registry.call(tc.name, self.view, tc.arguments, allowed_tools=self.role.tools)
            elapsed_ms = int((time.time() - t0) * 1000)
            messages.append(LLMProvider.tool_message(tc.id, result.to_dict()))
            if self._recorder:
                self._recorder.add_tool_call(
                    self._recorder.steps[-1], tc.name, tc.arguments, result.ok,
                    result=result.data, error=result.error, elapsed_ms=elapsed_ms, persist_full=True,
                )
            if self.config.verbose:
                if result.ok:
                    keys = list(result.data.keys())[:6] if isinstance(result.data, dict) else ""
                    print(f"      工具 {tc.name} OK ({elapsed_ms}ms) keys={keys}")
                else:
                    print(f"      工具 {tc.name} 失败: {result.error[:80]}")

        return {**state, "messages": messages, "_pending_tool_calls": []}

    # ---------------- 对外入口 ---------------- #
    def run(self, objective: str, extras: dict[str, Any] | None = None):
        from .core import AgentResult

        tools_catalog = self.registry.catalog_text(only=self.role.tools)
        system = self.role.system_prompt(tools_catalog, DEFAULT_DATA_NOTE)

        self._recorder = TraceRecorder(
            role=f"lg_{self.role.name}",
            objective=objective,
            model=getattr(self.provider, "model", ""),
            extras={"engine": "langgraph", "tools": self.role.tools, **(extras or {})},
        )
        self._seen_calls = {}
        started = time.time()

        init: AgentState = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": objective},
            ],
            "total_tokens": 0,
            "steps": 0,
            "warnings": [],
            "stopped_reason": "",
            "answer": "",
        }
        final = self._graph.invoke(init)
        stopped = final.get("stopped_reason") or ("model_finished" if final.get("answer") else "unknown")
        answer = final.get("answer") or "（未给出结论）"
        self._recorder.finish(answer, stopped)

        r = self._recorder.record
        return AgentResult(
            role=f"lg_{self.role.name}",
            answer=answer,
            steps=final.get("steps", 0),
            tool_calls=r.n_tool_calls,
            total_tokens=final.get("total_tokens", 0),
            elapsed_seconds=r.elapsed_seconds,
            stopped_reason=stopped,
            trace_path=str(self._recorder.path),
            warnings=final.get("warnings", []),
        )

    def mermaid(self) -> str:
        """输出图结构，便于文档与面试展示。"""
        return (
            "graph TD\n"
            "    START --> agent[agent: 调模型]\n"
            "    agent -->|有 tool_calls| tools[tools: 执行工具]\n"
            "    agent -->|无 tool_calls / 触顶| END\n"
            "    tools --> agent\n"
        )


def describe_engines() -> str:
    """打印两种引擎的可用状态，供自检脚本调用。"""
    lines = [
        "Agent 编排引擎:",
        "  A. 原生 ReAct (psyagent.agents.core.Agent)      —— 可用（零依赖）",
    ]
    if LANGGRAPH_AVAILABLE:
        lines.append("  B. LangGraph  (psyagent.agents.graph.LangGraphRunner) —— 可用")
    else:
        lines.append(
            "  B. LangGraph  (psyagent.agents.graph.LangGraphRunner) —— 未安装\n"
            "       安装命令: pip install langgraph"
        )
    return "\n".join(lines)
