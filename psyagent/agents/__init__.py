"""智能体层：角色定义、编排循环、可插拔 Provider 与轨迹记录。

    core.py       原生 ReAct 编排（A 方案）
    graph.py      LangGraph 适配（B 方案，可选）
    providers.py  可插拔 LLM Provider（原生 function calling / 离线假模型）
    trace.py      决策轨迹记录与回放
"""

from .core import Agent, AgentResult, Role, build_forum_host_role, build_report_role, build_roles
from .providers import (
    FakeProvider,
    LLMProvider,
    NativeToolProvider,
    ProviderError,
    ProviderResponse,
    ToolCall,
    get_provider,
)
from .trace import RunRecord, StepRecord, ToolCallRecord, TraceRecorder, list_traces, load_trace

__all__ = [
    "Agent",
    "AgentResult",
    "Role",
    "build_roles",
    "build_report_role",
    "build_forum_host_role",
    "LLMProvider",
    "NativeToolProvider",
    "FakeProvider",
    "ProviderResponse",
    "ProviderError",
    "ToolCall",
    "get_provider",
    "TraceRecorder",
    "RunRecord",
    "StepRecord",
    "ToolCallRecord",
    "load_trace",
    "list_traces",
]
