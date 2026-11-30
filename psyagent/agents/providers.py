"""
可插拔 LLM Provider —— A+B 方案里的"适配层"。

为什么要有这一层
--------------
同一个 ReAct 循环，需要能跑在三种后端上：

    1. 原生 function calling（DeepSeek / OpenAI / 通义 等）
       -> NativeToolProvider
    2. 不支持 function calling 的模型（靠 prompt 约定 + 文本解析）
       -> (可扩展 PromptToolProvider)
    3. 离线假模型（单元测试、CI、没有 key 时的自检）
       -> FakeProvider

Agent 编排代码只依赖 Provider 接口，因此换模型、换协议、做离线测试
都不需要改动编排逻辑。这正是面试里"你怎么保证 Agent 可测试"的答案。

接口契约
--------
    provider.complete(messages, tools, temperature, tag) -> ProviderResponse

`messages` 采用 OpenAI 消息格式（含 assistant.tool_calls 与 role="tool"），
因为它是事实标准，供应商差异最小。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class ProviderResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: int = 0
    raw: dict[str, Any] | None = None


class ProviderError(RuntimeError):
    pass


class LLMProvider:
    """Provider 基类。"""

    name = "base"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tag: str = "",
    ) -> ProviderResponse:
        raise NotImplementedError

    # ---------------- 消息构造小工具（各 Provider 共用） ---------------- #
    @staticmethod
    def assistant_message(text: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant"}
        # 注意：部分供应商要求 content 非空，纯工具调用时给空字符串而非 null
        msg["content"] = text or ""
        if tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments or "{}"},
                }
                for tc in tool_calls
            ]
        return msg

    @staticmethod
    def tool_message(tool_call_id: str, content: Any) -> dict[str, Any]:
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


# ====================================================================== #
# 原生 function calling
# ====================================================================== #
class NativeToolProvider(LLMProvider):
    """走 OpenAI 兼容的 tools / tool_calls 协议。

    复用 psyagent.llm.LLMClient 的 HTTP 层（重试、记账、超时），
    只在其上加一层"把响应解析成 ToolCall 列表"的适配。
    """

    name = "native"

    def __init__(self, client=None) -> None:
        from ..llm import LLMClient

        self.client = client or LLMClient()

    @property
    def model(self) -> str:
        return self.client.model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tag: str = "",
    ) -> ProviderResponse:
        payload: dict[str, Any] = {
            "model": self.client.model,
            "messages": messages,
            "temperature": self.client.temperature if temperature is None else temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        start = time.time()
        # 将客户端异常转成 Provider 契约异常，交由引擎记录失败 trace。
        from ..llm import LLMError
        try:
            resp = self.client.post_chat(payload, tag=tag)
        except LLMError as exc:
            raise ProviderError(str(exc)) from exc
        elapsed_ms = int((time.time() - start) * 1000)

        usage = resp.get("usage") or {}
        # post_chat 已累加 token；这里仅补充调用元信息，避免重复记账。
        self.client.usage.calls += 1
        self.client.usage.elapsed_seconds += elapsed_ms / 1000.0
        self.client.usage.history.append({"tag": tag, "elapsed": elapsed_ms / 1000.0, "usage": usage})

        choices = resp.get("choices") or []
        if not choices:
            raise ProviderError(f"响应缺少 choices: {json.dumps(resp, ensure_ascii=False)[:300]}")
        choice = choices[0]
        msg = choice.get("message") or {}

        calls: list[ToolCall] = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or "{}"
            calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{i}",
                    name=fn.get("name") or "",
                    arguments=_parse_arguments(raw),
                    raw_arguments=raw,
                )
            )

        return ProviderResponse(
            text=msg.get("content") or "",
            tool_calls=calls,
            finish_reason=choice.get("finish_reason") or "",
            usage=usage,
            elapsed_ms=elapsed_ms,
            raw=resp,
        )


def _parse_arguments(raw: str | dict | None) -> dict[str, Any]:
    """解析工具参数。模型偶尔会给出非法 JSON，做容错。"""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    s = str(raw).strip()
    if not s:
        return {}
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {"_value": v}
    except json.JSONDecodeError:
        # 常见脏输出：用单引号、末尾多余逗号
        try:
            return json.loads(s.replace("'", '"').rstrip(","))
        except json.JSONDecodeError:
            return {"_raw": s, "_parse_error": True}


# ====================================================================== #
# 离线假模型
# ====================================================================== #
class FakeProvider(LLMProvider):
    """确定性假模型，用于离线测试 ReAct 循环与 trace。

    工作方式：按预设脚本逐次返回响应。可以用它精确构造
    "调用工具 -> 拿到结果 -> 再调用 -> 给最终答案" 的完整流程，
    从而在**不消耗任何 token** 的情况下测试编排逻辑。

    也支持 `plan` 简写：给出 [(tool, args), ...] 序列 + 最终答案，
    自动展开成逐轮响应。
    """

    name = "fake"

    def __init__(
        self,
        plan: list[tuple[str, dict[str, Any]]] | None = None,
        final_answer: str = "（离线测试的最终结论）",
        model: str = "fake-model",
        fail_tools: list[str] | None = None,
    ) -> None:
        self.model = model
        self.final_answer = final_answer
        self.fail_tools = set(fail_tools or [])
        self._responses: list[ProviderResponse] = []
        self._cursor = 0
        self.calls: list[dict[str, Any]] = []

        for i, (tool, args) in enumerate(plan or []):
            name = f"__fail__{tool}" if tool in self.fail_tools else tool
            self._responses.append(
                ProviderResponse(
                    text=f"我需要先调用 {tool} 获取数据。",
                    tool_calls=[
                        ToolCall(id=f"call_{i}", name=name, arguments=args, raw_arguments=json.dumps(args, ensure_ascii=False))
                    ],
                    finish_reason="tool_calls",
                    usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                )
            )
        # 最后一轮：给结论
        self._responses.append(
            ProviderResponse(
                text=self.final_answer,
                tool_calls=[],
                finish_reason="stop",
                usage={"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            )
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tag: str = "",
    ) -> ProviderResponse:
        self.calls.append({"n_messages": len(messages), "tag": tag, "tools": len(tools or [])})
        if self._cursor >= len(self._responses):
            return ProviderResponse(
                text=self.final_answer, finish_reason="stop",
                usage={"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            )
        r = self._responses[self._cursor]
        self._cursor += 1
        return r


def get_provider(kind: str = "auto", **kwargs) -> LLMProvider:
    """按名称取 Provider。

    kind:
        auto   有 key 则原生，无 key 则抛错（由调用方决定是否降级为 fake）
        native 原生 function calling
        fake   离线假模型
    """
    if kind == "fake":
        return FakeProvider(**kwargs)
    if kind in ("native", "auto"):
        return NativeToolProvider(**kwargs)
    raise ValueError(f"未知 provider 类型: {kind!r}")
