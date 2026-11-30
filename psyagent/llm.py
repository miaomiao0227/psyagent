"""
零依赖 LLM 客户端：只用标准库 urllib 调用任何 OpenAI 兼容接口。

为什么不用 openai SDK：
  1. 你的 PyCharm 环境装什么都能跑，但我想让这套代码在"什么都没有"的机器上也能起来；
  2. 面试里"手写 HTTP 客户端 + 重试 + token 记账 + 超时"比"from openai import OpenAI"更能体现工程能力；
  3. 后面做评测要精确统计 token 成本和时延，自己控制请求层更方便。

已实现的生产细节：
  - 指数退避重试（针对 429/5xx/网络超时），非重试类错误立即抛出
  - 每次调用记录 prompt/completion token，累计到 usage 账本
  - 硬性成本护栏：超过预算直接抛 BudgetExceeded，防止跑飞烧钱
  - 强制 JSON 输出（response_format=json_object）并做容错解析
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import LLMConfig

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """LLM 调用失败。"""


class BudgetExceeded(RuntimeError):
    """本次运行的 token 预算已耗尽。"""


@dataclass
class Usage:
    """token 账本。"""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    retries: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def add(self, usage: dict[str, Any], elapsed: float, retries: int, tag: str = "") -> None:
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.total_tokens += int(usage.get("total_tokens") or 0)
        self.elapsed_seconds += elapsed
        self.retries += retries
        self.history.append(
            {
                "tag": tag,
                "elapsed": round(elapsed, 3),
                "retries": retries,
                "usage": usage,
            }
        )

    def brief(self) -> str:
        return (
            f"调用 {self.calls} 次 | prompt {self.prompt_tokens} + completion {self.completion_tokens} "
            f"= {self.total_tokens} tokens | 重试 {self.retries} 次 | 耗时 {self.elapsed_seconds:.1f}s"
        )


class LLMClient:
    """OpenAI 兼容的 chat completions 客户端。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
        max_retries: int | None = None,
        token_budget: int | None = None,
        usage: Usage | None = None,
    ) -> None:
        self.api_key = api_key or LLMConfig.api_key
        self.base_url = (base_url or LLMConfig.base_url).rstrip("/")
        self.model = model or LLMConfig.model
        self.temperature = LLMConfig.temperature if temperature is None else temperature
        self.timeout = timeout or LLMConfig.timeout
        self.max_retries = max_retries or LLMConfig.max_retries
        self.token_budget = token_budget
        self.usage = usage if usage is not None else Usage()

        if not self.api_key:
            raise LLMError(
                "缺少 LLM_API_KEY。请把 .env.example 复制为 .env 并填入你的 key，"
                "或设置同名环境变量。"
            )

    # ------------------------------------------------------------------ #
    # 核心调用
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        tag: str = "",
    ) -> str:
        """发一次对话请求，返回 assistant 的文本内容。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            start = time.time()
            try:
                resp = self._post("/chat/completions", payload)
                elapsed = time.time() - start
                usage = resp.get("usage") or {}
                self.usage.add(usage, elapsed, attempt, tag)

                if self.token_budget and self.usage.total_tokens > self.token_budget:
                    raise BudgetExceeded(
                        f"token 预算超限: 已用 {self.usage.total_tokens} > 上限 {self.token_budget}"
                    )

                choices = resp.get("choices") or []
                if not choices:
                    raise LLMError(f"响应缺少 choices: {json.dumps(resp)[:400]}")
                content = (choices[0].get("message") or {}).get("content")
                if content is None:
                    raise LLMError("响应缺少 message.content")
                return content

            except BudgetExceeded:
                raise
            except LLMError as exc:  # 业务层错误：不重试
                raise
            except Exception as exc:  # 网络/HTTP 错误：退避重试
                last_err = exc
                if attempt < self.max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning("LLM 调用失败（第 %d 次），%.1fs 后重试: %s", attempt + 1, wait, exc)
                    time.sleep(wait)
        raise LLMError(f"LLM 调用在 {self.max_retries} 次尝试后仍失败: {last_err}")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        tag: str = "",
    ) -> dict[str, Any]:
        """要求模型返回 JSON 对象，并做容错解析。"""
        raw = self.chat(messages, temperature=temperature, json_mode=True, tag=tag)
        return parse_json_loose(raw)

    # ------------------------------------------------------------------ #
    # 底层：返回完整响应（供 Agent Provider 使用，需要 tool_calls 等字段）
    # ------------------------------------------------------------------ #
    def post_chat(
        self,
        payload: dict[str, Any],
        *,
        tag: str = "",
        max_retries: int | None = None,
    ) -> dict[str, Any]:
        """发送原始 payload，返回完整响应 dict。

        与 `chat()` 的区别：不做消息构造、不抽取 content，
        只负责"带重试地把请求发出去并返回 JSON"，让上层自行解析。
        Provider 层需要 tool_calls / finish_reason 等完整字段，故用这个。
        """
        retries = self.max_retries if max_retries is None else max_retries
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = self._post("/chat/completions", payload)
                usage = resp.get("usage") or {}
                # 记账在这里做，避免上层重复统计
                self.usage.total_tokens += int(usage.get("total_tokens") or 0)
                self.usage.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.usage.completion_tokens += int(usage.get("completion_tokens") or 0)

                if self.token_budget and self.usage.total_tokens > self.token_budget:
                    raise BudgetExceeded(
                        f"token 预算超限: 已用 {self.usage.total_tokens} > 上限 {self.token_budget}"
                    )
                return resp
            except BudgetExceeded:
                raise
            except LLMError as exc:
                # 4xx 业务错误不重试（_post 已用 LLMError 区分）
                if "请求被拒绝" in str(exc):
                    raise
                last_err = exc
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    logger.warning("LLM 请求失败（第 %d 次），%.1fs 后重试: %s", attempt + 1, wait, exc)
                    time.sleep(wait)
            except Exception as exc:
                last_err = exc
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    logger.warning("LLM 请求异常（第 %d 次），%.1fs 后重试: %s", attempt + 1, wait, exc)
                    time.sleep(wait)
        raise LLMError(f"请求在 {retries} 次尝试后仍失败: {last_err}")

    # ------------------------------------------------------------------ #
    # HTTP 层
    # ------------------------------------------------------------------ #
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            # 4xx（除 429）属于请求本身有问题，重试没意义
            if 400 <= exc.code < 500 and exc.code != 429:
                raise LLMError(f"HTTP {exc.code} 请求被拒绝: {detail}") from exc
            raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"网络错误: {exc.reason}") from exc

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"响应不是合法 JSON: {raw[:400]}") from exc


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_loose(text: str) -> dict[str, Any]:
    """尽量从模型输出里抠出 JSON 对象。

    处理三种常见脏输出：纯 JSON、被 ``` 包裹、前后夹带解释文字。
    """
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _JSON_BLOCK.search(text)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise LLMError(f"无法从模型输出解析 JSON: {text[:300]}")
