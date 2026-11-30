"""
决策轨迹（trace）：Agent 运行过程的可观测性基础。

为什么这是 Agent 工程里最重要的组件之一
------------------------------------
一个"能跑"的 Agent 和一个"可运维"的 Agent，差别就在可观测性：

    · 出错时能不能定位是哪一步、哪个工具、哪个参数的问题？
    · 能不能复盘"模型当时看到了什么才做出这个决定"？
    · 能不能统计工具调用分布、token 成本、时延瓶颈？
    · 能不能把 trace 丢给评测脚本做自动化打分？

本模块把每一步（LLM 调用 / 工具调用 / 失败）都结构化落盘成 JSONL，
既能人读，也能被程序消费。

设计
----
    TraceRecorder   一次运行一个实例，逐步追加记录
    StepRecord      单步记录（LLM 回复 或 工具调用）
落盘格式：JSONL（每行一个 JSON），便于流式写入与增量读取。
"""

from __future__ import annotations

import json
import time
from uuid import uuid4
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class ToolCallRecord:
    """一次工具调用。"""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    error: str = ""
    # 结果只存摘要，避免 trace 文件爆炸；完整结果可另行导出
    result_summary: str = ""
    result_keys: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


@dataclass
class StepRecord:
    """一步：一次 LLM 回复 + 它触发的若干工具调用。"""

    step: int
    thought: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_elapsed_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    error: str = ""
    timestamp: str = ""


@dataclass
class RunRecord:
    """一次完整运行的元信息与汇总。"""

    run_id: str
    role: str
    objective: str
    model: str
    started_at: str
    finished_at: str = ""
    n_steps: int = 0
    n_tool_calls: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    tool_usage: dict[str, int] = field(default_factory=dict)
    final_answer: str = ""
    stopped_reason: str = ""
    error: str = ""
    extras: dict[str, Any] = field(default_factory=dict)
    # 引用的其他运行的完整工具结果文件（合并 trace 用）。
    # 合并 trace 自己不含工具往返，但它的结论来自多个角色，
    # 因此必须保留这些角色的结果文件路径，否则"可溯源率"会被误算为 0。
    source_results: list[str] = field(default_factory=list)


class TraceRecorder:
    """记录一次 Agent 运行的全部步骤。"""

    def __init__(
        self,
        role: str,
        objective: str,
        model: str = "",
        runs_dir: Path | None = None,
        extras: dict[str, Any] | None = None,
    ) -> None:
        from ..config import RunConfig

        self.started = time.time()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{uuid4().hex[:10]}_{role}"
        self.record = RunRecord(
            run_id=self.run_id,
            role=role,
            objective=objective,
            model=model,
            started_at=datetime.now().isoformat(timespec="seconds"),
            extras=extras or {},
        )
        self.steps: list[StepRecord] = []
        self._dir = (runs_dir or RunConfig.runs_dir) / "traces"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / f"{self.run_id}.jsonl"
        # 完整工具结果单独一个文件，供评测器核对溯源
        self._results_dir = (runs_dir or RunConfig.runs_dir) / "tool_results"
        self._results_dir.mkdir(parents=True, exist_ok=True)
        self._results_path = self._results_dir / f"{self.run_id}.jsonl"

    # ---------------- 逐步记录 ---------------- #
    def add_step(
        self,
        step: int,
        thought: str = "",
        llm_elapsed_ms: int = 0,
        usage: dict[str, Any] | None = None,
        finish_reason: str = "",
        error: str = "",
    ) -> StepRecord:
        usage = usage or {}
        rec = StepRecord(
            step=step,
            thought=thought,
            llm_elapsed_ms=llm_elapsed_ms,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=finish_reason,
            error=error,
            timestamp=datetime.now().isoformat(timespec="seconds"),
        )
        self.steps.append(rec)
        self.record.prompt_tokens += rec.prompt_tokens
        self.record.completion_tokens += rec.completion_tokens
        self.record.total_tokens = self.record.prompt_tokens + self.record.completion_tokens
        self._append({"type": "step", **asdict(rec)})
        return rec

    def add_tool_call(
        self,
        step_rec: StepRecord,
        tool: str,
        arguments: dict[str, Any],
        result_ok: bool,
        result: Any = None,
        error: str = "",
        elapsed_ms: int = 0,
        persist_full: bool = False,
    ) -> ToolCallRecord:
        summary = ""
        keys: list[str] = []
        if result_ok and isinstance(result, dict):
            keys = list(result.keys())[:20]
            try:
                summary = json.dumps(result, ensure_ascii=False)[:400]
            except (TypeError, ValueError):
                summary = str(result)[:400]
        elif result is not None:
            summary = str(result)[:400]

        # 完整结果单独落盘：评测"结论可溯源"时需要拿原始数值去核对，
        # 而 trace 里只存摘要（否则文件会大几十倍）。
        if persist_full and result_ok:
            self._persist_result(step_rec.step, tool, result)

        rec = ToolCallRecord(
            tool=tool,
            arguments=arguments,
            ok=result_ok,
            error=error,
            result_summary=summary,
            result_keys=keys,
            elapsed_ms=elapsed_ms,
        )
        step_rec.tool_calls.append(rec)
        self.record.n_tool_calls += 1
        self.record.tool_usage[tool] = self.record.tool_usage.get(tool, 0) + 1
        self._append({"type": "tool_call", "step": step_rec.step, **asdict(rec)})
        return rec

    def _persist_result(self, step: int, tool: str, result: Any) -> None:
        try:
            line = json.dumps(
                {"step": step, "tool": tool, "result": result}, ensure_ascii=False
            )
        except (TypeError, ValueError):
            line = json.dumps({"step": step, "tool": tool, "result": str(result)}, ensure_ascii=False)
        with self._results_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def load_full_results(self) -> list[dict[str, Any]]:
        """读回本次运行的全部完整工具结果（含引用的其他运行）。"""
        out: list[dict[str, Any]] = []

        def _read(p: Path) -> None:
            if not p.is_file():
                return
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        _read(self._results_path)
        for ref in self.record.source_results:
            _read(Path(ref))
        return out

    # ---------------- 收尾 ---------------- #
    def finish(self, final_answer: str, stopped_reason: str, error: str = "") -> RunRecord:
        self.record.finished_at = datetime.now().isoformat(timespec="seconds")
        self.record.n_steps = len(self.steps)
        self.record.elapsed_seconds = round(time.time() - self.started, 2)
        self.record.final_answer = final_answer
        self.record.stopped_reason = stopped_reason
        self.record.error = error
        self._append({"type": "summary", **asdict(self.record)})
        (self._dir / f"{self.run_id}.summary.json").write_text(
            json.dumps(asdict(self.record), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.record

    def add_source_results(self, paths: list[str]) -> None:
        """登记"本 trace 的结论来源于这些运行"（合并 trace 用）。"""
        for p in paths:
            if p and p not in self.record.source_results:
                self.record.source_results.append(p)

    def _append(self, obj: dict[str, Any]) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # ---------------- 便捷视图 ---------------- #
    @property
    def path(self) -> Path:
        return self._path

    def brief(self) -> str:
        r = self.record
        return (
            f"[{r.run_id}] {r.role} | {r.n_steps} 步 | {r.n_tool_calls} 次工具调用 | "
            f"{r.total_tokens} tokens | {r.elapsed_seconds}s | 停止原因={r.stopped_reason}"
        )

    def tool_usage_text(self) -> str:
        if not self.record.tool_usage:
            return "（无工具调用）"
        items = sorted(self.record.tool_usage.items(), key=lambda kv: -kv[1])
        return "  ".join(f"{k}×{v}" for k, v in items)

    def failed_calls(self) -> list[ToolCallRecord]:
        return [tc for s in self.steps for tc in s.tool_calls if not tc.ok]


def load_trace(path: Path) -> dict[str, Any]:
    """读取一个 trace 文件，返回 {"steps": [...], "summary": {...}}。

    注意 JSONL 的存储格式：`step` 与 `tool_call` 是**同一层级的独立行**
    （流式追加时工具调用还不知道属于哪个步骤对象），
    因此这里必须按 `step` 号把工具调用**嵌回**对应的步骤。
    早期版本漏了这一步，导致 `steps[i]["tool_calls"]` 永远是空列表——
    这个 bug 是被 scripts/07_agent_offline_test.py 的护栏断言抓出来的。
    """
    path = Path(path)
    # 支持直接传 summary.json
    if path.suffix == ".json":
        return {"steps": [], "summary": json.loads(path.read_text(encoding="utf-8"))}

    steps: list[dict[str, Any]] = []
    by_step: dict[int, dict[str, Any]] = {}
    tool_calls_by_step: dict[int, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {}

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = obj.get("type")
        if kind == "step":
            rec = {k: v for k, v in obj.items() if k != "type"}
            rec.setdefault("tool_calls", [])
            steps.append(rec)
            by_step[rec.get("step", len(steps))] = rec
        elif kind == "tool_call":
            sn = obj.get("step")
            tool_calls_by_step.setdefault(sn, []).append(
                {k: v for k, v in obj.items() if k not in ("type", "step")}
            )
        elif kind == "summary":
            summary = {k: v for k, v in obj.items() if k != "type"}

    for sn, calls in tool_calls_by_step.items():
        target = by_step.get(sn)
        if target is not None:
            target["tool_calls"] = calls

    return {"steps": steps, "summary": summary}


def list_traces(runs_dir: Path | None = None, limit: int = 20) -> list[Path]:
    from ..config import RunConfig

    d = (runs_dir or RunConfig.runs_dir) / "traces"
    if not d.is_dir():
        return []
    files = sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]
