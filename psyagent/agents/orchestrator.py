"""
多 Agent 编排器：并行执行、论坛辩论、报告整合。

支持的配置（消融实验用）
----------------------
    single              单 Agent（拥有全部 8 个工具）—— "多花几倍钱问同一个模型"的对照组
    multi              多个专业角色并行（工具子集错开，无交互）
    multi_critic       multi + Critic 质疑环节
    multi_debate       multi + Critic + 主持人辩论一轮（多轮反思）
    full               multi_critic + 报告整合（完整系统）

并发
----
多个角色**并行执行**（ThreadPoolExecutor）。已实测 4 并发请求稳定，
延迟从 N×t 降到 ≈ t，这对消融实验（要跑几十次）很关键。
注意：`registry.call_counts` 是共享的，评测统计请用各自 trace 里的数据。
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .core import Agent, AgentResult, Role, build_forum_host_role, build_report_role, build_roles
from .graph import LANGGRAPH_AVAILABLE
from .providers import LLMProvider
from .trace import TraceRecorder


# ====================================================================== #
# 配置定义
# ====================================================================== #
CONFIGS: dict[str, dict[str, Any]] = {
    "single": {
        "label": "单 Agent（全工具）",
        "roles": ["__single__"],
        "critic": False,
        "debate_rounds": 0,
        "report": False,
        "desc": "一个 Agent 拥有全部工具，无角色分工 —— 多智能体的对照组",
    },
    "multi": {
        "label": "多 Agent（角色分工）",
        "roles": ["collector", "measurer", "attributor", "temporal", "geographer"],
        "critic": False,
        "debate_rounds": 0,
        "report": False,
        "desc": "五个专业角色并行，工具子集错开，但互不交互",
    },
    "multi_critic": {
        "label": "多 Agent + Critic",
        "roles": ["collector", "measurer", "attributor", "temporal", "geographer"],
        "critic": True,
        "debate_rounds": 0,
        "report": False,
        "desc": "在 multi 基础上加入专职质疑角色，输出置信度",
    },
    "multi_debate": {
        "label": "多 Agent + Critic + 辩论",
        "roles": ["collector", "measurer", "attributor", "temporal", "geographer"],
        "critic": True,
        "debate_rounds": 1,
        "report": False,
        "desc": "主持人识别分歧并生成追问，相关角色进行第二轮回应",
    },
    "full": {
        "label": "完整系统（含报告）",
        "roles": ["collector", "measurer", "attributor", "temporal", "geographer"],
        "critic": True,
        "debate_rounds": 1,
        "report": True,
        "desc": "在 multi_debate 基础上加入报告整合环节，产出可交付简报",
    },
}


# 单 Agent 对照组：拥有全部工具，提示词要求它自己完成全部分析
def build_single_role() -> Role:
    return Role(
        name="solo",
        title="舆情分析师（独立完成）",
        mission=(
            "独立完成对一个社会事件的完整舆情分析："
            "摸清规模与热度、判断情感态势、定位驱动因素、判断演化阶段、看地域扩散，"
            "最后给出综合结论。你拥有全部可用工具。"
        ),
        focus="你需要自己规划分析路径，不要遗漏任何一个维度。",
        tools=[
            "get_dataset_overview", "search_events", "get_event_profile",
            "compare_events", "analyze_temporal", "analyze_geography",
            "get_distribution", "rank_events_by_fact", "get_label_reference",
        ],
        output_hint=(
            "用中文输出结构化分析：\n"
            "1. 事件基本盘\n2. 情感态势判断（含置信度）\n3. 驱动因素\n"
            "4. 演化阶段\n5. 地域扩散\n6. 综合结论与数据局限"
        ),
        max_steps=12,
    )


# ====================================================================== #
# 运行结果
# ====================================================================== #
@dataclass
class OrchestrationResult:
    config: str
    objective: str
    role_results: dict[str, AgentResult] = field(default_factory=dict)
    critic_result: AgentResult | None = None
    debate: dict[str, Any] = field(default_factory=dict)
    final_answer: str = ""
    total_tokens: int = 0
    total_tool_calls: int = 0
    elapsed_seconds: float = 0.0
    primary_trace: str = ""
    extras: dict[str, Any] = field(default_factory=dict)
    phase_results: dict[str, AgentResult] = field(default_factory=dict)

    def brief(self) -> str:
        return (
            f"[{self.config}] {len(self.role_results)} 角色 + "
            f"{'critic ' if self.critic_result else ''}"
            f"{'debate ' if self.debate else ''}"
            f"{'report ' if self.final_answer else ''}| "
            f"{self.total_tool_calls} 工具 / {self.total_tokens} tokens / "
            f"{self.elapsed_seconds:.1f}s"
        )


# ====================================================================== #
# 编排器
# ====================================================================== #
class Orchestrator:
    def __init__(
        self,
        provider: LLMProvider,
        registry,
        view,
        max_workers: int = 5,
        verbose: bool = True,
        persist_full_results: bool = True,
        max_role_tokens: int | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.view = view
        self.max_workers = max_workers
        self.verbose = verbose
        self.persist = persist_full_results
        self.max_role_tokens = max_role_tokens
        self.all_roles = build_roles()
        self.all_roles["__single__"] = build_single_role()

    # ---------------- 单个角色 ---------------- #
    def _run_role(
        self,
        role: Role,
        objective: str,
        extra_context: str = "",
        extras: dict[str, Any] | None = None,
    ) -> AgentResult:
        obj = objective
        if extra_context:
            obj = f"{objective}\n\n{extra_context}"
        agent = Agent(
            role, self.provider, self.registry, self.view,
            verbose=self.verbose, persist_full_results=self.persist,
            max_total_tokens=self.max_role_tokens,
        )
        return agent.run(obj, extras=extras)

    def _run_no_tool_role(self, role: Role, prompt: str, extras: dict[str, Any] | None = None) -> AgentResult:
        """跑一个无工具角色（主持人 / 报告），只需要一次 LLM 调用。"""
        agent = Agent(
            role, self.provider, self.registry, self.view,
            verbose=self.verbose, persist_full_results=False,
            max_total_tokens=self.max_role_tokens,
        )
        return agent.run(prompt, extras=extras)

    # ---------------- 主编排 ---------------- #
    def run(
        self,
        config: str,
        topic: str,
        n_comments: int = 0,
        extras: dict[str, Any] | None = None,
        question: str = "",
        primary_role: str = "measurer",
        response_format: str = "",
    ) -> OrchestrationResult:
        if config not in CONFIGS:
            raise KeyError(f"未知配置 {config!r}，可选: {list(CONFIGS)}")
        cfg = CONFIGS[config]
        started = time.time()

        objective = (
            f"请分析社会事件「{topic}」的舆情情况。"
            + (f"该事件共有 {n_comments:,} 条评论。" if n_comments else "")
        )

        if question:
            objective = question + "\n\n优先回答本轮具体问题，不要用通用事件分析替代。" + response_format
        result = OrchestrationResult(config=config, objective=objective)
        result.extras.update(extras or {})
        result.extras["phase_errors"] = {}


        # ---- 1. 并行跑各角色 ---- #
        roles = [replace(self.all_roles[r], temperature=0.0, output_hint=response_format or self.all_roles[r].output_hint) if question else self.all_roles[r]
                 for r in cfg["roles"]]
        with cf.ThreadPoolExecutor(max_workers=min(self.max_workers, len(roles))) as ex:
            futures = {
                ex.submit(self._run_role, r, objective, "", {"topic": topic, "config": config}): r.name
                for r in roles
            }
            for fut in cf.as_completed(futures):
                name = futures[fut]
                try:
                    result.role_results[name] = fut.result()
                except Exception as exc:
                    result.extras["phase_errors"][name] = f"{type(exc).__name__}: {exc}"
                    if self.verbose:
                        print(f"  [警告] 角色 {name} 失败: {type(exc).__name__}: {exc}")

        result.role_results = {r.name: result.role_results[r.name] for r in roles
                               if r.name in result.role_results}
        if self.verbose:
            for n, r in result.role_results.items():
                print(f"  {r.brief()}")

        # ---- 2. Critic 质疑 ---- #
        if cfg["critic"]:
            digest = self._digest(result.role_results)
            critic_prompt = (
                f"{objective}\n\n"
                f"以下是其他分析师对同一事件给出的结论，请你逐条审查：\n\n{digest}\n\n"
                "请指出其中的问题（样本量、指标误读、以相关当因果、忽略反证），"
                "并对整体结论给出 0~1 的置信度评分。"
                + ("\n审查后必须明确给出本轮任务的最终答案。" + response_format if question else "")
            )
            try:
                result.critic_result = self._run_role(
                    replace(self.all_roles["critic"], temperature=0.0, output_hint=response_format or self.all_roles["critic"].output_hint) if question else self.all_roles["critic"], critic_prompt,
                    extras={"topic": topic, "config": config, "phase": "critic"},
                )
                if self.verbose:
                    print(f"  {result.critic_result.brief()}")
            except Exception as exc:
                result.extras["phase_errors"]["critic"] = str(exc)
                if self.verbose:
                    print(f"  [警告] Critic 失败: {exc}")

        # ---- 3. 辩论（主持人 + 追问） ---- #
        if cfg["debate_rounds"] > 0 and result.role_results:
            digest = self._digest(result.role_results)
            critic_txt = result.critic_result.answer if result.critic_result else "（无 Critic）"
            host_prompt = (
                f"任务：{objective}\n\n"
                f"【各分析师结论】\n{digest}\n\n"
                f"【Critic 的质疑】\n{self._compact_answer(critic_txt, 2000)}\n\n"
                "请识别实质分歧并生成下一轮追问。"
            )
            try:
                host_res = self._run_no_tool_role(
                    replace(build_forum_host_role(), temperature=0.0) if question else build_forum_host_role(), host_prompt,
                    extras={"topic": topic, "config": config, "phase": "host"},
                )
                result.phase_results["host"] = host_res
                result.debate["host_raw"] = host_res.answer
                result.debate["host"] = self._parse_json_loose(host_res.answer)
                result.debate["host_tokens"] = host_res.total_tokens

                # 追问：只发给被点名的角色，控制成本
                questions = (result.debate["host"] or {}).get("next_round_questions") or []
                if questions:
                    rebuttals: dict[str, str] = {}
                    targets = ([primary_role] if primary_role in result.role_results else [])
                    targets += [n for n in result.role_results if n not in targets]
                    targets = targets[:3]
                    with cf.ThreadPoolExecutor(max_workers=len(targets)) as ex:
                        futs = {}
                        for i, role_name in enumerate(targets):
                            q = questions[i % len(questions)]
                            futs[ex.submit(
                                self._run_role,
                                replace(self.all_roles[role_name], temperature=0.0, output_hint=response_format or self.all_roles[role_name].output_hint) if question else self.all_roles[role_name],
                                f"{objective}\n\n【上一轮分析】{result.role_results[role_name].answer}\n"
                                f"【其他角色结论】{digest}\n【Critic】{critic_txt}\n【主持人追问】{q}\n\n"
                                "请针对这个追问，结合你之前的分析给出回应；若原结论需要修正，请明确说明。",
                                extras={"topic": topic, "config": config, "phase": "rebuttal", "round": 2},
                            )] = role_name
                        for fut in cf.as_completed(futs):
                            nm = futs[fut]
                            try:
                                rr = fut.result()
                                rebuttals[nm] = rr.answer
                                result.phase_results[f"rebuttal:{nm}"] = rr
                            except Exception as exc:
                                result.extras["phase_errors"][f"rebuttal:{nm}"] = str(exc)
                    result.debate["rebuttals"] = rebuttals
                result.debate["n_questions"] = len(questions)
            except Exception as exc:
                result.debate["error"] = f"{type(exc).__name__}: {exc}"
                result.extras["phase_errors"]["debate"] = result.debate["error"]
            if self.verbose and result.debate:
                print(f"  辩论: 争点 {len((result.debate.get('host') or {}).get('disagreements') or [])} 个, "
                      f"追问 {result.debate.get('n_questions', 0)} 条")

        # ---- 4. 报告整合 ---- #
        if cfg["report"]:
            digest = self._digest(result.role_results)
            critic_txt = result.critic_result.answer if result.critic_result else "（无 Critic）"
            debate_txt = json.dumps(result.debate.get("host") or {}, ensure_ascii=False)[:1500]
            report_prompt = (
                f"任务：{objective}\n\n"
                f"【各分析师结论】\n{digest}\n\n"
                f"【Critic 质疑】\n{self._compact_answer(critic_txt, 2000)}\n\n"
                f"【辩论主持人识别的争点】\n{debate_txt}\n\n"
                f"【第二轮修正回应】\n{json.dumps(result.debate.get('rebuttals') or {}, ensure_ascii=False)}\n\n"
                "请整合成一份舆情分析简报。"
                + (response_format if question else "")
            )
            try:
                rep = self._run_no_tool_role(
                    replace(build_report_role(), temperature=0.0, output_hint=response_format or build_report_role().output_hint) if question else build_report_role(), report_prompt,
                    extras={"topic": topic, "config": config, "phase": "report"},
                )
                result.phase_results["reporter"] = rep
                result.final_answer = rep.answer
                result.extras["report_tokens"] = rep.total_tokens
            except Exception as exc:
                result.extras["report_error"] = str(exc)
                result.extras["phase_errors"]["reporter"] = str(exc)

        # Fixed output selection is independent of gold answers and completion order.
        phases = dict(result.role_results)
        if result.critic_result:
            phases["critic"] = result.critic_result
        phases.update(result.phase_results)
        if question:
            if config == "single":
                key = "solo"
            elif cfg["report"]:
                key = "reporter"
            elif cfg["debate_rounds"]:
                key = f"rebuttal:{primary_role}" if f"rebuttal:{primary_role}" in phases else "critic"
            elif cfg["critic"]:
                key = "critic"
            else:
                key = primary_role
            chosen = phases.get(key)
            result.final_answer = chosen.answer if chosen else ""
            result.primary_trace = chosen.trace_path if chosen else ""
            result.extras["selected_phase"] = key
        elif not result.final_answer:
            result.final_answer = self._combine(list(phases.values()))
        result.total_tokens = sum(r.total_tokens for r in phases.values())
        result.total_tool_calls = sum(r.tool_calls for r in phases.values())
        result.elapsed_seconds = round(time.time() - started, 2)
        result.extras["n_roles"] = len(result.role_results)
        result.extras["component_status"] = {n: r.stopped_reason for n, r in phases.items()}
        failures = [n for n, r in phases.items()
                    if r.error or r.stopped_reason != "model_finished" or not r.answer.strip()]
        failures += list(result.extras["phase_errors"])
        if question and not result.primary_trace:
            failures.append("missing_final_answer")
        result.extras["failed_components"] = failures
        return result

    # ---------------- 辅助 ---------------- #
    @staticmethod
    def _compact_answer(answer: str, limit: int = 1200) -> str:
        """Preserve complete submitted answers/predictions; cap only narrative evidence.

        The limit is soft: silently chopping a requested event list or a prediction
        is worse than exceeding a character target. Existing token guards remain.
        """
        try:
            from ..llm import parse_json_loose
            obj = parse_json_loose(answer)
        except Exception:
            return answer.strip()
        core = {k: obj[k] for k in ("answer", "prediction", "limitations") if k in obj}
        if not core:
            return json.dumps(obj, ensure_ascii=False)
        kept = []
        evidence = obj.get("evidence") or []
        if not isinstance(evidence, list):
            evidence = [evidence]
        for item in evidence[:3]:
            candidate = {**core, "evidence": kept + [item]}
            if len(json.dumps(candidate, ensure_ascii=False)) <= limit:
                kept.append(item)
        if kept:
            core["evidence"] = kept
        return json.dumps(core, ensure_ascii=False)

    @staticmethod
    def _digest(role_results: dict[str, AgentResult], limit: int = 1200) -> str:
        return "\n\n".join(f"### {name}\n{Orchestrator._compact_answer(r.answer, limit)}"
                            for name, r in role_results.items())

    @staticmethod
    def _combine(results: list[AgentResult]) -> str:
        parts = []
        for r in results:
            if r.answer.strip():
                parts.append(f"## {r.role}\n{r.answer.strip()}")
        return "\n\n".join(parts)

    @staticmethod
    def _parse_json_loose(text: str) -> dict[str, Any]:
        from ..llm import parse_json_loose

        try:
            return parse_json_loose(text)
        except Exception:
            return {}
