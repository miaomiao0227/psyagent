"""
原生 ReAct 编排循环（A 方案）与角色定义。

为什么手写而不直接用 LangGraph
----------------------------
招聘 JD 里 LangGraph 是加分项，但"会调框架"和"懂循环"是两回事。
手写一遍能讲清楚每一个工程决策：

    · 消息如何累积（多轮上下文的增长与截断）
    · 工具调用失败如何回灌给模型让它自救
    · 如何防止无限循环（步数 + 重复调用 + token 预算三重护栏）
    · 终止条件如何判定（模型自然停止 vs 触及上限 vs 预算耗尽）
    · 每一步如何落盘成可回放的 trace

B 方案（LangGraph）作为适配层放在 graph.py，复用同一套
Role / ToolRegistry / TraceRecorder，只替换编排引擎。

角色设计原则（对标 BettaFish 的 ForumEngine）
------------------------------------------
**每个角色拿到不同的工具子集与不同的视角**，否则多个 Agent 会
调相同的工具、说相同的话，多智能体退化成"多花几倍钱问同一个模型"。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .providers import LLMProvider, ProviderError, ProviderResponse
from .trace import StepRecord, TraceRecorder


# ====================================================================== #
# 角色定义
# ====================================================================== #
@dataclass
class Role:
    """一个 Agent 角色：身份 + 可用工具 + 思维模式。"""

    name: str
    title: str
    mission: str
    tools: list[str] = field(default_factory=list)
    focus: str = ""
    output_hint: str = ""
    max_steps: int = 8
    temperature: float = 0.0

    def system_prompt(self, tool_catalog: str, data_note: str = "") -> str:
        parts = [
            f"你是一名{self.title}，代号「{self.name}」。",
            f"\n【你的任务】\n{self.mission}",
        ]
        if self.focus:
            parts.append(f"\n【你的视角】\n{self.focus}")
        parts.append(
            "\n【工作方式】\n"
            + ("你必须通过调用工具来获取事实，**不允许凭记忆或想象编造数据**。\n" if self.tools else "你只能基于已提供的材料整合，不能调用工具或凭记忆补造事实。\n")
            +
            "每一轮你可以调用一个或多个工具；当你认为证据充分时，"
            "直接输出最终结论（不再调用工具）。\n"
            "如果某次工具调用返回了错误，请先判断是参数问题还是该数据确实不存在，"
            "然后修正参数重试，或换一个工具。"
            "如果必要工具不在权限内，说明限制并收敛，不要猜测事件名或反复尝试无关工具。"
        )
        parts.append(f"\n【可用工具】\n{tool_catalog}")
        if data_note:
            parts.append(f"\n【数据说明】\n{data_note}")
        parts.append(
            "\n【输出要求】\n"
            + (
                self.output_hint
                or "最终结论用中文，结构化表述：先说结论，再列支撑证据（引用具体数值）。"
            )
            + "\n观测事实数值必须来自工具或已提供证据。任务要求预测时允许给出明确标注的估计值，说明依据和不确定性，不得把估计说成观测真值。"
        )
        return "\n".join(parts)


# 数据说明：告诉模型"你有什么、没有什么"，减少无效探索
DEFAULT_DATA_NOTE = (
    "数据集覆盖 3027 个社会事件（微博话题），共 425 万条评论。"
    "每个事件的可观测事实包括：规模热度（评论数、点赞分布）、互动结构（高赞占比、涉及微博数）、"
    "用户构成（粉丝数分布、大V参与度）、时间形态（跨度、活跃天数、峰值占比）、地域广度（覆盖省份数）。"
    "\n分析与预警目标包括：消极评论占比、情感极化度、情绪强度、升级速率。"
    "\n**这些目标值不会直接提供给你，需要你基于可观测事实推理。**"
)


# ====================================================================== #
# Agent 运行结果
# ====================================================================== #
@dataclass
class AgentResult:
    role: str
    answer: str
    steps: int
    tool_calls: int
    total_tokens: int
    elapsed_seconds: float
    stopped_reason: str
    trace_path: str = ""
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    def brief(self) -> str:
        return (
            f"{self.role}: {self.steps} 步 / {self.tool_calls} 次工具 / "
            f"{self.total_tokens} tokens / {self.elapsed_seconds}s [{self.stopped_reason}]"
        )


# ====================================================================== #
# Agent
# ====================================================================== #
class Agent:
    """一个具备工具调用能力的 ReAct Agent。"""

    def __init__(
        self,
        role: Role,
        provider: LLMProvider,
        registry,
        view,
        max_total_tokens: int | None = None,
        verbose: bool = True,
        persist_full_results: bool = True,
    ) -> None:
        self.role = role
        self.provider = provider
        self.registry = registry
        self.view = view
        from ..config import RunConfig

        self.max_total_tokens = max_total_tokens or RunConfig.max_tokens_per_run
        self.verbose = verbose
        # 是否把工具完整返回落盘。评测"结论可溯源"时需要，故默认开启。
        self.persist_full_results = persist_full_results

    # ---------------- 主循环 ---------------- #
    def run(self, objective: str, extras: dict[str, Any] | None = None) -> AgentResult:
        tools_schema = self.registry.openai_schemas(only=self.role.tools)
        tool_catalog = self.registry.catalog_text(only=self.role.tools)

        system = self.role.system_prompt(tool_catalog, DEFAULT_DATA_NOTE)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": objective},
        ]

        recorder = TraceRecorder(
            role=self.role.name,
            objective=objective,
            model=getattr(self.provider, "model", ""),
            extras={
                "role_title": self.role.title,
                "tools": self.role.tools,
                "max_steps": self.role.max_steps,
                **(extras or {}),
            },
        )

        total_tokens = 0
        stopped = "unknown"
        answer = ""
        warnings: list[str] = []
        started = time.time()
        seen_calls: dict[tuple[str, str], int] = {}
        consecutive_failed_rounds = 0

        for step in range(1, self.role.max_steps + 1):
            # After three wholly unsuccessful tool rounds, request a final limitation statement.
            force_final_reason = ""
            if consecutive_failed_rounds >= 3:
                force_final_reason = "tool_failure_limit"
            elif total_tokens >= self.max_total_tokens * 0.4:
                # Cumulative usage is not the size of the next prompt. Reserve
                # room early for one evidence-based final response, without tools.
                force_final_reason = "budget_reserve"
            force_final = bool(force_final_reason)
            if force_final:
                instruction = ("连续三轮工具未取得事实。" if force_final_reason == "tool_failure_limit"
                               else "已进入最终答复的token预算预留区，不再补充取证。")
                messages.append({"role": "user", "content": instruction + "现在停止工具调用，基于已有证据给出最终结论或明确说明无法完成；不要编造。"})
                if force_final_reason == "budget_reserve":
                    warnings.append("预算提前收敛：累计usage达到40%，预留剩余空间用于最终答复；响应后预算护栏仍生效")
            # ---- 1. 调模型 ---- #
            try:
                resp = self.provider.complete(
                    messages,
                    tools=[] if force_final else tools_schema,
                    temperature=self.role.temperature,
                    tag=f"{self.role.name}:step{step}",
                )
            except ProviderError as exc:
                stopped = "provider_error"
                answer = f"[LLM 调用失败] {exc}"
                rec = recorder.add_step(step, error=str(exc))
                recorder.finish(answer, stopped, error=str(exc))
                return self._result(recorder, answer, step - 1, total_tokens, stopped, warnings, str(exc))

            usage = resp.usage or {}
            total_tokens += int(usage.get("total_tokens") or 0)
            step_rec = recorder.add_step(
                step=step,
                thought=resp.text,
                llm_elapsed_ms=resp.elapsed_ms,
                usage=usage,
                finish_reason=resp.finish_reason,
            )
            if self.verbose and resp.text:
                print(f"  [{self.role.name} 第{step}步] 思考: {resp.text.strip()[:100]}")

            # ---- 2. 预算护栏 ---- #
            if total_tokens > self.max_total_tokens:
                stopped = "token_budget_exceeded"
                warnings.append(f"token 预算耗尽（{total_tokens} > {self.max_total_tokens}）")
                answer = resp.text or "（预算耗尽，未给出结论）"
                break

            # ---- 3. 终止判定：模型不再调用工具 ---- #
            if not resp.tool_calls:
                stopped = "model_finished"
                answer = resp.text
                break

            if force_final:
                stopped = "tool_failure_limit" if force_final_reason == "tool_failure_limit" else "budget_finalization_failed"
                answer = "（收敛阶段仍请求工具，已停止，未形成有效最终结论）"
                warnings.append("停止工具调用并给出最终答复的指令未被遵守")
                break

            # ---- 4. 执行工具 ---- #
            messages.append(LLMProvider.assistant_message(resp.text, resp.tool_calls))
            round_has_success = False
            for tc in resp.tool_calls:
                # 防重复调用：同一工具+同一参数超过 2 次说明模型在原地打转
                key = (tc.name, str(sorted(tc.arguments.items())))
                seen_calls[key] = seen_calls.get(key, 0) + 1
                if seen_calls[key] > 2:
                    payload = {
                        "ok": False,
                        "error": (
                            f"你已用相同参数调用过 {tc.name} 两次。"
                            "请换一个工具，或基于现有信息给出结论。"
                        ),
                    }
                    messages.append(LLMProvider.tool_message(tc.id, payload))
                    recorder.add_tool_call(step_rec, tc.name, tc.arguments, False,
                                           error="重复调用被拦截")
                    if self.verbose:
                        print(f"      重复调用被拦截: {tc.name}")
                    continue

                t0 = time.time()
                result = self.registry.call(tc.name, self.view, tc.arguments, allowed_tools=self.role.tools)
                round_has_success = round_has_success or result.ok
                elapsed_ms = int((time.time() - t0) * 1000)

                payload = result.to_dict()
                messages.append(LLMProvider.tool_message(tc.id, payload))
                recorder.add_tool_call(
                    step_rec, tc.name, tc.arguments, result.ok,
                    result=result.data, error=result.error, elapsed_ms=elapsed_ms,
                    persist_full=self.persist_full_results,
                )
                if self.verbose:
                    if result.ok:
                        keys = list(result.data.keys())[:6] if isinstance(result.data, dict) else ""
                        print(f"      工具 {tc.name} OK ({elapsed_ms}ms) keys={keys}")
                    else:
                        print(f"      工具 {tc.name} 失败: {result.error[:80]}")

            consecutive_failed_rounds = 0 if round_has_success else consecutive_failed_rounds + 1

            # 上下文保护：消息过长时截断最早的几轮工具结果
            messages = self._trim_messages(messages, warnings)
        else:
            stopped = "max_steps_reached"
            answer = "（达到最大步数限制，未给出最终结论）"
            warnings.append(f"步数达上限 {self.role.max_steps}")

        recorder.finish(answer, stopped)
        return self._result(
            recorder, answer, recorder.record.n_steps, total_tokens, stopped, warnings
        )

    # ---------------- 辅助 ---------------- #
    @staticmethod
    def _trim_messages(messages: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
        """上下文增长保护：超过 40 条时，把最早的工具结果压成一行摘要。

        简单但有效——这是真实 Agent 里必须处理的问题：
        每轮工具结果可能几千 token，8 轮下来很容易爆上下文。
        """
        if len(messages) <= 40:
            return messages
        # Keep assistant.tool_calls and every matching tool response together.
        # Cutting at an arbitrary message can leave orphan role=tool messages
        # and cause HTTP 400. A single large exchange may exceed the target.
        cut = len(messages) - 30
        while cut > 2 and messages[cut].get("role") == "tool":
            cut -= 1
        # Defensive handling of already-invalid/orphan prefixes (legacy input).
        while cut < len(messages) and messages[cut].get("role") == "tool":
            cut += 1
        head, tail = messages[:2], messages[cut:]
        dropped = messages[2:cut]
        note = {
            "role": "user",
            "content": (
                f"[系统提示] 为节省上下文，已省略 {len(dropped)} 条较早的工具往返记录。"
                "如果需要，可以重新调用相关工具。"
            ),
        }
        if not any(m.get("content") == note["content"] for m in messages):
            warnings.append(f"上下文截断，省略 {len(dropped)} 条消息")
        return head + [note] + tail

    def _result(
        self,
        recorder: TraceRecorder,
        answer: str,
        steps: int,
        total_tokens: int,
        stopped: str,
        warnings: list[str],
        error: str = "",
    ) -> AgentResult:
        r = recorder.record
        return AgentResult(
            role=self.role.name,
            answer=answer,
            steps=steps,
            tool_calls=r.n_tool_calls,
            total_tokens=total_tokens,
            elapsed_seconds=r.elapsed_seconds,
            stopped_reason=stopped,
            trace_path=str(recorder.path),
            error=error,
            warnings=warnings,
        )


# ====================================================================== #
# 六个角色的定义
# ====================================================================== #
def build_roles() -> dict[str, Role]:
    """返回全部角色。工具子集刻意错开，避免多 Agent 同质化。"""

    return {
        "collector": Role(
            name="collector",
            title="舆情数据采集分析师",
            mission=(
                "摸清目标事件的**基本情况**：讨论规模有多大、在整体事件中处于什么位置、"
                "事件发生在什么时间、持续多久。你只负责把事实摸清楚，不做解释。"
            ),
            focus="你关注『这个事件有多大、多久、覆盖多广』，不关注情绪倾向。",
            tools=["get_dataset_overview", "search_events", "get_event_profile", "get_distribution"],
            output_hint=(
                "用中文输出：\n"
                "1. 事件基本盘（评论量、规模分层、时间跨度）\n"
                "2. 与全体事件的相对位置（引用百分位）\n"
                "3. 数据可信度提示（样本量是否足够）"
            ),
            max_steps=6,
        ),
        "measurer": Role(
            name="measurer",
            title="舆情态势测度分析师",
            mission=(
                "基于可观测事实，推断目标事件的**舆情情感态势**："
                "负面情绪可能处于什么水平、情感是否两极对立。"
                "你没有直接的情绪指标，必须从互动结构、用户构成、传播形态等侧证推断。"
            ),
            focus=(
                "你关注『谁在说、说了什么形态的话』。"
                "特别注意：高赞评论集中度、大V参与度、零赞评论占比、"
                "单条微博的平均讨论深度——这些结构与情绪表达方式有关。"
            ),
            tools=["get_event_profile", "get_distribution", "compare_events", "get_label_reference"],
            output_hint=(
                "用中文输出：\n"
                "1. 情绪态势判断（偏正/中性/偏负）及**置信度**（高/中/低）\n"
                "2. 支撑该判断的 3~5 条具体数值证据（必须引用工具返回的数值与百分位）\n"
                "3. 明确说明哪些推论是间接的、可能不成立"
            ),
            max_steps=8,
        ),
        "attributor": Role(
            name="attributor",
            title="舆情归因分析师",
            mission=(
                "回答『**为什么**这个事件呈现这样的舆情态势』。"
                "通过寻找极端案例、做横向对比，定位最可能的驱动因素。"
            ),
            focus=(
                "你关注『影响机制』。已知在全样本层面，"
                "大V参与度与消极占比呈负相关、与情感极化度呈正相关——"
                "请验证这个模式在目标事件上是否成立，或是否有例外。"
            ),
            # 刻意与 measurer 错开：归因的核心动作是"找极端案例 + 做横向对比"
            tools=["rank_events_by_fact", "get_event_profile", "compare_events", "get_label_reference"],
            output_hint=(
                "用中文输出：\n"
                "1. 最可能的 2~3 个驱动因素（按重要性排序）\n"
                "2. 每个因素的证据链（对比了哪些事件、数值差异多大）\n"
                "3. 反面证据：有没有与该结论矛盾的数据"
            ),
            max_steps=8,
        ),
        "temporal": Role(
            name="temporal",
            title="舆情演化分析师",
            mission=(
                "判断目标事件处于舆情生命周期的**哪个阶段**："
                "仍在上升、已集中爆发、还是进入长尾。"
            ),
            focus=(
                "你关注『时间形态』：峰值出现在第几天、讨论是否集中在少数几天"
                "（爆发型 vs 持续性）、峰值后热度是快速冷却还是延续。"
            ),
            tools=["analyze_temporal", "get_event_profile", "search_events"],
            output_hint=(
                "用中文输出：\n"
                "1. 生命周期阶段判定及依据（引用爆发度、峰值日位置）\n"
                "2. 热度可持续性判断\n"
                "3. 对预警的含义（是否需要持续观察）"
            ),
            max_steps=6,
        ),
        "geographer": Role(
            name="geographer",
            title="舆情空间扩散分析师",
            mission="分析目标事件的**地域扩散形态**：是全国性议题还是局部事件。",
            focus="你关注『谁在关注』的地理分布，以及集中度熵的含义。",
            tools=["analyze_geography", "get_event_profile", "compare_events"],
            output_hint=(
                "用中文输出：\n"
                "1. 扩散形态判定（全国性/区域性/局部性）及依据\n"
                "2. 主要讨论来源省份及占比\n"
                "3. 地域分布对该事件性质的提示"
            ),
            max_steps=5,
        ),
        "critic": Role(
            name="critic",
            title="数据质疑与校验分析师（Critic）",
            mission=(
                "你的职责是**挑战**其他分析师的结论。"
                "找出他们可能犯错的地方：样本量不足、指标被误读、"
                "把相关性当因果、忽略了相反的证据。"
            ),
            focus=(
                "你天生怀疑。请特别检查：\n"
                "· 该事件的评论量是否足够支撑结论（<30 条时标签本身是噪声）\n"
                "· 是否把『传播结构特征』误当成『情绪特征』\n"
                "· 结论是否只基于单一指标而缺乏交叉验证\n"
                "· 是否存在小样本导致的极端值被当成真实信号"
            ),
            tools=["get_event_profile", "search_events", "get_distribution", "rank_events_by_fact",
                   "get_label_reference"],
            output_hint=(
                "用中文输出：\n"
                "1. 逐条列出你发现的问题（标注严重程度：高/中/低）\n"
                "2. 对整体结论给出**置信度评分**（0~1）并说明理由\n"
                "3. 如果结论基本可靠，也要明确说明『未发现重大问题』"
            ),
            max_steps=8,
            temperature=0.2,
        ),
    }


def build_report_role() -> Role:
    """报告撰写角色：无工具，纯整合。"""
    return Role(
        name="reporter",
        title="舆情分析报告撰写专家",
        mission=(
            "把多位分析师（采集、测度、归因、演化、地域、质疑）的结论整合成一份"
            "结构清晰、可直接交付的舆情分析简报。"
        ),
        focus=(
            "你必须忠实于输入材料：不得添加任何材料中没有的数据。"
            "若分析师之间存在分歧，必须在报告中**明确呈现分歧**，而不是取平均值掩盖。"
        ),
        tools=[],
        output_hint=(
            "输出 Markdown 格式的舆情分析简报，包含：\n"
            "## 一、事件概况\n"
            "## 二、舆情态势\n"
            "## 三、成因分析\n"
            "## 四、演化阶段与空间扩散\n"
            "## 五、结论置信度与数据局限\n"
            "## 六、处置建议\n"
            "每节控制在 150 字内，关键结论要带上具体数值。"
        ),
        max_steps=1,
        temperature=0.3,
    )


def build_forum_host_role() -> Role:
    """论坛主持人：读各 Agent 发言，指出争点并生成下一轮议题。"""
    return Role(
        name="host",
        title="多智能体辩论主持人",
        mission=(
            "阅读各位分析师的发言记录，识别他们之间的**实质分歧**，"
            "并生成下一轮需要重点澄清的问题。"
        ),
        focus=(
            "不要复述各方观点。你的价值在于找矛盾：谁和谁在同一个事实上得出相反结论？"
            "谁的结论缺乏证据支撑？哪个问题所有人都回避了？"
        ),
        tools=[],
        output_hint=(
            "用中文输出 JSON：\n"
            '{"agreements": ["共识1", ...], '
            '"disagreements": [{"issue": "争点", "sides": ["A方观点", "B方观点"], "why_it_matters": "为何重要"}], '
            '"unanswered": ["被回避的问题"], '
            '"next_round_questions": ["给某位分析师的具体追问"]}'
        ),
        max_steps=1,
        temperature=0.3,
    )
