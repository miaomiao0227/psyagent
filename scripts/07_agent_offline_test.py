"""脚本：Agent 编排层的离线测试（不消耗任何 token）。

    python scripts/07_agent_offline_test.py

用 FakeProvider 精确构造"调工具 → 拿结果 → 再调 → 给结论"的过程，
验证编排逻辑本身的正确性。这是 Agent 工程里非常重要的一环：
**没有可离线测试的编排层，就不敢改它。**

验证项
------
A. 正常流程：多轮工具调用后正常收敛，trace 完整落盘
B. 三重护栏：步数上限 / 重复调用拦截 / token 预算
C. 工具失败回灌：错误应传给模型而不是崩掉循环
D. 上下文截断保护
E. B 方案（LangGraph）适配层状态检测
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.agents import Agent, FakeProvider, build_roles  # noqa: E402
from psyagent.agents.core import Role  # noqa: E402
from psyagent.agents.graph import describe_engines  # noqa: E402
from psyagent.agents.trace import load_trace  # noqa: E402
from psyagent.data import MeasurementView  # noqa: E402
from psyagent.tools import registry  # noqa: E402

OK, FAIL = "[OK]", "[XX]"
failures: list[str] = []


def section(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def check(cond: bool, msg: str) -> None:
    print(f"{OK if cond else FAIL} {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    view = MeasurementView()
    roles = build_roles()

    # 选一个有真实数据的事件做测试样本
    from psyagent.data import BenchmarkView

    bench = BenchmarkView()
    sample = bench.ranking("neg_ratio", min_comments=300)[0][0]
    print(f"测试事件: {sample}")

    # ---------------- A. 正常流程 ---------------- #
    section("A. 正常流程：多轮工具调用后收敛")
    plan = [
        ("get_dataset_overview", {}),
        ("get_event_profile", {"topic": sample}),
        ("get_distribution", {"field": "big_v_ratio"}),
    ]
    provider = FakeProvider(plan=plan, final_answer="【测试结论】该事件属于中等热度，证据充分。")
    role = Role(
        name="test_role",
        title="测试分析师",
        mission="测试用",
        tools=["get_dataset_overview", "get_event_profile", "get_distribution"],
        max_steps=8,
    )
    agent = Agent(role, provider, registry, view, verbose=True)
    res = agent.run("分析测试事件")

    check(res.stopped_reason == "model_finished", f"正常收敛（stopped_reason={res.stopped_reason}）")
    check(res.tool_calls == 3, f"执行了 3 次工具调用（实际 {res.tool_calls}）")
    check("测试结论" in res.answer, "拿到了最终结论")
    check(res.total_tokens > 0, f"token 被正确累计（{res.total_tokens}）")

    trace = load_trace(Path(res.trace_path))
    check(len(trace["steps"]) == 4, f"trace 记录 4 步（3 轮工具 + 1 轮结论，实际 {len(trace['steps'])}）")
    check(trace["summary"]["n_tool_calls"] == 3, "trace 汇总的工具调用数为 3")
    check(
        trace["summary"]["tool_usage"] == {
            "get_dataset_overview": 1, "get_event_profile": 1, "get_distribution": 1
        },
        "trace 记录了正确的工具使用分布",
    )
    print(f"    trace 文件: {res.trace_path}")

    # ---------------- B. 护栏 ---------------- #
    section("B. 三重护栏")

    # B1 步数上限
    long_plan = [
        ("get_distribution", {"field": f}) for f in
        ["n_comments", "like_sum", "like_mean", "like_median", "like_p90", "like_max"]
    ]
    p1 = FakeProvider(plan=long_plan, final_answer="不该走到这里")
    r1 = Role(name="t1", title="测试", mission="测试", tools=["get_distribution"], max_steps=3)
    res1 = Agent(r1, p1, registry, view, verbose=False).run("测试步数上限")
    check(res1.stopped_reason == "max_steps_reached", f"步数上限触发（{res1.stopped_reason}）")
    check(res1.steps == 3, f"实际执行 3 步（{res1.steps}）")
    check(any("步数" in w for w in res1.warnings), "记录了步数超限警告")

    # B2 重复调用拦截
    p2 = FakeProvider(
        plan=[("get_distribution", {"field": "n_comments"})] * 5,
        final_answer="【重复测试结论】",
    )
    r2 = Role(name="t2", title="测试", mission="测试", tools=["get_distribution"], max_steps=8)
    res2 = Agent(r2, p2, registry, view, verbose=False).run("测试重复调用")
    tr2 = load_trace(Path(res2.trace_path))
    all_calls_2 = [tc for s in tr2["steps"] for tc in s.get("tool_calls", [])]
    blocked = [tc for tc in all_calls_2 if not tc["ok"]]
    check(
        len(all_calls_2) == 5,
        f"5 次调用全部被记录（实际 {len(all_calls_2)}）—— 验证 load_trace 正确嵌回了 tool_calls",
    )
    check(len(blocked) >= 2, f"重复调用被拦截 {len(blocked)} 次")
    check(
        all("重复" in (tc.get("error") or "") for tc in blocked),
        f"拦截原因被记录为重复调用（示例: {blocked[0].get('error') if blocked else 'N/A'}）",
    )

    # B3 token 预算
    p3 = FakeProvider(plan=[("get_dataset_overview", {})] * 5, final_answer="x")
    r3 = Role(name="t3", title="测试", mission="测试", tools=["get_dataset_overview"], max_steps=8)
    res3 = Agent(r3, p3, registry, view, max_total_tokens=150, verbose=False).run("测试预算")
    check(res3.stopped_reason == "token_budget_exceeded",
          f"token 预算触发（{res3.stopped_reason}，用量 {res3.total_tokens}）")

    # ---------------- C. 工具失败回灌 ---------------- #
    section("C. 工具失败回灌（不应崩溃）")
    p4 = FakeProvider(
        plan=[("get_event_profile", {"topic": "这个事件根本不存在"})],
        final_answer="【失败回灌结论】工具报错后我改为直接给结论。",
    )
    r4 = Role(name="t4", title="测试", mission="测试", tools=["get_event_profile"], max_steps=4)
    res4 = Agent(r4, p4, registry, view, verbose=True).run("测试工具失败")
    tr4 = load_trace(Path(res4.trace_path))
    failed = [tc for s in tr4["steps"] for tc in s.get("tool_calls", []) if not tc["ok"]]
    check(len(failed) == 1, "失败的工具调用被记录")
    check("找不到事件" in failed[0]["error"], f"错误信息正确回传（{failed[0]['error'][:40]}）")
    check(res4.stopped_reason == "model_finished", "工具失败后循环仍能正常收敛")
    check("失败回灌结论" in res4.answer, "模型在收到错误后给出了结论")

    # ---------------- D. 上下文截断 ---------------- #
    section("D. 上下文截断保护")
    p5 = FakeProvider(
        plan=[
            ("get_event_profile", {"topic": sample}),
            ("get_distribution", {"field": "n_comments"}),
            ("get_distribution", {"field": "like_sum"}),
            ("get_distribution", {"field": "like_mean"}),
            ("get_distribution", {"field": "like_p90"}),
            ("get_distribution", {"field": "like_max"}),
            ("get_distribution", {"field": "n_weibo"}),
            ("get_distribution", {"field": "big_v_ratio"}),
        ],
        final_answer="【长流程结论】",
    )
    r5 = Role(
        name="t5", title="测试", mission="测试",
        tools=["get_event_profile", "get_distribution"], max_steps=12,
    )
    res5 = Agent(r5, p5, registry, view, verbose=False).run("测试上下文截断")
    check(res5.stopped_reason in ("model_finished", "max_steps_reached"),
          f"长流程正常结束（{res5.stopped_reason}）")
    print(f"    实际步数={res5.steps}，工具调用={res5.tool_calls}，"
          f"截断发生={any('截断' in w for w in res5.warnings)}")

    # 直接对截断函数做单元测试（上面的长流程未必能触发 40 条阈值）
    fake_msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    fake_msgs += [{"role": "tool", "tool_call_id": str(i), "content": "x" * 100} for i in range(60)]
    warns: list[str] = []
    trimmed = Agent._trim_messages(fake_msgs, warns)
    check(len(trimmed) < len(fake_msgs), f"60 条消息被截断到 {len(trimmed)} 条")
    check(trimmed[0]["role"] == "system" and trimmed[1]["role"] == "user",
          "系统提示与用户目标被保留在最前")
    check(any("已省略" in str(m.get("content", "")) for m in trimmed),
          "插入了『已省略较早记录』的提示消息")
    check(any("截断" in w for w in warns), "截断发生被记入 warnings")
    check(Agent._trim_messages(fake_msgs[:10], []) == fake_msgs[:10],
          "未超过阈值时不做任何改动")

    # ---------------- E. B 方案适配层 ---------------- #
    section("E. B 方案（LangGraph）适配层")
    print(describe_engines())
    from psyagent.agents.graph import LANGGRAPH_AVAILABLE, LangGraphRunner

    check(True, f"LangGraph 可用性检测正常（available={LANGGRAPH_AVAILABLE})")
    if LANGGRAPH_AVAILABLE:
        try:
            runner = LangGraphRunner(
                roles["measurer"], FakeProvider(plan=[("get_event_profile", {"topic": sample})]),
                registry, view,
            )
            res6 = runner.run("用 LangGraph 引擎分析")
            check(res6.stopped_reason in ("model_finished", "max_steps_reached"),
                  f"LangGraph 引擎跑通（{res6.stopped_reason}）")
        except Exception as exc:
            check(False, f"LangGraph 引擎执行失败: {type(exc).__name__}: {exc}")
    else:
        print(f"{OK} LangGraph 未安装时模块仍可导入，且给出明确安装提示（符合设计预期）")
        try:
            LangGraphRunner(roles["measurer"], FakeProvider(), registry, view)
            check(False, "未安装时应抛 RuntimeError")
        except RuntimeError as exc:
            check("pip install langgraph" in str(exc), "给出可操作的安装提示")

    # ---------------- F. 角色定义自检 ---------------- #
    section("F. 角色定义自检")
    all_tools = set(registry.names())
    for name, role in roles.items():
        unknown = [t for t in role.tools if t not in all_tools]
        check(not unknown, f"角色 {name} 的工具全部存在（{len(role.tools)} 个）")
    # 工具子集必须错开，否则多 Agent 会同质化
    subsets = {name: set(r.tools) for name, r in roles.items()}
    identical = [
        (a, b) for a in subsets for b in subsets
        if a < b and subsets[a] == subsets[b]
    ]
    check(not identical, f"各角色工具子集不完全相同（{len(subsets)} 个角色，无重复组合）")
    print("\n  各角色工具子集:")
    for name, s in subsets.items():
        print(f"    {name:12s} {sorted(s)}")

    # ---------------- 结果 ---------------- #
    section("结果")
    if failures:
        print(f"{FAIL} {len(failures)} 项未通过:")
        for f in failures:
            print(f"   - {f}")
        return 1
    print(f"{OK} 全部通过（本次测试未消耗任何 API token）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
