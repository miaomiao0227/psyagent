"""脚本：用真实 LLM 跑多智能体舆情分析（A 方案原生 ReAct）。

    python scripts/08_run_agent.py --topic "毒贩竟然用火龙果藏毒"
    python scripts/08_run_agent.py --topic "..." --roles collector measurer critic
    python scripts/08_run_agent.py --topic "..." --engine langgraph     # B 方案
    python scripts/08_run_agent.py --topic "..." --dry-run              # 不花钱，只看编排

这是"从工具到智能体"的第一次真实运行：多个角色各自调用工具、
各自给出结论，全过程落盘成可回放的 trace。

成本提示
--------
单角色约 4~8 轮 LLM 调用。按 DeepSeek-chat 价格，一个角色约 ¥0.01~0.03。
默认跑 3 个角色（采集/测度/质疑）≈ ¥0.05。用 --roles 精确控制。
"""

from __future__ import annotations

import argparse
import difflib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.agents import Agent, FakeProvider, NativeToolProvider, build_roles  # noqa: E402
from psyagent.config import LLMConfig  # noqa: E402
from psyagent.data import BenchmarkView, MeasurementView  # noqa: E402
from psyagent.tools import registry  # noqa: E402

OK, FAIL = "[OK]", "[XX]"

# 默认只跑三个角色：一个摸情况、一个做判断、一个挑刺。
# 这样既有信息量又不至于一次烧太多钱。
DEFAULT_ROLES = ["collector", "measurer", "critic"]


def print_header(text: str) -> None:
    print(f"\n{'=' * 74}\n{text}\n{'=' * 74}")


def main() -> int:
    ap = argparse.ArgumentParser(description="多智能体舆情分析")
    ap.add_argument("--topic", required=True, help="要分析的事件名（话题）")
    ap.add_argument("--roles", nargs="*", default=DEFAULT_ROLES, help="参与分析的角色")
    ap.add_argument("--engine", choices=["native", "langgraph"], default="native",
                    help="native=原生 ReAct（A），langgraph=LangGraph（B）")
    ap.add_argument("--dry-run", action="store_true",
                    help="用假模型跑一遍编排，不消耗 token，只看流程是否通畅")
    ap.add_argument("--budget", type=int, default=120000, help="本次运行的 token 上限")
    ap.add_argument("--quiet", action="store_true", help="不打印每步过程")
    args = ap.parse_args()

    if args.budget <= 0:
        ap.error("--budget 必须是正整数")
    if not args.roles:
        ap.error("--roles 至少需要一个角色")
    if len(set(args.roles)) != len(args.roles):
        ap.error("--roles 不允许重复角色")
    all_roles = build_roles()

    # ---------------- 参数校验 ---------------- #
    unknown = [r for r in args.roles if r not in all_roles]
    if unknown:
        print(f"{FAIL} 未知角色: {unknown}")
        print(f"     可选: {list(all_roles)}")
        return 2

    # 数据层本身已延迟导入 pandas；读取真实数据仍需要该依赖。
    try:
        view = MeasurementView()
    except ImportError as exc:
        print(f"{FAIL} [依赖错误] {exc}")
        print(f'     请使用当前解释器安装: & "{sys.executable}" -m pip install -r "{Path(__file__).resolve().parent.parent / "requirements.txt"}"')
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"{FAIL} [数据错误] {type(exc).__name__}: {exc}")
        return 2

    if args.engine == "langgraph":
        from psyagent.agents.graph import LANGGRAPH_AVAILABLE, GraphConfig, LangGraphRunner
        if not LANGGRAPH_AVAILABLE:
            print(f"{FAIL} [依赖错误] LangGraph 未安装；请安装 langgraph 或使用 --engine native")
            return 1

    topic = args.topic
    if not view.has_topic(topic):
        print(f"{FAIL} [数据错误] 数据集中找不到事件: {topic!r}")
        # 给出相近的候选项，避免用户反复试
        hits = difflib.get_close_matches(topic, view.topics(), n=10, cutoff=0.2) or view.topics()[:10]
        if hits:
            print("     可能你想找的是:")
            for h in hits:
                print(f"       - {h}")
        else:
            print("     可用 search_events 工具按关键词检索。")
        return 2

    print_header("多智能体舆情分析")
    print(f"目标事件 : {topic}")
    print(f"参与角色 : {args.roles}")
    print(f"编排引擎 : {args.engine}")

    # 评测视图仍独立保留，真值永不传入 Agent；缺少标签不阻断事实分析。
    truth = None
    try:
        value = BenchmarkView().label(topic, "neg_ratio")
        if math.isfinite(value):
            truth = value
    except (KeyError, ValueError, TypeError) as exc:
        print(f"[警告] [数据错误] 评测标签不可用: {exc}")
    n_comments = view.get_event(topic).n_comments
    print(f"事件规模 : {n_comments:,} 条评论")
    if truth is not None:
        print(f"（评测真值 neg_ratio={truth:.4f} —— Agent 看不到这个数，最后用来对照）")
    print(f"全角色 token 预算: {args.budget:,}（按响应 usage 记账，单次响应可能越界）")

    # ---------------- Provider ---------------- #
    if args.dry_run:
        print(f"\n{OK} dry-run 模式：使用假模型，不消耗 token")
        provider = None  # 每个角色单独创建 FakeProvider，避免复用已耗尽的脚本。
    else:
        if not LLMConfig.is_ready():
            print(f"\n{FAIL} [LLM 配置错误] 未配置 LLM_API_KEY，无法真实运行。")
            print("     请编辑 .env 填入 key，或使用 --dry-run 先验证编排。")
            return 1
        try:
            provider = NativeToolProvider()
        except Exception as exc:
            print(f"{FAIL} [LLM 配置错误] 初始化 LLM 客户端失败: {exc}")
            return 1
        print(f"\n{OK} LLM: {LLMConfig.describe()}")

    objective = (
        f"请分析社会事件「{topic}」的舆情情况。"
        f"该事件共有 {n_comments:,} 条评论。"
        "请按你的职责完成分析并给出结论。"
    )

    # ---------------- 逐角色运行 ---------------- #
    results = []
    failures = []
    used_tokens = 0
    started = time.time()
    for i, role_name in enumerate(args.roles, 1):
        role = all_roles[role_name]
        print_header(f"[{i}/{len(args.roles)}] 角色: {role_name} —— {role.title}")
        print(f"可用工具: {role.tools}")

        remaining = args.budget - used_tokens
        if remaining <= 0:
            print(f"{FAIL} [预算错误] 全局预算耗尽，跳过 {role_name}")
            failures.append(role_name)
            continue
        role_provider = provider
        if args.dry_run:
            plan = [("get_event_profile", {"topic": topic})]
            if "get_distribution" in role.tools:
                plan.append(("get_distribution", {"field": "big_v_ratio"}))
            role_provider = FakeProvider(plan=plan, final_answer="【dry-run】编排流程通畅。")
        if args.engine == "langgraph":
            runner = LangGraphRunner(
                role, role_provider, registry, view,
                config=GraphConfig(max_steps=role.max_steps, max_total_tokens=remaining,
                                   verbose=not args.quiet),
            )
        else:
            runner = Agent(role, role_provider, registry, view,
                           max_total_tokens=remaining, verbose=not args.quiet)

        try:
            res = runner.run(objective, extras={"topic": topic})
        except Exception as exc:
            print(f"{FAIL} [代码/运行错误] 角色 {role_name}: {type(exc).__name__}: {exc}")
            failures.append(role_name)
            continue

        results.append((role_name, res))
        used_tokens += res.total_tokens
        completed = res.stopped_reason == "model_finished" and not res.error and bool(res.answer.strip())
        if not completed:
            failures.append(role_name)
        print(f"\n{OK if completed else FAIL} {res.brief()}")
        if res.stopped_reason == "provider_error":
            print(f"     [API/网络/模型错误] {res.error or res.answer}")
        if res.warnings:
            for w in res.warnings:
                print(f"     [警告] {w}")
        print(f"\n--- {role.title} 结论 ---")
        print(res.answer.strip()[:2000] or "（空）")
        print(f"\n    trace: {res.trace_path}")

    # ---------------- 汇总 ---------------- #
    if not results:
        print(f"\n{FAIL} 没有任何角色成功完成")
        return 1

    print_header("运行汇总")
    tot_tokens = sum(r.total_tokens for _, r in results)
    tot_calls = sum(r.tool_calls for _, r in results)
    print(f"{'角色':12s} {'步数':>4s} {'工具':>4s} {'tokens':>9s} {'耗时':>7s}  停止原因")
    print("-" * 74)
    for name, r in results:
        print(f"{name:12s} {r.steps:4d} {r.tool_calls:4d} {r.total_tokens:9d} "
              f"{r.elapsed_seconds:6.1f}s  {r.stopped_reason}")
    print("-" * 74)
    print(f"{'合计':12s} {'':4s} {tot_calls:4d} {tot_tokens:9d} {time.time() - started:6.1f}s")

    print(f"\n{OK} 工具使用分布: {registry.stats()}")
    print(f"{OK} trace 目录: {Path(results[0][1].trace_path).parent}")

    # 若结果是评测模式，对照真值给出偏差（仅演示，正式评测在 benchmark/）
    if not args.dry_run and truth is not None:
        print(
            f"\n【对照】该事件真实 neg_ratio = {truth:.4f}"
            f"（均值 0.186，{'显著偏高' if truth > 0.28 else '处于常规水平' if truth > 0.10 else '显著偏低'}）"
        )
        print("     正式评测会把各角色结论与真值做自动化比对（benchmark 模块，待开发）。")
    print(f"完成角色: {len(args.roles) - len(failures)}/{len(args.roles)}；失败或未完成: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
