"""脚本：查看与回放 Agent 决策轨迹（可观测性演示）。

    python scripts/09_view_trace.py                 # 列出最近的 trace
    python scripts/09_view_trace.py --latest        # 回放最近一次
    python scripts/09_view_trace.py --run-id 20261016_205121_critic
    python scripts/09_view_trace.py --stats         # 跨 trace 统计

这是 Agent 可观测性的落地形态：出问题时能回答
"模型当时看到了什么、按什么顺序调了哪些工具、哪一步偏离了预期"。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.agents.trace import list_traces, load_trace  # noqa: E402
from psyagent.config import RunConfig  # noqa: E402


def fmt_ms(ms: int) -> str:
    return f"{ms}ms" if ms < 1000 else f"{ms/1000:.1f}s"


def show_one(path: Path, show_results: bool = False) -> None:
    tr = load_trace(path)
    s = tr["summary"]
    print("=" * 78)
    print(f"运行回放: {s.get('run_id', path.stem)}")
    print("=" * 78)
    print(f"  角色      : {s.get('role')}   模型: {s.get('model')}")
    print(f"  目标      : {str(s.get('objective'))[:100]}")
    print(f"  开始/结束 : {s.get('started_at')} → {s.get('finished_at')}")
    print(f"  结果      : {s.get('n_steps')} 步 / {s.get('n_tool_calls')} 次工具调用 / "
          f"{s.get('total_tokens')} tokens / {s.get('elapsed_seconds')}s")
    print(f"  停止原因  : {s.get('stopped_reason')}")
    usage = s.get("tool_usage") or {}
    if usage:
        print(f"  工具分布  : " + "  ".join(f"{k}×{v}" for k, v in
                                          sorted(usage.items(), key=lambda kv: -kv[1])))
    if s.get("error"):
        print(f"  错误      : {s['error']}")

    print("\n" + "-" * 78)
    print("决策时间线")
    print("-" * 78)
    for step in tr["steps"]:
        n = step.get("step")
        tok = (step.get("prompt_tokens", 0) or 0) + (step.get("completion_tokens", 0) or 0)
        print(f"\n[第 {n} 步]  {fmt_ms(step.get('llm_elapsed_ms', 0))}  {tok} tokens"
              f"  finish={step.get('finish_reason')}")
        thought = (step.get("thought") or "").strip()
        if thought:
            first = thought.splitlines()[0][:150]
            print(f"  思考: {first}")
        for tc in step.get("tool_calls", []):
            args = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
            status = "OK  " if tc.get("ok") else "FAIL"
            print(f"  ├─ [{status}] {tc.get('tool')}({args[:70]})  {fmt_ms(tc.get('elapsed_ms', 0))}")
            if not tc.get("ok"):
                print(f"  │        错误: {tc.get('error', '')[:100]}")
            elif show_results:
                print(f"  │        返回键: {tc.get('result_keys')}")
                print(f"  │        摘要: {tc.get('result_summary', '')[:160]}")

    ans = s.get("final_answer") or ""
    print("\n" + "-" * 78)
    print(f"最终结论（前 600 字）:")
    print("-" * 78)
    print(ans[:600] + ("..." if len(ans) > 600 else ""))


def show_stats() -> None:
    files = list_traces(limit=200)
    if not files:
        print("还没有任何 trace。先运行 scripts/08_run_agent.py")
        return
    roles = Counter()
    tools = Counter()
    stopped = Counter()
    tokens_by_role: dict[str, int] = defaultdict(int)
    total_tokens = 0
    fails = 0
    total_calls = 0

    for f in files:
        tr = load_trace(f)
        s = tr["summary"]
        r = s.get("role", "?")
        roles[r] += 1
        stopped[s.get("stopped_reason", "?")] += 1
        total_tokens += s.get("total_tokens", 0) or 0
        tokens_by_role[r] += s.get("total_tokens", 0) or 0
        for k, v in (s.get("tool_usage") or {}).items():
            tools[k] += v
            total_calls += v
        for step in tr["steps"]:
            for tc in step.get("tool_calls", []):
                if not tc.get("ok"):
                    fails += 1

    print("=" * 78)
    print(f"跨 trace 统计（最近 {len(files)} 次运行）")
    print("=" * 78)
    print(f"  总 token     : {total_tokens:,}")
    print(f"  工具调用总数 : {total_calls}（其中失败 {fails} 次，失败率 "
          f"{fails/max(total_calls,1):.1%}）")
    print(f"\n  各角色运行次数与 token 消耗:")
    for r, c in roles.most_common():
        print(f"    {r:14s} {c:3d} 次   {tokens_by_role[r]:>9,} tokens")
    print(f"\n  停止原因分布:")
    for k, v in stopped.most_common():
        print(f"    {k:24s} {v}")
    print(f"\n  工具使用排行:")
    for k, v in tools.most_common():
        bar = "#" * min(40, v)
        print(f"    {k:22s} {v:4d}  {bar}")


def main() -> int:
    ap = argparse.ArgumentParser(description="查看 Agent 决策轨迹")
    ap.add_argument("--run-id", help="指定运行 ID")
    ap.add_argument("--latest", action="store_true", help="回放最近一次运行")
    ap.add_argument("--stats", action="store_true", help="跨 trace 统计")
    ap.add_argument("--results", action="store_true", help="显示工具返回内容摘要")
    args = ap.parse_args()

    if args.stats:
        show_stats()
        return 0

    if args.run_id:
        d = RunConfig.runs_dir / "traces"
        matches = list(d.glob(f"*{args.run_id}*.jsonl"))
        if not matches:
            print(f"找不到匹配 {args.run_id!r} 的 trace")
            return 1
        show_one(matches[0], args.results)
        return 0

    files = list_traces(limit=30)
    if not files:
        print("还没有任何 trace。先运行：python scripts/08_run_agent.py --topic \"...\"")
        return 0

    if args.latest:
        show_one(files[0], args.results)
        return 0

    print(f"最近的 {len(files)} 次运行（trace 目录: {RunConfig.runs_dir / 'traces'}）:\n")
    print(f"{'运行 ID':40s} {'角色':12s} {'步':>3s} {'工具':>4s} {'tokens':>8s}  停止原因")
    print("-" * 100)
    for f in files:
        tr = load_trace(f)
        s = tr["summary"]
        print(f"{f.stem:40s} {str(s.get('role'))[:12]:12s} {s.get('n_steps', 0):3d} "
              f"{s.get('n_tool_calls', 0):4d} {s.get('total_tokens', 0):8,d}  "
              f"{s.get('stopped_reason')}")
    print("\n用 --latest 回放最近一次，或 --run-id <ID> 回放指定运行，或 --stats 看统计。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
