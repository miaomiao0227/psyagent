"""脚本：用最新的评测逻辑重新打分已有的运行记录（零成本）。

    python scripts/12_rescore_runs.py

用途
----
评测器的抽取/判定逻辑会随调试演进（例如把"关键词窗口内第一个数值"
改成"紧跟『消极评论占比』短语之后的数值"）。重跑 API 花钱又慢，
但**已保存的答案可以离线重算**——只要 trace 还在。

本脚本读取 runs/benchmark/ablation_runs.jsonl，
用当前 evaluator 重新评分，并输出按配置聚合的对比表。
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.agents.trace import load_trace  # noqa: E402
from psyagent.benchmark import load_benchmark  # noqa: E402
from psyagent.benchmark.evaluator import aggregate, format_comparison, score_run  # noqa: E402
from psyagent.config import RunConfig  # noqa: E402

OK, WARN = "[OK]", "[!!]"


def full_answer_from_trace(trace_path: str) -> str:
    """从 trace 里取完整答案（ablation_runs.jsonl 里的答案被截断到 3000 字）。"""
    p = Path(trace_path)
    if not p.is_file():
        return ""
    tr = load_trace(p)
    return (tr.get("summary") or {}).get("final_answer") or ""


def main() -> int:
    runs_path = RunConfig.runs_dir / "benchmark" / "ablation_runs.jsonl"
    if not runs_path.is_file():
        print(f"{WARN} 没有已有运行记录: {runs_path}")
        print("     先跑: python scripts/11_run_ablation.py --quick")
        return 1

    recs = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = {t["task_id"]: t for t in load_benchmark()}

    print("=" * 78)
    print("离线重评分（零成本）")
    print("=" * 78)
    print(f"运行记录: {len(recs)} 条\n")

    by_config: dict[str, list] = defaultdict(list)
    improved = 0
    for r in recs:
        task = tasks.get(r["task_id"])
        if not task:
            continue
        trace = r.get("primary_trace") or ""
        answer = full_answer_from_trace(trace) or r.get("final_answer", "")
        if not answer:
            continue

        # 用内存里的完整答案重新评分：写一个临时 trace 太重，
        # 直接复用 score_run 的逻辑分支——这里对估计类调用抽取函数核对
        sc = score_run(task, trace, role=r["config"], config=r["config"])
        old = r["score"]
        if sc.answer_ok != old.get("answer_ok") or sc.numeric_error != old.get("numeric_error"):
            improved += 1
            delta = ""
            if task["kind"] == "estimation":
                ov = old.get("numeric_error")
                nv = sc.numeric_error
                delta = f"  err {('—' if ov is None else f'{ov:.4f}')} -> {('—' if nv is None else f'{nv:.4f}')}"
            print(
                f"  {r['config']:14s} {r['task_id']:20s} "
                f"answer {old.get('answer_ok')} -> {sc.answer_ok}"
                f"  tier {(old.get('tier_predicted') or '-')} -> {sc.tier_predicted}{delta}"
            )
        # 成本字段保留原始编排口径
        sc.total_tokens = old.get("total_tokens", sc.total_tokens)
        sc.tool_calls = old.get("tool_calls", sc.tool_calls)
        sc.elapsed_seconds = old.get("elapsed_seconds", sc.elapsed_seconds)
        by_config[r["config"]].append(sc)

    if improved == 0:
        print("  （所有记录评分未变化，说明评测器逻辑与已存结果一致）")

    scores = [aggregate(cfg, lst) for cfg, lst in sorted(by_config.items())]
    print("\n" + "=" * 78)
    print("重评分后的对比（基于已存的原始答案，未产生任何 API 调用）")
    print("=" * 78)
    print(format_comparison(scores))

    out = RunConfig.runs_dir / "benchmark" / "rescore_report.md"
    out.write_text(
        "# 离线重评分报告\n\n"
        "基于 `ablation_runs.jsonl` 中已保存的原始答案，用当前评测逻辑重新打分，"
        "未产生任何 API 调用。\n\n" + format_comparison(scores) + "\n",
        encoding="utf-8",
    )
    print(f"\n{OK} 报告: {out}")

    # 提示下一步
    done = set(by_config.keys())
    print(f"\n已评测配置: {sorted(done)}")
    print("如需补跑缺失配置，用：")
    print("    python scripts/11_run_ablation.py --configs multi_critic full --tasks " +
          " ".join(sorted({r['task_id'] for r in recs})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
