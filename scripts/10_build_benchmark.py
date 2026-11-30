"""脚本：生成评测基准任务集。

    python scripts/10_build_benchmark.py
    python scripts/10_build_benchmark.py --n-estimation 6 --min-comments 200

ground truth 全部由查询聚合表**程序化计算**，因此可随时重新生成且完全可复现。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.benchmark import benchmark_summary, build_benchmark, save_benchmark  # noqa: E402

OK = "[OK]"


def main() -> int:
    ap = argparse.ArgumentParser(description="生成评测基准任务集")
    ap.add_argument("--n-estimation", type=int, default=12, help="估计类任务数量（默认 12）")
    ap.add_argument("--min-comments", type=int, default=100, help="候选事件的最小评论数（默认 100）")
    ap.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    args = ap.parse_args()

    print("=" * 74)
    print("生成评测基准任务集")
    print("=" * 74)

    tasks = build_benchmark(
        n_estimation=args.n_estimation,
        seed=args.seed,
        min_comments=args.min_comments,
    )
    path = save_benchmark(tasks)

    print(benchmark_summary(tasks))
    print(f"\n{OK} 已写入: {path}\n")

    print("任务清单：")
    print("-" * 74)
    for t in tasks:
        tools = "+".join(s.tool for s in t.expected_plan)
        if t.kind == "deterministic":
            print(f"  [{t.kind[:4]}] {t.task_id:24s} [{t.category}] 期望工具: {tools}")
            print(f"          Q: {t.question[:60]}")
        else:
            print(f"  [{t.kind[:4]}] {t.task_id:24s} [{t.tier}] "
                  f"真值={t.true_value:.4f} n={t.meta.get('n_comments')}")
            print(f"          Q: {t.question[:60]}")

    print("\n下一步：")
    print("    python scripts/11_run_ablation.py --smoke     # 先小规模验证（1 个任务）")
    print("    python scripts/11_run_ablation.py             # 完整消融实验")
    return 0


if __name__ == "__main__":
    sys.exit(main())
