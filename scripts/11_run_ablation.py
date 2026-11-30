"""脚本：运行消融实验并生成对比报告。

    python scripts/11_run_ablation.py --smoke          # 冒烟：1 任务 × 2 配置（约 ¥0.05）
    python scripts/11_run_ablation.py --quick          # 快速：4 任务 × 3 配置
    python scripts/11_run_ablation.py                  # 完整：全部任务 × 5 配置
    python scripts/11_run_ablation.py --configs single multi
    python scripts/11_run_ablation.py --tasks est_00_high det_profile

产物
----
runs/benchmark/ablation_scores.json   各配置的五维评分
runs/benchmark/ablation_runs.jsonl    每次运行的原始记录（含最终答案）
runs/benchmark/ablation_report.md     对比报告（可直接用作简历/论文素材）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.agents.orchestrator import CONFIGS  # noqa: E402
from psyagent.benchmark import load_benchmark  # noqa: E402
from psyagent.benchmark.evaluator import format_comparison  # noqa: E402
from psyagent.benchmark.runner import run_ablation  # noqa: E402
from psyagent.config import LLMConfig  # noqa: E402

OK, FAIL = "[OK]", "[XX]"

ALL_CONFIGS = list(CONFIGS.keys())
FULL_CONFIG_MIGRATION = ["single", "multi", "multi_critic", "multi_debate", "full"]


def write_report(scores, elapsed: float, configs, n_tasks: int, extra_note: str = "", out_dir: Path | None = None) -> Path:
    from psyagent.config import RunConfig

    L: list[str] = []
    a = L.append
    a("# 多智能体消融实验报告\n")
    a(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}")
    a(f"- 模型：`{LLMConfig.model}`（temperature={LLMConfig.temperature}）")
    a(f"- 任务数：{n_tasks}")
    a(f"- 配置：{configs}")
    a(f"- 总耗时：{elapsed:.1f} 秒")
    if extra_note:
        a(f"- 备注：{extra_note}")
    a("")

    a("## 一、配置说明\n")
    a("| 配置 | 说明 |")
    a("|---|---|")
    for c in configs:
        if c in CONFIGS:
            a(f"| `{c}` | {CONFIGS[c]['label']}：{CONFIGS[c]['desc']} |")
    a("")

    a("## 二、对比结果\n")
    a(format_comparison(scores))
    a("")

    a("仅评价预先指定阶段的最终答案；不按标准答案挑选最佳角色。成本包含全部角色与辩论回应。")
    a("数值可溯源率是启发式数值匹配，不代表语义证据正确率。MAE须结合数值覆盖率解读。")
    a("单轮20任务结果仅作工程验证，不作统计显著性结论；全体标签分布是已提供的先验。")
    a("## 三、指标含义\n")
    a("| 指标 | 定义 |")
    a("|---|---|")
    a("| 工具选择 | 期望的工具是否被调用（宽松匹配，允许多种合理路径） |")
    a("| 参数正确 | 关键参数（field/topic/keyword）是否传对 |")
    a("| 答案正确 | 确定性任务比对内容；估计任务比对分档或数值误差 |")
    a("| 确定性任务 | 极值查询/画像/检索/统计类任务的正答率 |")
    a("| 估计分档 | 把 neg_ratio 分为高/中/低三档，预测档位是否正确 |")
    a("| 估计MAE | 数值估计与真值的平均绝对误差 |")
    a("| **可溯源率** | **答案里的数字能在工具返回中找到的比例 —— 幻觉检测核心指标** |")
    a("| 失败率 | 因报错/预算耗尽/步数超限而异常终止的比例 |")
    a("")

    a("## 四、结论\n")
    if len(scores) >= 2:
        base = scores[0]
        a(f"以 `{base.config}` 为基线：\n")
        a("| 配置 | Δ答案正确 | Δ工具选择 | Δ估计分档 | Δ可溯源率 | token 倍数 |")
        a("|---|---|---|---|---|---|")
        for cs in scores[1:]:
            tok_ratio = cs.total_tokens / max(base.total_tokens, 1)
            a(
                f"| `{cs.config}` | {cs.answer_rate - base.answer_rate:+.1%} | "
                f"{cs.tool_selection_rate - base.tool_selection_rate:+.1%} | "
                f"{cs.est_tier_rate - base.est_tier_rate:+.1%} | "
                f"{'—' if cs.traceability is None or base.traceability is None else f'{cs.traceability - base.traceability:+.1%}'} | "
                f"{tok_ratio:.2f}× |"
            )
        a("")
        best = max(scores, key=lambda c: c.answer_rate)
        cheapest = min(scores, key=lambda c: c.total_tokens)
        a(f"- **答案正确率最高**：`{best.config}`（{best.answer_rate:.1%}）")
        a(f"- **成本最低**：`{cheapest.config}`（{cheapest.total_tokens:,} tokens）")
        a(f"- **性价比**（答案正确率 / token）：")
        a("")
        a("| 配置 | 答案正确率/千token |")
        a("|---|---|")
        for cs in sorted(scores, key=lambda c: -(c.answer_rate / max(c.total_tokens, 1) * 1000)):
            eff = cs.answer_rate / max(cs.total_tokens, 1) * 1000
            a(f"| `{cs.config}` | {eff:.4f} |")
        a("")

    p = Path(scores[0].config and "")  # placeholder to keep type checkers quiet
    from psyagent.config import RunConfig as RC

    out = (out_dir or (RC.runs_dir / "benchmark")) / "ablation_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="多智能体消融实验")
    ap.add_argument("--configs", nargs="*", default=None, help="要对比的配置")
    ap.add_argument("--tasks", nargs="*", default=None, help="只跑指定任务 ID")
    ap.add_argument("--smoke", action="store_true", help="冒烟测试：2 配置 × 1 任务")
    ap.add_argument("--quick", action="store_true", help="快速：3 配置 × 4 任务")
    ap.add_argument("--out-dir", type=Path, default=None, help="独立实验产物目录")
    ap.add_argument("--max-total-tokens", type=int, default=12000000, help="全实验响应后token护栏")
    ap.add_argument("--max-role-tokens", type=int, default=40000, help="单角色token护栏")
    ap.add_argument("--max-workers", type=int, default=5, help="角色并发数")
    args = ap.parse_args()

    if args.max_workers < 1 or args.max_total_tokens < 1 or args.max_role_tokens < 1:
        ap.error("并发数和预算必须大于0")
    if not LLMConfig.is_ready():
        print(f"{FAIL} 未配置 LLM_API_KEY，无法运行消融实验。请先编辑 .env")
        return 1

    tasks = load_benchmark()
    task_ids = [t["task_id"] for t in tasks]

    if args.smoke:
        configs = ["single", "multi_debate"]
        chosen = [task_ids[0], next(t["task_id"] for t in tasks if t["kind"] == "estimation")]
    elif args.quick:
        configs = ["single", "multi", "multi_debate"]
        det = [t for t in tasks if t["kind"] == "deterministic"][:2]
        est = [t for t in tasks if t["kind"] == "estimation"][:2]
        chosen = [t["task_id"] for t in det + est]
    else:
        configs = args.configs or FULL_CONFIG_MIGRATION
        chosen = args.tasks or task_ids

    bad = [c for c in configs if c not in CONFIGS]
    if bad:
        print(f"{FAIL} 未知配置 {bad}，可选: {ALL_CONFIGS}")
        return 2

    est_cfg = sum(
        (len(CONFIGS[c]["roles"]) + (1 if CONFIGS[c]["critic"] else 0)
         + (2 if CONFIGS[c]["debate_rounds"] else 0)
         + (1 if CONFIGS[c]["report"] else 0))
        for c in configs
    )
    print(f"预计约 {est_cfg * len(chosen)} 次 Agent 运行。")
    print("费用依据实际usage和服务商账单；不使用固定每次调用费用估算。")

    started = time.time()
    scores, out_dir = run_ablation(
        configs=configs, task_ids=chosen, max_workers=args.max_workers, out_dir=args.out_dir,
        max_total_tokens=args.max_total_tokens, max_role_tokens=args.max_role_tokens,
    )
    elapsed = time.time() - started

    note = "冒烟测试（样本极小，仅验证流程）" if args.smoke else (
        "快速模式（任务子集）" if args.quick else "完整实验"
    )
    report = write_report(scores, elapsed, configs, len(chosen), note, out_dir=out_dir)

    print("\n" + "=" * 78)
    print("结果对比")
    print("=" * 78)
    print(format_comparison(scores))
    print(f"\n{OK} 报告: {report}")
    print(f"{OK} 明细: {out_dir / 'ablation_runs.jsonl'}")
    print("\n用这个查看某次运行的具体结论：")
    print("    python scripts/09_view_trace.py --latest")
    return 1 if any(s.failure_rate for s in scores) else 0


if __name__ == "__main__":
    sys.exit(main())
