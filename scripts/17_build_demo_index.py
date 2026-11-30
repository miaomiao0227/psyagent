"""重建 HR 演示文件夹的索引与速览页。

在 scripts/15_make_charts.py 生成图表之后运行本脚本，保持索引与实际文件一致。

    python scripts/17_build_demo_index.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
DEMO = PROJ / "demo_展示材料"
RESULT_DIR = PROJ / "runs" / "benchmark" / "ablation_20261016_v2_full"

ORDER = ["single", "multi", "multi_critic", "multi_debate", "full"]
SHORT = {
    "single": "单 Agent（对照）",
    "multi": "多角色协作",
    "multi_critic": "＋Critic",
    "multi_debate": "＋Critic＋辩论",
    "full": "完整系统（含报告）",
}


def load_rows() -> list[dict]:
    scores = json.loads((RESULT_DIR / "ablation_scores.json").read_text(encoding="utf-8"))
    by = {s["config"]: s for s in scores}
    rows = []
    for c in ORDER:
        s = by.get(c)
        if not s:
            continue
        est = [t for t in s.get("per_task", []) if t.get("kind") == "estimation"]
        cov = sum(1 for t in est if t.get("numeric_error") is not None) / len(est) if est else 0
        rows.append(
            {
                "cfg": c, "name": SHORT[c],
                "det": (s.get("det_answer_rate") or 0) * 100,
                "tok": s.get("total_tokens", 0),
                "fail": (s.get("failure_rate") or 0) * 100,
                "trace": (s.get("traceability") or 0) * 100,
                "cov": cov * 100,
            }
        )
    base = rows[0]["tok"] if rows else 1
    for r in rows:
        r["mult"] = r["tok"] / base
    return rows


def main() -> int:
    rows = load_rows()
    files = sorted(
        [p for p in DEMO.rglob("*") if p.is_file()],
        key=lambda p: str(p.relative_to(DEMO)),
    )

    # ---------------- 00_索引说明 ---------------- #
    L: list[str] = []
    a = L.append
    a("# 项目展示材料索引\n")
    a("> 演示用精简集合，只保留最能说明问题的产物。")
    a("> 完整数据与代码在项目的 `runs/` 与 `psyagent/` 目录下。\n")

    a("## 一句话说明\n")
    a("从 426 万条微博评论（3027 个社会事件）构建舆情测度数据集，")
    a("以多智能体协作完成自动化分析，并自建评测基准量化其成本收益边界。\n")

    a("## 建议阅读顺序\n")
    a("| 顺序 | 文件 | 说明 |")
    a("|---|---|---|")
    a("| 1 | `01_项目速览.md` | 30 秒了解全貌 |")
    a("| 2 | `图/架构图.png` | **系统架构总览** |")
    a("| 3 | `图/图1_成本与正确率权衡.png` | 核心权衡结论 |")
    a("| 4 | `02_消融实验对比报告.md` | 五档配置 × 六项指标完整数据 |")
    a("| 5 | `03_结果解读与局限说明.md` | **说明结论边界（建议必读）** |")
    a("| 6 | `图/图2_四项指标对比.png`、`图/图3_估计任务误差.png` | 其余可视化 |")
    a("| 7 | 其余 | 数据工程与评测设计的支撑材料 |")
    a("")

    a("## 核心数字\n")
    a("| 项目 | 数值 |")
    a("|---|---|")
    a("| 原始评论 | 4,257,997 条（45 个分片） |")
    a("| 社会事件 | 3,027 个 |")
    a("| 特征维度 | 35 列（6 舆情标签 + 19 可观测事实） |")
    a("| 时间跨度 | 2017-05 ~ 2024-04 |")
    a("| 样本充足事件 | 95.7%（评论数 ≥ 30） |")
    a("| 工具 / 角色 | 9 类 / 7 个 |")
    a("| 评测任务 | 20 个（标准答案程序化生成） |")
    a("| 消融配置 | 5 档 |")
    a("| 真实模型运行 | 100 次 |")
    a("| 实验消耗 | 11.7M tokens |")
    a("")

    a("## 关键结果\n")
    a("| 配置 | 确定性任务正确率 | 成本倍数 | 可溯源率 | 数值覆盖率 |")
    a("|---|---|---|---|---|")
    for r in rows:
        a(f"| {r['name']} | {r['det']:.1f}% | {r['mult']:.2f}× | "
          f"{r['trace']:.1f}% | {r['cov']:.1f}% |")
    a("")
    a("**在每角色 4 万 token 预算约束下，单 Agent 的确定性任务正确率最高且成本最低。**")
    a("诊断出的原因：预算分配不均（单 Agent 有效预算 4 万 vs 完整系统 20 万）")
    a("与角色-任务匹配缺陷——而非协作机制本身无效。\n")

    a("## 文件清单\n")
    a("| 文件 | 大小 |")
    a("|---|---|")
    for f in files:
        rel = f.relative_to(DEMO).as_posix()
        a(f"| `{rel}` | {f.stat().st_size/1024:.0f} KB |")
    a("")

    a("## 全量数据位置（项目内）\n")
    a("| 数据 | 路径 | 规模 |")
    a("|---|---|---|")
    a("| 事件特征矩阵 | `runs/agg/events_master.csv` | 3,027 × 35 |")
    a("| 日时序 / 小时 / 地域 | `runs/agg/` | 44,542 / 66,553 / 117,928 行 |")
    a("| 决策轨迹 | `runs/traces/` | 630 份可回放轨迹 |")
    a("| 源码 | `psyagent/` | 32 个文件 / 6,783 行 |")
    a("")
    a("> 大表在本文件夹中以预览版呈现（前 200 行），避免演示时打开缓慢。")

    (DEMO / "00_索引说明.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------- 00_项目速览 ---------------- #
    S: list[str] = []
    b = S.append
    b("# 项目速览\n")
    b("## 做什么\n")
    b("从 426 万条微博评论中聚合出 3027 个社会事件的舆情特征，")
    b("构建多智能体系统自动完成事件分析，并建立评测基准量化其成本收益边界。\n")

    b("## 核心数据\n")
    b("| 指标 | 数值 |")
    b("|---|---|")
    b("| 原始评论 | 4,257,997 条 |")
    b("| 社会事件 | 3,027 个 |")
    b("| 特征维度 | 35 列 |")
    b("| 工具 / 角色 | 9 类 / 7 个 |")
    b("| 评测任务 | 20 个 |")
    b("| 消融配置 | 5 档 |")
    b("| 真实模型运行 | 100 次 / 11.7M tokens |")
    b("")

    b("## 关键结论\n")
    b("| 配置 | 确定性任务正确率 | 成本倍数 |")
    b("|---|---|---|")
    for r in rows:
        b(f"| {r['name']} | {r['det']:.1f}% | {r['mult']:.2f}× |")
    b("")
    b("**结论**：在每角色 4 万 token 预算约束下，单 Agent 正确率最高且成本最低；")
    b("诊断为预算分配不均与角色-任务匹配缺陷，而非协作机制本身无效。")
    b("这一负面结论明确了多智能体协作的适用边界。\n")

    b("## 怎么读\n")
    b("1. 本文件（30 秒）")
    b("2. `图/架构图.png`（系统全貌）")
    b("3. `02_消融实验对比报告.md`（完整数据）")
    b("4. `03_结果解读与局限说明.md`（**结论边界，建议必读**）")

    (DEMO / "01_项目速览.md").write_text("\n".join(S), encoding="utf-8")

    print("已重建:")
    print(f"  {DEMO / '00_索引说明.md'}")
    print(f"  {DEMO / '01_项目速览.md'}")
    print()
    print("演示文件夹最终内容:")
    for f in files:
        print(f"  {f.relative_to(DEMO).as_posix():34s} {f.stat().st_size/1024:7.1f} KB")
    total = sum(f.stat().st_size for f in files) / 1024
    print(f"  {'合计':34s} {total:7.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
