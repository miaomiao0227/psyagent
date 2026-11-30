"""生成演示用图表（PNG）与架构图（SVG）。

    python scripts/15_make_charts.py

依赖 matplotlib。若无，脚本会提示安装并跳过。
中文字体显式指向 Windows 的 SimHei，避免默认字体缺字。

产物
----
demo_展示材料/图/*.png     结果图表
demo_展示材料/图/架构图.svg 手绘矢量架构图（无外部依赖）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

DEMO = PROJ / "demo_展示材料"
FIGDIR = DEMO / "图"
RESULT_DIR = PROJ / "runs" / "benchmark" / "ablation_20261016_v2_full"

CFG_LABEL = {
    "single": "单 Agent\n(对照)",
    "multi": "多角色\n协作",
    "multi_critic": "＋Critic",
    "multi_debate": "＋Critic\n＋辩论",
    "full": "完整系统\n(含报告)",
}
ORDER = ["single", "multi", "multi_critic", "multi_debate", "full"]

# 配色：单 Agent 用中性灰突出它是基线，其余用同色系深浅表示复杂度递增
COLOR = {
    "single": "#4C6EF5",
    "multi": "#748FFC",
    "multi_critic": "#9775FA",
    "multi_debate": "#F59F00",
    "full": "#E8590C",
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
        cov = (
            sum(1 for t in est if t.get("numeric_error") is not None) / len(est) if est else 0.0
        )
        rows.append(
            {
                "cfg": c,
                "name": CFG_LABEL[c],
                "det": (s.get("det_answer_rate") or 0) * 100,
                "tier": (s.get("est_tier_rate") or 0) * 100,
                "mae": s.get("est_mae"),
                "cov": cov * 100,
                "answer": (s.get("answer_rate") or 0) * 100,
                "trace": (s.get("traceability") or 0) * 100,
                "tok": s.get("total_tokens", 0),
                "fail": (s.get("failure_rate") or 0) * 100,
                "tools": s.get("avg_tool_calls", 0),
            }
        )
    base = rows[0]["tok"] if rows else 1
    for r in rows:
        r["mult"] = r["tok"] / base
    return rows


# ====================================================================== #
# 架构图：手写 SVG，零依赖，矢量清晰
# ====================================================================== #
ARCH_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 900" width="1240" height="900" font-family="Microsoft YaHei, SimHei, sans-serif">
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#868E96"/>
    </marker>
    <marker id="arrow2" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#E8590C"/>
    </marker>
    <style>
      .t   { font-size: 15px; fill: #212529; }
      .ts  { font-size: 13px; fill: #495057; }
      .tt  { font-size: 17px; font-weight: 700; fill: #212529; }
      .h1  { font-size: 26px; font-weight: 700; fill: #1A1A1A; }
      .h2  { font-size: 16px; font-weight: 700; fill: #343A40; }
      .w   { font-size: 12px; fill: #FFFFFF; font-weight: 700; }
      .lane{ font-size: 14px; fill: #868E96; font-weight: 700; letter-spacing: 2px; }
      .box { fill: #FFFFFF; stroke: #DEE2E6; stroke-width: 1.5; }
      .boxA{ fill: #EDF2FF; stroke: #4C6EF5; stroke-width: 1.5; }
      .boxB{ fill: #FFF4E6; stroke: #F59F00; stroke-width: 1.5; }
      .boxC{ fill: #F3F0FF; stroke: #9775FA; stroke-width: 1.5; }
      .boxD{ fill: #EBFBEE; stroke: #37B24D; stroke-width: 1.5; }
      .boxE{ fill: #E7F5FF; stroke: #1C7ED6; stroke-width: 1.5; }
    </style>
  </defs>

  <rect width="1240" height="900" fill="#FAFAFA"/>
  <text x="40" y="46" class="h1">多智能体社会舆情分析系统 · 架构</text>
  <text x="40" y="72" class="ts">3027 个社会事件 · 426 万条微博评论 · 9 类工具 · 7 个专业角色 · 双编排引擎</text>

  <!-- ================= 第 1 层：数据 ================= -->
  <text x="40" y="118" class="lane">数据层</text>
  <rect x="40" y="130" width="255" height="96" rx="8" class="box"/>
  <text x="56" y="156" class="h2">原始评论分片</text>
  <text x="56" y="180" class="ts">45 个 Excel · 426 万条</text>
  <text x="56" y="200" class="ts">时间 / 属地 / 点赞 / 粉丝</text>

  <rect x="315" y="130" width="255" height="96" rx="8" class="box"/>
  <text x="331" y="156" class="h2">清洗与聚合</text>
  <text x="331" y="180" class="ts">中文单位数值 / 异常时间戳</text>
  <text x="331" y="200" class="ts">标签计算 + 时空特征提取</text>

  <rect x="590" y="130" width="290" height="96" rx="8" class="boxA"/>
  <text x="606" y="156" class="h2">事件级数据集</text>
  <text x="606" y="180" class="ts">3027 事件 × 35 列</text>
  <text x="606" y="200" class="ts">6 舆情标签 + 19 可观测事实</text>

  <rect x="900" y="130" width="300" height="96" rx="8" class="box"/>
  <text x="916" y="156" class="h2">从属时序表</text>
  <text x="916" y="180" class="ts">日序列 44,542 行</text>
  <text x="916" y="200" class="ts">小时 66,553 · 地域 117,928</text>

  <path d="M295,178 L315,178" stroke="#868E96" stroke-width="1.5" marker-end="url(#arrow)"/>
  <path d="M570,178 L590,178" stroke="#868E96" stroke-width="1.5" marker-end="url(#arrow)"/>
  <path d="M880,178 L900,178" stroke="#868E96" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- ================= 第 2 层：隔离 ================= -->
  <text x="40" y="278" class="lane">访问隔离</text>
  <rect x="40" y="290" width="545" height="92" rx="8" class="boxD"/>
  <text x="58" y="316" class="h2">测量视图 MeasurementView</text>
  <text x="58" y="340" class="ts">仅暴露 19 个可观测事实 + 全样本百分位</text>
  <text x="58" y="360" class="ts">9 个标签字段物理不可见 → 供 Agent 使用</text>

  <rect x="615" y="290" width="585" height="92" rx="8" class="boxB"/>
  <text x="633" y="316" class="h2">评测视图 BenchmarkView</text>
  <text x="633" y="340" class="ts">可读全部标签，仅评测脚本可用</text>
  <text x="633" y="360" class="ts">启动即断言：两个字段集不得有交集</text>

  <!-- ================= 第 3 层：工具 ================= -->
  <text x="40" y="438" class="lane">工具层（9 类）</text>
  <rect x="40" y="450" width="290" height="150" rx="8" class="box"/>
  <text x="58" y="476" class="h2">概览类</text>
  <text x="58" y="500" class="ts">get_dataset_overview</text>
  <text x="58" y="520" class="ts">search_events</text>
  <text x="58" y="556" class="h2" transform="translate(0,16)">测度类</text>
  <text x="58" y="580" class="ts">get_event_profile · compare_events</text>
  <text x="58" y="600" class="ts">get_distribution · rank_events_by_fact</text>

  <rect x="350" y="450" width="290" height="150" rx="8" class="box"/>
  <text x="368" y="476" class="h2">演化类（原方案缺失）</text>
  <text x="368" y="500" class="ts">analyze_temporal</text>
  <text x="368" y="520" class="ts">讨论量动力学 / 爆发度 / 峰后衰减</text>
  <text x="368" y="556" class="h2" transform="translate(0,16)">地域类（原方案缺失）</text>
  <text x="368" y="580" class="ts">analyze_geography</text>
  <text x="368" y="600" class="ts">覆盖省份 / 集中度熵 / 前三省占比</text>

  <rect x="660" y="450" width="540" height="150" rx="8" class="boxB"/>
  <text x="678" y="476" class="h2">群体参照系（唯一暴露目标分布的工具）</text>
  <text x="678" y="500" class="ts">get_label_reference → 只给全样本分位数 P25 / P50 / P75</text>
  <text x="678" y="520" class="ts">不含任何单个事件的目标取值，经专项泄漏审查</text>
  <text x="678" y="556" class="ts" fill="#E8590C">设计动机：早期不给标尺时，Agent 诚实地拒绝给出数值估计，</text>
  <text x="678" y="576" class="ts" fill="#E8590C">导致评测把「拒绝」误判为「能力不足」——加入群体先验后 MAE 由 0.2687 降至 0.0437</text>

  <!-- ================= 第 4 层：Agent ================= -->
  <text x="40" y="650" class="lane">智能体层（7 个角色，工具子集互不重叠）</text>

  <rect x="40" y="662" width="152" height="86" rx="8" class="boxC"/>
  <text x="56" y="688" class="h2">采集</text>
  <text x="56" y="710" class="ts">规模与热度</text>
  <text x="56" y="730" class="ts">时间跨度</text>

  <rect x="202" y="662" width="152" height="86" rx="8" class="boxC"/>
  <text x="218" y="688" class="h2">测度</text>
  <text x="218" y="710" class="ts">情感态势</text>
  <text x="218" y="730" class="ts">置信度</text>

  <rect x="364" y="662" width="152" height="86" rx="8" class="boxC"/>
  <text x="380" y="688" class="h2">归因</text>
  <text x="380" y="710" class="ts">极端案例</text>
  <text x="380" y="730" class="ts">横向对比</text>

  <rect x="526" y="662" width="152" height="86" rx="8" class="boxC"/>
  <text x="542" y="688" class="h2">演化</text>
  <text x="542" y="710" class="ts">生命周期</text>
  <text x="542" y="730" class="ts">阶段判定</text>

  <rect x="688" y="662" width="152" height="86" rx="8" class="boxC"/>
  <text x="704" y="688" class="h2">地域</text>
  <text x="704" y="710" class="ts">扩散形态</text>
  <text x="704" y="730" class="ts">全国/局部</text>

  <rect x="850" y="662" width="152" height="86" rx="8" class="boxB"/>
  <text x="866" y="688" class="h2">质疑 Critic</text>
  <text x="866" y="710" class="ts">样本量校验</text>
  <text x="866" y="730" class="ts">指标误读</text>

  <rect x="1012" y="662" width="188" height="86" rx="8" class="boxD"/>
  <text x="1028" y="688" class="h2">报告</text>
  <text x="1028" y="710" class="ts">整合分歧</text>
  <text x="1028" y="730" class="ts">产出简报</text>

  <!-- 辩论回路 -->
  <path d="M850,650 C900,630 1000,630 1050,655" stroke="#E8590C" stroke-width="1.8"
        fill="none" stroke-dasharray="5,4" marker-end="url(#arrow2)"/>
  <text x="880" y="628" class="ts" fill="#E8590C">主持人识别分歧 → 生成追问 → 第二轮回应</text>

  <!-- ================= 第 5 层：编排与护栏 ================= -->
  <text x="40" y="792" class="lane">编排与可靠性</text>
  <rect x="40" y="804" width="368" height="72" rx="8" class="boxE"/>
  <text x="58" y="828" class="h2">双引擎编排</text>
  <text x="58" y="850" class="ts">原生 ReAct 循环（零依赖） / LangGraph 状态图适配 · 角色并行执行</text>

  <rect x="424" y="804" width="368" height="72" rx="8" class="boxE"/>
  <text x="442" y="828" class="h2">三重运行护栏</text>
  <text x="442" y="850" class="ts">步数上限 · 重复调用拦截 · token 预算 · 工具失败回灌</text>

  <rect x="808" y="804" width="392" height="72" rx="8" class="boxD"/>
  <text x="826" y="828" class="h2">评测体系</text>
  <text x="826" y="850" class="ts">20 任务基准 · 六维评分 · 结论可溯源率（幻觉检测）· 五档消融</text>
</svg>
"""


def make_charts() -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        print("[跳过] 未安装 matplotlib，无法生成 PNG 图表。")
        print("       安装: pip install matplotlib")
        return 1

    # 中文字体
    font_path = None
    for cand in ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc",
                 "C:/Windows/Fonts/simsun.ttc"):
        if Path(cand).is_file():
            font_path = cand
            break
    if font_path:
        font_manager.fontManager.addfont(font_path)
        name = font_manager.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.sans-serif"] = [name]
    plt.rcParams["axes.unicode_minus"] = False

    rows = load_rows()
    names = [r["name"].replace("\n", "") for r in rows]
    colors = [COLOR[r["cfg"]] for r in rows]
    x = list(range(len(rows)))

    # ---------- 图 1：成本 vs 正确率（双轴） ---------- #
    fig, ax1 = plt.subplots(figsize=(10, 5.6), dpi=160)
    bars = ax1.bar(x, [r["mult"] for r in rows], color=colors, width=0.55, zorder=3)
    ax1.set_ylabel("成本（token 倍数，单 Agent = 1.00×）", fontsize=12)
    ax1.set_ylim(0, max(r["mult"] for r in rows) * 1.28)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)
    for b, r in zip(bars, rows):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12,
                 f"{r['mult']:.2f}×", ha="center", fontsize=11, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot(x, [r["det"] for r in rows], color="#212529", marker="o",
             markersize=9, linewidth=2.4, zorder=5, label="确定性任务正确率")
    for xi, r in zip(x, rows):
        ax2.annotate(f"{r['det']:.1f}%", (xi, r["det"]), textcoords="offset points",
                     xytext=(0, 12), ha="center", fontsize=10.5, fontweight="bold",
                     color="#212529")
    ax2.set_ylabel("确定性任务正确率（8 题）", fontsize=12)
    ax2.set_ylim(55, 112)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=11)
    ax1.set_title("成本随配置复杂度上升，正确率并未提升", fontsize=15, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(FIGDIR / "图1_成本与正确率权衡.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------- 图 2：五项指标分组柱状 ---------- #
    metrics = [
        ("det", "确定性正确率", "%"),
        ("answer", "综合答案正确率", "%"),
        ("trace", "可溯源率", "%"),
        ("fail", "组件未完成率", "%"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), dpi=160)
    for ax, (key, title, unit) in zip(axes.ravel(), metrics):
        vals = [r[key] for r in rows]
        bars = ax.bar(x, vals, color=colors, width=0.55, zorder=3)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.32 if max(vals) > 0 else 1)
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.03,
                    f"{v:.1f}{unit}", ha="center", fontsize=10, fontweight="bold")
    fig.suptitle("五档配置在四项指标上的对比", fontsize=16, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGDIR / "图2_四项指标对比.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---------- 图 3：估计任务（MAE + 覆盖率） ---------- #
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=160)
    maes = [r["mae"] or 0 for r in rows]
    bars = ax.bar(x, maes, color=colors, width=0.55, zorder=3)
    ax.set_ylabel("估计误差 MAE（越低越好）", fontsize=12)
    ax.set_ylim(0, max(maes) * 1.42)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    for b, r in zip(bars, rows):
        tag = f"{r['mae']:.4f}" if r["mae"] is not None else "—"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(maes) * 0.035,
                tag, ha="center", fontsize=11, fontweight="bold")
        cov = f"覆盖 {r['cov']:.0f}%"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.5,
                cov, ha="center", fontsize=9.5, color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_title("估计任务误差与数值覆盖率", fontsize=15, fontweight="bold", pad=14)
    ax.text(0.5, -0.16, "注意：MAE 仅在能解析出数值预测的题目上计算，"
                        "覆盖率不足时不可直接横向比较",
            transform=ax.transAxes, ha="center", fontsize=10, color="#C92A2A")
    fig.tight_layout()
    fig.savefig(FIGDIR / "图3_估计任务误差.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("[生成] 图1_成本与正确率权衡.png")
    print("[生成] 图2_四项指标对比.png")
    print("[生成] 图3_估计任务误差.png")
    return 0


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)

    # 架构图：SVG 手写，无依赖
    (FIGDIR / "架构图.svg").write_text(ARCH_SVG, encoding="utf-8")
    print("[生成] 架构图.svg")

    rc = make_charts()
    if rc != 0:
        print("\n提示：架构图（SVG）已生成，可直接用浏览器打开；")
        print("      PNG 图表需要 matplotlib，请用有该库的 Python 运行本脚本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
