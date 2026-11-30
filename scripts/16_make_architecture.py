"""生成架构图（PNG，matplotlib 绘制）。

    python scripts/16_make_architecture.py

布局规则
--------
每个区域占 [lane_y, box_y] 两段：
    lane_y  区域标签（带浅色底衬，突出层级）
    box_y   方框顶边；方框高度按正文行数自适应
所有 y 值按区域实际高度预先分配，避免标签与方框标题重叠。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
FIGDIR = PROJ / "demo_展示材料" / "图"

C_DATA = ("#FFFFFF", "#ADB5BD")
C_BOX = ("#EDF2FF", "#4C6EF5")
C_WARN = ("#FFF4E6", "#F59F00")
C_AGENT = ("#F3F0FF", "#9775FA")
C_GOOD = ("#EBFBEE", "#37B24D")
C_ENG = ("#E7F5FF", "#1C7ED6")
C_TEXT, C_SUB, C_EDGE = "#212529", "#495057", "#868E96"

LINE_H = 0.0245      # 一行正文占用的归一化高度
TITLE_BAND = 0.036   # 标题到首行正文的间距


def setup_font(plt):
    from matplotlib import font_manager

    for cand in ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc",
                 "C:/Windows/Fonts/simsun.ttc"):
        if Path(cand).is_file():
            font_manager.fontManager.addfont(cand)
            plt.rcParams["font.sans-serif"] = [
                font_manager.FontProperties(fname=cand).get_name()
            ]
            break
    plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, lines, title, colors=C_BOX, tsize=12.0, lsize=9.6):
    """按正文行数自适应框高，返回框高。"""
    from matplotlib.patches import FancyBboxPatch

    h = TITLE_BAND + len(lines) * LINE_H + 0.016
    face, edge = colors
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.016",
            linewidth=1.4, edgecolor=edge, facecolor=face, zorder=2,
        )
    )
    ax.text(x + 0.011, y + h - 0.017, title, fontsize=tsize, fontweight="bold",
            color=C_TEXT, va="top", ha="left", zorder=5)
    for i, ln in enumerate(lines):
        ax.text(x + 0.011, y + h - TITLE_BAND - 0.006 - i * LINE_H, ln,
                fontsize=lsize, color=C_SUB, va="top", ha="left", zorder=5)
    return h


def lane(ax, y, text, x0=0.006, x1=0.42):
    """区域标签：浅灰底衬 + 深色文字。

    底衬高 0.016（±0.008），与区域间 0.020 的间隙匹配，
    避免标签带压到上下的方框——这是本图反复调试的主要问题。
    """
    from matplotlib.patches import FancyBboxPatch

    n_chars = sum(2 if ord(c) > 0x2E80 else 1 for c in text)
    w = 0.006 + n_chars * 0.0056
    ax.add_patch(
        FancyBboxPatch((x0, y - 0.008), min(w, x1 - x0), 0.016,
                       boxstyle="round,pad=0.001,rounding_size=0.006",
                       linewidth=0, facecolor="#E9ECEF", zorder=1)
    )
    ax.text(x0 + 0.006, y, text, fontsize=10.5, fontweight="bold",
            color="#495057", va="center", ha="left", zorder=5)


def arrow(ax, x1, y1, x2, y2, color=C_EDGE, lw=1.4):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw,
                                shrinkA=0, shrinkB=0), zorder=4)


def main() -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[跳过] 需要 matplotlib：pip install matplotlib")
        return 1

    setup_font(plt)
    FIGDIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.4, 14.0), dpi=150)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.006, 0.992, "多智能体社会舆情分析系统 · 架构", fontsize=21,
            fontweight="bold", color="#1A1A1A", va="top")
    ax.text(0.006, 0.966,
            "3027 个社会事件 · 426 万条微博评论 · 9 类工具 · 7 个专业角色 · 双编排引擎",
            fontsize=11, color=C_SUB, va="top")

    # ============ 区域 1：数据层（标签贴方框顶边下方 0.020 / 方框 0.870）============ #
    lane(ax, 0.870, "数据层")
    y = 0.870
    h1 = box(ax, 0.006, y, 0.228, ["45 个 Excel · 426 万条", "时间 / 属地 / 点赞 / 粉丝"],
             "原始评论分片", C_DATA)
    box(ax, 0.264, y, 0.228, ["中文单位数值 / 异常时间戳", "标签计算 + 时空特征提取"],
        "清洗与聚合", C_DATA)
    box(ax, 0.522, y, 0.236, ["3027 事件 × 35 列", "6 舆情标签 + 19 可观测事实"],
        "事件级数据集", C_BOX)
    box(ax, 0.788, y, 0.206, ["日 44,542 / 时 66,553", "地域 117,928 行"],
        "从属时序表", C_DATA)
    ym = y + h1 / 2
    for x1, x2 in ((0.234, 0.264), (0.492, 0.522), (0.758, 0.788)):
        arrow(ax, x1, ym, x2, ym)

    # ============ 区域 2：访问隔离（标签 0.818 / 方框 0.750）============ #
    lane(ax, 0.750, "访问隔离（防标签泄漏）")
    y2 = 0.750
    hh = box(ax, 0.006, y2, 0.480,
             ["仅暴露 19 个可观测事实 + 全样本百分位", "9 个标签字段物理不可见 → 供 Agent 调用"],
             "测量视图 MeasurementView", C_GOOD, tsize=11.5, lsize=9.4)
    box(ax, 0.526, y2, 0.468, ["可读全部标签，仅评测脚本可用", "启动即断言两字段集无交集"],
        "评测视图 BenchmarkView", C_WARN, tsize=11.5, lsize=9.4)
    arrow(ax, 0.486, y2 + hh / 2, 0.526, y2 + hh / 2, color="#C92A2A", lw=1.6)

    # ============ 区域 3：工具层（标签 0.706 / 方框 0.520）============ #
    lane(ax, 0.502, "工具层（9 类）")
    y3 = 0.520
    box(ax, 0.006, y3, 0.322,
        ["get_dataset_overview · search_events",
         "get_event_profile · compare_events",
         "get_distribution · rank_events_by_fact"],
        "概览类 / 测度类", C_DATA, tsize=11.5, lsize=9.2)
    box(ax, 0.348, y3, 0.300,
        ["analyze_temporal：讨论量动力学",
         "爆发度 CV / 峰后衰减 / 阶段判定",
         "analyze_geography：地域扩散形态"],
        "演化类 · 地域类（原方案缺失）", C_DATA, tsize=11.5, lsize=9.2)
    box(ax, 0.668, y3, 0.326,
        ["只给全样本分位数 P25 / P50 / P75",
         "不含单个事件目标值（经泄漏审查）",
         "无标尺时 Agent 拒绝给出数值估计；",
         "加入群体先验后 MAE 0.2687 → 0.0437"],
        "群体参照系 get_label_reference", C_WARN, tsize=11.5, lsize=8.6)

    # ============ 区域 4：智能体层（标签 0.462 / 方框 0.372）============ #
    # ============ 区域 4：智能体层 ============ #
    # 本区不再放独立标签：五个角色框较高，与上下区域只剩 0.018 间隙，
    # 任何 y 位置的标签都会压到框体。角色信息已并入顶部副标题。
    y4 = 0.372
    w, gap = 0.146, 0.010
    roles = [("采集", ["规模与热度", "时间跨度"]),
             ("测度", ["情感态势", "置信度"]),
             ("归因", ["极端案例", "横向对比"]),
             ("演化", ["生命周期", "阶段判定"]),
             ("地域", ["扩散形态", "全国 / 局部"])]
    for i, (nm, ls) in enumerate(roles):
        box(ax, 0.006 + i * (w + gap), y4, w, ls, nm, C_AGENT, tsize=11.5, lsize=9.2)
    box(ax, 0.006 + 5 * (w + gap), y4, w, ["样本量校验", "指标误读 / 反证"],
        "质疑 Critic", C_WARN, tsize=11.5, lsize=9.2)
    box(ax, 0.006 + 6 * (w + gap), y4, w, ["整合分歧", "产出简报"],
        "报告", C_GOOD, tsize=11.5, lsize=9.2)

    # 辩论回路：弧线走角色框上方空隙，标签贴在弧线之上
    xc = 0.006 + 5 * (w + gap) + w * 0.5
    xr = 0.006 + 6 * (w + gap) + w * 0.5
    ax.annotate("", xy=(xr, y4 + 0.086), xytext=(xc, y4 + 0.086),
                arrowprops=dict(arrowstyle="-|>", color="#E8590C", linewidth=1.8,
                                linestyle="--", connectionstyle="arc3,rad=-0.5"),
                zorder=6)
    ax.text(xc - 0.070, y4 + 0.096, "主持人识别分歧 → 追问 → 第二轮回应",
            fontsize=9.0, color="#E8590C", va="bottom", ha="left", zorder=7)

    # ============ 区域 5：编排与可靠性（标签 0.330 / 方框 0.190）============ #
    lane(ax, 0.292, "编排与可靠性")
    y5 = 0.190
    box(ax, 0.006, y5, 0.322,
        ["原生 ReAct 循环（零依赖）", "LangGraph 状态图适配 · 角色并行执行"],
        "双引擎编排", C_ENG, tsize=11.5, lsize=9.2)
    box(ax, 0.348, y5, 0.300,
        ["步数上限 / 重复调用拦截 / token 预算", "工具失败回灌 · 上下文超限压缩"],
        "三重运行护栏", C_ENG, tsize=11.5, lsize=9.2)
    box(ax, 0.668, y5, 0.326,
        ["20 任务基准（标准答案程序化生成）", "六维评分 · 可溯源率（幻觉检测）· 五档消融"],
        "评测体系", C_GOOD, tsize=11.5, lsize=9.2)

    # ============ 底部注记 ============ #
    ax.text(0.006, 0.126,
            "关键结果：每角色 4 万 token 预算下，单 Agent 确定性任务正确率 100%、成本 1.00×；"
            "完整系统（含 Critic 与辩论）87.5%、成本 7.77×。",
            fontsize=10.5, color=C_TEXT, va="top")
    ax.text(0.006, 0.088,
            "诊断结论：差异来自预算分配不均（单 Agent 有效预算 4 万 vs 完整系统 20 万）"
            "与角色-任务匹配缺陷，而非协作机制本身无效。",
            fontsize=10.5, color="#E8590C", va="top")
    ax.text(0.006, 0.050,
            "100 次真实模型运行 · 11.7M tokens · 630 份可回放决策轨迹 · 评测基准标准答案程序化生成 · "
            "7 个角色工具子集互不重叠以防结论同质化",
            fontsize=10, color="#868E96", va="top")

    fig.savefig(FIGDIR / "架构图.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[生成] {FIGDIR / '架构图.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
