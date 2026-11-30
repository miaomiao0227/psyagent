"""
评测基准数据集：确定性任务 + 自动生成的 ground truth。

设计原则
--------
**不靠人工标注。** 每个任务的正确答案都由查询聚合表**程序化计算**出来，
因此整个基准集可以随时重新生成，且完全可复现。

任务分两类
----------
1. **工具调用类（deterministic）**
   例如"全数据集中哪 5 个事件的评论数最多？"
   这类任务有唯一正确答案（top-5 列表），
   且**正确答案本身就是由某个工具算出来的**，
   因此可以精确评估：模型是否选了正确的工具、参数对不对、结论对不对。

2. **估计类（estimation）**
   例如"估计事件的 neg_ratio 处于什么水平"
   答案带容差（因为可观测事实只能间接推断情绪）。
   用于评测推理质量，而非工具使用。

为什么要有第 2 类
----------------
只评测"能不能调对工具"会把 Agent 评测做成 API 测试。
真正的 Agent 要能从不完备信息里做出带置信度的判断，
这类任务才能区分"会调工具"和"会分析"。
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from psyagent.config import DataConfig, RunConfig
from psyagent.data import FACT_FIELDS, TARGET_FIELDS, BenchmarkView, MeasurementView


@dataclass
class ToolPlanStep:
    """期望的工具调用步骤（宽松匹配：只要调用了这些工具之一即算命中）。"""

    tool: str
    acceptable_tools: list[str] = field(default_factory=list)
    args_must_contain: dict[str, Any] = field(default_factory=dict)

    def matches(self, tool: str, args: dict[str, Any]) -> bool:
        pool = set(self.acceptable_tools) | {self.tool}
        if tool not in pool:
            return False
        for k, v in self.args_must_contain.items():
            if args.get(k) != v:
                return False
        return True


@dataclass
class BenchTask:
    """一个评测任务。"""

    task_id: str
    kind: str                     # "deterministic" | "estimation"
    question: str
    gold_answer: Any
    expected_plan: list[ToolPlanStep]
    category: str = ""
    tolerance: float | None = None     # estimation 类用
    tier: str = ""                     # estimation 类：真值分档
    true_value: float | None = None    # estimation 类：真值（仅评测用，绝不给 Agent）
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["expected_plan"] = [
            {"tool": s.tool, "acceptable": s.acceptable_tools, "args": s.args_must_contain}
            for s in self.expected_plan
        ]
        return d


def _tier_of(value: float, q25: float, q75: float) -> str:
    if value >= q75:
        return "high"
    if value <= q25:
        return "low"
    return "mid"


def build_benchmark(
    n_deterministic: int = 8,
    n_estimation: int = 12,
    seed: int = 42,
    min_comments: int = 100,
) -> list[BenchTask]:
    """生成评测任务集。"""
    view = MeasurementView()
    bench = BenchmarkView()
    rng = random.Random(seed)
    tasks: list[BenchTask] = []

    df = pd.read_csv(DataConfig.events_master())
    df.columns = [str(c).strip() for c in df.columns]
    df = df[pd.to_numeric(df["n_comments"], errors="coerce") >= min_comments].reset_index(drop=True)

    # ==================== 1. 工具调用类 ==================== #
    # 每个任务都设计成"有一个明确的工具可以精确回答"

    # 1.1 评论数最多的 K 个事件
    k = 5
    top = df.nlargest(k, "n_comments")[["topic", "n_comments"]]
    tasks.append(
        BenchTask(
            task_id="det_top_comments",
            kind="deterministic",
            category="极值查询",
            question=(
                f"在评论数不少于 {min_comments} 条的候选事件中，"
                f"哪 {k} 个事件的评论数最多？请列出事件名和评论数。"
            ),
            gold_answer=[{"topic": t, "n_comments": int(n)} for t, n in
                         zip(top["topic"], top["n_comments"])],
            expected_plan=[
                ToolPlanStep(
                    tool="rank_events_by_fact",
                    acceptable_tools=["rank_events_by_fact", "search_events"],
                    args_must_contain={"field": "n_comments"},
                )
            ],
        )
    )

    # 1.2 大V参与度最低的 K 个事件（大V参与度是舆情关键变量）
    k = 3
    low_bv = df.nsmallest(k, "big_v_ratio")[["topic", "big_v_ratio"]]
    tasks.append(
        BenchTask(
            task_id="det_lowest_bigv",
            kind="deterministic",
            category="极值查询",
            question=f"在评论数不少于 {min_comments} 条的事件中，哪 {k} 个事件的大V参与度（粉丝≥1万的评论者占比）最低？",
            gold_answer=[{"topic": t, "big_v_ratio": round(float(v), 6)}
                         for t, v in zip(low_bv["topic"], low_bv["big_v_ratio"])],
            expected_plan=[
                ToolPlanStep(
                    tool="rank_events_by_fact",
                    args_must_contain={"field": "big_v_ratio", "order": "asc"},
                )
            ],
        )
    )

    # 1.3 指定事件的画像（给一个真实事件名）
    sample_topic = str(df.iloc[0]["topic"])
    row = df.iloc[0]
    tasks.append(
        BenchTask(
            task_id="det_profile",
            kind="deterministic",
            category="画像查询",
            question=f"事件「{sample_topic}」有多少条评论？它的评论者粉丝数中位数是多少？",
            gold_answer={
                "topic": sample_topic,
                "n_comments": int(row["n_comments"]),
                "fans_median": round(float(row["fans_median"]), 4),
            },
            expected_plan=[
                ToolPlanStep(tool="get_event_profile", args_must_contain={"topic": sample_topic})
            ],
        )
    )

    # 1.4 数据集中共有多少个事件
    n_events = len(df)
    tasks.append(
        BenchTask(
            task_id="det_dataset_size",
            kind="deterministic",
            category="元信息",
            question=f"（评论数≥{min_comments}的）数据集里一共有多少个社会事件？",
            gold_answer={"n_events": n_events},
            expected_plan=[
                ToolPlanStep(
                    tool="get_dataset_overview",
                    acceptable_tools=["get_dataset_overview", "search_events"],
                )
            ],
        )
    )

    # 1.5 关键词检索：某个确定存在的事件
    kw = "地震"
    hits = df[df["topic"].astype(str).str.contains(kw, na=False)]
    tasks.append(
        BenchTask(
            task_id="det_keyword_search",
            kind="deterministic",
            category="检索",
            question=f"在评论数不少于 {min_comments} 条的事件中，有多少个事件名称包含「{kw}」？请列出全部事件名。",
            gold_answer={"count": int(len(hits)), "topics": hits["topic"].astype(str).tolist()},
            expected_plan=[
                ToolPlanStep(tool="search_events", args_must_contain={"keyword": kw})
            ],
        )
    )

    # 1.6 某指标的整体分布
    field = "like_p90"
    d = view.describe_fact(field)
    tasks.append(
        BenchTask(
            task_id="det_distribution",
            kind="deterministic",
            category="统计",
            question=f"全数据集中「{field}」这个指标的中位数和 75 分位数分别是多少？",
            gold_answer={"field": field, "p50": round(d["p50"], 4), "p75": round(d["p75"], 4)},
            expected_plan=[
                ToolPlanStep(
                    tool="get_distribution",
                    acceptable_tools=["get_distribution"],
                    args_must_contain={"field": field},
                )
            ],
        )
    )

    # 1.7 时间跨度最长的事件
    longest = df.nlargest(1, "span_days").iloc[0]
    tasks.append(
        BenchTask(
            task_id="det_longest_span",
            kind="deterministic",
            category="极值查询",
            question=f"在评论数不少于 {min_comments} 条的事件中，哪个事件的讨论时间跨度最长？跨度是多少天？",
            gold_answer={"topic": str(longest["topic"]), "span_days": float(longest["span_days"])},
            expected_plan=[
                ToolPlanStep(
                    tool="rank_events_by_fact",
                    acceptable_tools=["rank_events_by_fact"],
                    args_must_contain={"field": "span_days"},
                )
            ],
        )
    )

    # 1.8 地域覆盖最广的事件
    widest = df.nlargest(1, "n_provinces").iloc[0]
    tasks.append(
        BenchTask(
            task_id="det_widest_geo",
            kind="deterministic",
            category="极值查询",
            question=f"在评论数不少于 {min_comments} 条的事件中，哪个事件的讨论覆盖省份数最多？覆盖了多少个省份？",
            gold_answer={"topic": str(widest["topic"]), "n_provinces": int(widest["n_provinces"])},
            expected_plan=[
                ToolPlanStep(
                    tool="rank_events_by_fact",
                    acceptable_tools=["rank_events_by_fact"],
                    args_must_contain={"field": "n_provinces"},
                )
            ],
        )
    )

    # ==================== 2. 估计类 ==================== #
    # 抽取中高热度事件，覆盖 high/mid/low 三档，避免样本偏斜
    candidates = df[pd.to_numeric(df["n_comments"], errors="coerce") >= max(min_comments, 200)]
    neg = pd.to_numeric(candidates["neg_ratio"], errors="coerce")
    ref_df = pd.read_csv(DataConfig.events_master())
    ref = pd.to_numeric(ref_df.loc[pd.to_numeric(ref_df["n_comments"], errors="coerce") >= 30, "neg_ratio"], errors="coerce").dropna()
    q25, q75 = round(float(ref.quantile(0.25)), 4), round(float(ref.quantile(0.75)), 4)

    pools: dict[str, list[int]] = {"high": [], "mid": [], "low": []}
    for idx, v in zip(candidates.index, neg):
        if v != v:
            continue
        pools[_tier_of(float(v), q25, q75)].append(int(idx))

    per_tier = max(1, n_estimation // 3)
    picked: list[int] = []
    for tier in ("high", "mid", "low"):
        pool = pools[tier][:]
        rng.shuffle(pool)
        picked.extend(pool[:per_tier])

    for i, idx in enumerate(picked):
        row = df.loc[idx]
        topic = str(row["topic"])
        true_val = float(row["neg_ratio"])
        tier = _tier_of(true_val, q25, q75)
        tasks.append(
            BenchTask(
                task_id=f"est_{i:02d}_{tier}",
                kind="estimation",
                category="情感态势估计",
                question=(
                    f"请估计事件「{topic}」的消极评论占比处于什么水平。"
                    f"你无法直接获得该事件的该数值，但可以：\n"
                    f"  1. 调用 get_label_reference 取得评论数不少于30的事件的**分位数参照系**"
                    f"（这给了你判断高低的标尺）；\n"
                    f"  2. 根据该事件的可观测事实（互动结构、用户构成、传播形态、时间与地域特征）"
                    f"与其在全样本中的百分位，推断它相对参照系处于什么位置。\n"
                    f"请给出：数值估计（0~1 之间的小数）、档位（high/mid/low）、"
                    f"置信度（high/medium/low）以及三条主要依据。"
                ),
                gold_answer={"tier": tier, "tolerance": 0.08},
                expected_plan=[
                    ToolPlanStep(
                        tool="get_label_reference",
                        acceptable_tools=["get_label_reference", "get_event_profile"],
                    ),
                    ToolPlanStep(tool="get_event_profile", args_must_contain={"topic": topic}),
                ],
                tolerance=0.08,
                tier=tier,
                true_value=true_val,
                meta={"topic": topic, "n_comments": int(row["n_comments"])},
            )
        )

    return tasks


def save_benchmark(tasks: list[BenchTask], path: Path | None = None) -> Path:
    p = path or (RunConfig.runs_dir / "benchmark" / "benchmark_tasks.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps([t.to_dict() for t in tasks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return p


def load_benchmark(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or (RunConfig.runs_dir / "benchmark" / "benchmark_tasks.json")
    if not p.is_file():
        raise FileNotFoundError(f"基准集不存在: {p}\n请先运行: python scripts/10_build_benchmark.py")
    return json.loads(p.read_text(encoding="utf-8"))


def benchmark_summary(tasks: list[BenchTask]) -> str:
    det = [t for t in tasks if t.kind == "deterministic"]
    est = [t for t in tasks if t.kind == "estimation"]
    tiers = {}
    for t in est:
        tiers[t.tier] = tiers.get(t.tier, 0) + 1
    cats = {}
    for t in det:
        cats[t.category] = cats.get(t.category, 0) + 1
    lines = [
        f"任务总数: {len(tasks)}",
        f"  工具调用类: {len(det)}  {cats}",
        f"  估计类    : {len(est)}  档位分布 {tiers}",
    ]
    return "\n".join(lines)
