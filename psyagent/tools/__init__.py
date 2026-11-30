"""工具层（舆情版）：Agent 能调用的原子分析能力。

与旧版（心理健康口径）的区别
--------------------------
旧版围绕"认知/情感/价值观/行为四维打分"，新版围绕**舆情分析的实际动作**：
    · 摸清事件规模与热度
    · 看情感结构（但看不到"消极占比"这个目标本身，见 data.py 的隔离说明）
    · 判断舆情处于哪个演化阶段
    · 看地域扩散
    · 找极值案例做对比

输出三条硬性要求（沿用并强化）
--------------------------
1. **带参照系**：每个数值都附全样本百分位，否则 LLM 无法判断高低。
2. **带语义**：附字段的中文含义（"n_provinces" -> "地域扩散广度"），
   否则模型只能看到一串英文缩写。
3. **可反查**：输出里每个数字都必须能回溯到输入数据，评测脚本会断言这一点。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from ..config import DataConfig
from ..data import FIELD_DIRECTION, MeasurementView, FACT_FIELDS, FACT_GROUPS, TARGET_FIELDS


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "data": self.data, "error": self.error}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    category: str = "general"
    tags: list[str] = field(default_factory=list)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, view: MeasurementView, arguments: dict[str, Any]) -> ToolResult:
        try:
            return ToolResult(ok=True, data=self.func(view, **arguments))
        except TypeError as exc:
            return ToolResult(ok=False, error=f"参数不合法: {exc}")
        except KeyError as exc:
            return ToolResult(ok=False, error=str(exc))
        except Exception as exc:
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.call_counts: dict[str, int] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        category: str = "general",
        tags: list[str] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._tools:
                raise ValueError(f"工具名重复: {name}")
            self._tools[name] = Tool(name, description, parameters, fn, category, tags or [])
            return fn

        return deco

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未知工具: {name}（可用: {', '.join(self._tools)}）")
        return self._tools[name]

    def by_category(self, category: str) -> list[Tool]:
        return [t for t in self._tools.values() if t.category == category]

    def openai_schemas(self, only: list[str] | None = None) -> list[dict[str, Any]]:
        tools = [self._tools[n] for n in only] if only is not None else list(self._tools.values())
        return [t.to_openai_schema() for t in tools]

    def catalog_text(self, only: list[str] | None = None) -> str:
        tools = [self._tools[n] for n in only] if only is not None else list(self._tools.values())
        lines = []
        for t in tools:
            params = t.parameters.get("properties", {})
            required = set(t.parameters.get("required", []))
            args = ", ".join(
                f"{k}:{v.get('type', 'any')}{'*' if k in required else ''}"
                for k, v in params.items()
            )
            lines.append(f"- {t.name}({args}) [{t.category}] {t.description}")
        return "\n".join(lines)

    def call(self, name: str, view: MeasurementView, arguments: dict[str, Any], *, allowed_tools: list[str] | None = None) -> ToolResult:
        if allowed_tools is not None and name not in allowed_tools:
            return ToolResult(ok=False, error=f"权限错误: 当前角色不允许调用 {name}。请使用已有工具，或明确说明权限不足。")
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f"未知工具 '{name}'。可用: {', '.join(self._tools)}")
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        return tool.run(view, arguments or {})

    def stats(self) -> dict[str, int]:
        return dict(sorted(self.call_counts.items(), key=lambda kv: -kv[1]))


registry = ToolRegistry()


# ====================================================================== #
# 时序 / 地域数据的惰性加载（这两个表较大，只在用到时读）
# ====================================================================== #
@lru_cache(maxsize=1)
def _daily() -> dict[str, list[tuple[str, int, int, int]]]:
    """topic -> [(date, n, n_pos, n_neg), ...] 按日期升序。"""
    import pandas as pd

    path = DataConfig.daily_series()
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    out: dict[str, list[tuple[str, int, int, int]]] = {}
    df = df.sort_values(["topic", "date"])
    for tp, sub in df.groupby("topic", sort=False):
        out[str(tp)] = [
            (str(d), int(n), int(p), int(g))
            for d, n, p, g in zip(sub["date"], sub["n"], sub["n_pos"], sub["n_neg"])
        ]
    return out


@lru_cache(maxsize=1)
def _geo() -> dict[str, list[tuple[str, int]]]:
    import pandas as pd

    path = DataConfig.geo_series()
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    out: dict[str, list[tuple[str, int]]] = {}
    for tp, sub in df.groupby("topic", sort=False):
        out[str(tp)] = [(str(p), int(n)) for p, n in zip(sub["province"], sub["n"])]
    return out


def _entropy(counts: list[int]) -> float:
    """香农熵（归一化到 0~1）。用于衡量地域分散度。"""
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    return h / math.log(len(counts))


# ====================================================================== #
# 工具 1：数据集概览
# ====================================================================== #
@registry.register(
    name="get_dataset_overview",
    category="概览",
    tags=["元信息"],
    description=(
        "获取舆情数据集整体信息：事件总数、可观测指标分组与含义、事件规模分层。"
        "开始任何分析前先调用一次，建立全局认知。"
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)
def get_dataset_overview(view: MeasurementView) -> dict[str, Any]:
    info = view.as_public_dict()
    # 规模分层统计
    tiers: dict[str, int] = {}
    for i in range(view.n_events):
        ev = view.get_event(i)
        tiers[ev.size_tier] = tiers.get(ev.size_tier, 0) + 1
    info["size_tiers"] = tiers
    info["temporal_coverage"] = {
        "daily_series_loaded": len(_daily()) > 0,
        "geo_series_loaded": len(_geo()) > 0,
    }
    return info


# ====================================================================== #
# 工具 2：检索事件
# ====================================================================== #
@registry.register(
    name="search_events",
    category="概览",
    tags=["检索"],
    description=(
        "按关键词检索社会事件，返回事件名、评论量、时间跨度。"
        "可按最小评论量过滤，只看有代表性的热点事件。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "keyword": {"type": "string", "description": "关键词，留空则返回全部"},
            "min_comments": {"type": "integer", "description": "最小评论数，默认 0"},
            "limit": {"type": "integer", "description": "返回条数，1~50，默认 20"},
            "offset": {"type": "integer", "description": "起始位置，默认 0"},
        },
        "required": [],
    },
)
def search_events(
    view: MeasurementView,
    keyword: str = "",
    min_comments: int = 0,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    limit = max(1, min(int(limit), 50))
    offset = max(0, int(offset))
    matched = []
    for i in range(view.n_events):
        ev = view.get_event(i)
        if keyword and keyword not in ev.topic:
            continue
        if ev.n_comments < int(min_comments):
            continue
        matched.append(
            {
                "row": i,
                "topic": ev.topic,
                "n_comments": ev.n_comments,
                "size_tier": ev.size_tier,
                "span_days": ev.facts.get("span_days"),
                "t_start": ev.t_start,
                "t_end": ev.t_end,
            }
        )
    page = matched[offset : offset + limit]
    return {
        "total_matched": len(matched),
        "offset": offset,
        "limit": limit,
        "events": page,
        "has_more": offset + limit < len(matched),
    }


# ====================================================================== #
# 工具 3：事件画像
# ====================================================================== #
@registry.register(
    name="get_event_profile",
    category="测度",
    tags=["画像"],
    description=(
        "获取某个事件的完整可观测画像：规模热度、互动结构、用户构成、时间特征、地域广度，"
        "每个数值都附全样本百分位和中文含义。这是做任何深度分析的第一步。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "真实事件名；若使用search_events行号，请传返回的具体row数值字符串，如12，不要传字面量row或工具名"},
            "group": {
                "type": "string",
                "description": "可选：只看指定事实分组",
                "enum": ["", *FACT_GROUPS],
            },
        },
        "required": ["topic"],
    },
)
def get_event_profile(view: MeasurementView, topic: str, group: str = "") -> dict[str, Any]:
    ev = view.get_event(topic)
    groups = view.fact_groups()
    wanted = ev.facts
    if group:
        if group not in groups:
            raise KeyError(f"未知分组 '{group}'，可选: {list(groups)}")
        wanted = {k: v for k, v in ev.facts.items() if k in groups[group]}

    metrics = {}
    for f, v in wanted.items():
        metrics[f] = {
            "value": round(v, 6),
            "percentile": round(view.percentile_of(f, v), 1),
            "meaning": FIELD_DIRECTION.get(f, ""),
            "group": ev.group_of(f),
        }
    return {
        "topic": ev.topic,
        "n_comments": ev.n_comments,
        "size_tier": ev.size_tier,
        "t_start": ev.t_start,
        "t_end": ev.t_end,
        "n_metrics": len(metrics),
        "metrics": metrics,
        "reminder": (
            "以上均为可观测事实。消极评论占比、情感极化度、情绪强度、升级速率等"
            "分析目标未提供，需要你基于这些事实自行判断。"
        ),
    }


# ====================================================================== #
# 工具 4：事件对比
# ====================================================================== #
@registry.register(
    name="compare_events",
    category="测度",
    tags=["对比"],
    description=(
        "对比 2~6 个事件在可观测指标上的差异，自动挑出差距最大的维度。"
        "用于回答'为什么这个事件的舆情比另一个激烈'这类对比问题。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "topics": {
                "type": "array",
                "items": {"type": "string"},
                "description": "不同真实事件名列表，2~6个，不能只有一个事件",
                "minItems": 2, "maxItems": 6, "uniqueItems": True,
            },
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": FACT_FIELDS},
                "description": "可选：指定对比字段；不填则自动选差异最大的 8 个",
            },
        },
        "required": ["topics"],
    },
)
def compare_events(
    view: MeasurementView, topics: list[str], fields: list[str] | None = None
) -> dict[str, Any]:
    if not isinstance(topics, list) or not (2 <= len(topics) <= 6) or not all(isinstance(t, str) for t in topics) or len(set(topics)) != len(topics):
        raise TypeError("topics 必须是 2~6 个不同真实事件名组成的数组")
    evs = [view.get_event(t) for t in topics]

    common = set(evs[0].facts)
    for e in evs[1:]:
        common &= set(e.facts)

    if fields:
        unknown = [f for f in fields if f not in common]
        if unknown:
            raise KeyError(f"未知或缺失字段: {unknown}")
        chosen = list(fields)
    else:
        scored = []
        for f in common:
            vals = [e.facts[f] for e in evs]
            mean_all = view.describe_fact(f)["mean"]
            scored.append(((max(vals) - min(vals)) / (abs(mean_all) + 1e-9), f))
        scored.sort(reverse=True)
        chosen = [f for _, f in scored[:8]]

    table = []
    for f in chosen:
        vals = [e.facts[f] for e in evs]
        table.append(
            {
                "field": f,
                "meaning": FIELD_DIRECTION.get(f, ""),
                "group": evs[0].group_of(f),
                "values": {e.topic: round(e.facts[f], 6) for e in evs},
                "max_topic": evs[vals.index(max(vals))].topic,
                "min_topic": evs[vals.index(min(vals))].topic,
                "ratio_max_min": round(max(vals) / (min(vals) + 1e-9), 3),
            }
        )
    return {
        "topics": [
            {"topic": e.topic, "n_comments": e.n_comments, "size_tier": e.size_tier} for e in evs
        ],
        "compared_fields": table,
        "n_compared": len(table),
    }


# ====================================================================== #
# 工具 5：舆情演化分析（时间维度，原项目没有）
# ====================================================================== #
@registry.register(
    name="analyze_temporal",
    category="演化",
    tags=["时间", "阶段"],
    description=(
        "分析事件的**讨论量动力学**：讨论持续多少天、峰值出现在第几天、"
        "讨论是否集中在爆发日、日间波动大小、峰值后的衰减速度。"
        "用于判断舆情处于哪个阶段（酝酿/爆发/长尾）以及热度是否可持续。"
        "注意：本工具只描述讨论量的时间形态，不给出任何情感倾向分解，"
        "情感层面的判断需要你结合其他工具的结果自行推理。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "事件名或 row"},
            "max_points": {"type": "integer", "description": "返回的日序列点数上限，5~60，默认 20"},
        },
        "required": ["topic"],
    },
)
def analyze_temporal(view: MeasurementView, topic: str, max_points: int = 20) -> dict[str, Any]:
    """只暴露讨论量（n）的时间形态。

    设计决策（重要，且是被测试抓到后修正的）：
      本工具**故意不输出每日负面占比**，因为那等同于把标签 `neg_ratio`
      以日粒度泄露给 Agent（首版实现了 `neg_share_of_day`，被
      scripts/01_tools_smoke_test.py 的泄漏检测抓出）。
      同理不输出前段/后段的负面份额。
      "负面情绪在升级" 必须由 Agent 从事实推理，否则评测失去意义。
    """
    name = view.resolve(topic)
    series = _daily().get(name)
    if not series:
        raise KeyError(f"事件 {name!r} 没有可用的日时序数据（可能时间字段无效）")

    max_points = max(5, min(int(max_points), 60))
    ns = [s[1] for s in series]
    total = sum(ns)
    n_days = len(series)
    peak_i = max(range(n_days), key=lambda i: ns[i])
    mean_n = total / n_days
    cv = (sum((x - mean_n) ** 2 for x in ns) / n_days) ** 0.5 / max(mean_n, 1e-9)

    # 峰值前后讨论量之比（纯讨论量，不含情感）
    before = sum(ns[:peak_i])
    after = sum(ns[peak_i + 1 :])
    decay_ratio = (after / before) if before > 0 else None

    # 采样：长序列等距抽稀，避免把上千天塞进上下文
    step = max(1, n_days // max_points)
    sampled = [{"date": series[i][0], "n": series[i][1]} for i in range(0, n_days, step)]

    return {
        "topic": name,
        "n_days_with_data": n_days,
        "total_comments_in_series": total,
        "peak": {
            "date": series[peak_i][0],
            "n": ns[peak_i],
            "day_index": peak_i + 1,
            "share_of_total": round(ns[peak_i] / max(total, 1), 4),
        },
        "daily_mean": round(mean_n, 2),
        "daily_max": int(max(ns)),
        "daily_min": int(min(ns)),
        "burstiness_cv": round(cv, 4),
        "post_peak_decay_ratio": round(decay_ratio, 4) if decay_ratio is not None else None,
        "phase_hint": (
            "still_rising" if peak_i >= n_days - 2 and n_days > 2
            else ("single_burst" if cv > 1.5 else "sustained")
        ),
        "interpretation_hint": (
            "burstiness_cv 越大说明讨论越集中于少数几天（爆发型事件）；"
            "peak.day_index 接近总天数说明仍在上升期，远离则说明已过峰值；"
            "post_peak_decay_ratio < 1 表示峰值后迅速冷却，> 1 表示热度仍在延续。"
        ),
        "series_sampled": sampled,
        "sampling_note": f"原始 {n_days} 天，等距抽样为 {len(sampled)} 个点",
    }


# ====================================================================== #
# 工具 6：地域分布（原项目没有）
# ====================================================================== #
@registry.register(
    name="analyze_geography",
    category="演化",
    tags=["地域", "扩散"],
    description=(
        "分析事件讨论的地域分布：覆盖多少省份、集中在哪些地区、"
        "地域分散度（熵）高低。分散度高说明是全国性议题，低说明是局部事件。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "事件名或 row"},
            "top_n": {"type": "integer", "description": "返回前几个省份，3~20，默认 8"},
        },
        "required": ["topic"],
    },
)
def analyze_geography(view: MeasurementView, topic: str, top_n: int = 8) -> dict[str, Any]:
    name = view.resolve(topic)
    geo = _geo().get(name)
    if not geo:
        raise KeyError(f"事件 {name!r} 没有可用的地域数据（IP 属地缺失率较高）")

    top_n = max(3, min(int(top_n), 20))
    geo_sorted = sorted(geo, key=lambda kv: -kv[1])
    total = sum(n for _, n in geo_sorted)
    top = geo_sorted[:top_n]
    return {
        "topic": name,
        "n_provinces": len(geo_sorted),
        "total_comments_with_ip": total,
        "entropy_normalized": round(_entropy([n for _, n in geo_sorted]), 4),
        "top_provinces": [
            {
                "province": p,
                "n": n,
                "share": round(n / max(total, 1), 4),
                "percentile_vs_all_events": None,  # 预留：需要跨事件基线时再算
            }
            for p, n in top
        ],
        "concentration_top3_share": round(
            sum(n for _, n in geo_sorted[:3]) / max(total, 1), 4
        ),
        "interpretation_hint": (
            "entropy_normalized 接近 1 表示讨论均匀分布在全国（全国性议题）；"
            "接近 0 表示高度集中在个别省份（局部事件）。"
            "concentration_top3_share 是前三个省份的讨论占比。"
        ),
    }


# ====================================================================== #
# 工具 7：指标分布
# ====================================================================== #
@registry.register(
    name="get_distribution",
    category="测度",
    tags=["统计"],
    description=(
        "查看某个可观测指标在全部事件中的分布（均值、分位数、最值）与直方图，"
        "用于建立'这个值算高还是低'的参照系。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": FACT_FIELDS, "description": "仅可观测事实字段；标签分布请使用get_label_reference"},
            "n_bins": {"type": "integer", "description": "分箱数，3~20，默认 6"},
        },
        "required": ["field"],
    },
)
def get_distribution(view: MeasurementView, field: str, n_bins: int = 6) -> dict[str, Any]:
    if field not in view.fact_columns:
        raise KeyError(f"未知字段 {field!r}。可用字段: {view.fact_columns}")
    n_bins = max(3, min(int(n_bins), 20))
    values = view.fact_matrix()[field]
    lo, hi = min(values), max(values)
    width = (hi - lo) / n_bins or 1.0
    hist = [0] * n_bins
    for v in values:
        hist[min(int((v - lo) / width), n_bins - 1)] += 1
    return {
        "field": field,
        "meaning": FIELD_DIRECTION.get(field, ""),
        "group": view.get_event(0).group_of(field),
        "stats": view.describe_fact(field),
        "histogram": [
            {
                "bin": f"[{lo + i * width:.3f}, {lo + (i + 1) * width:.3f})",
                "count": hist[i],
            }
            for i in range(n_bins)
        ],
    }


# ====================================================================== #
# 工具 9：群体分档参照（给 Agent 一个合法标尺）
# ====================================================================== #
# 这是实测暴露出来的**必要工具**。
#
# 起初 Agent 看不到 neg_ratio 的任何信息，连"什么算高、什么算低"都不知道，
# 于是它诚实地拒绝给数值估计（"目标值未直接提供，无法量化"），
# 导致估计类任务全部失分——这是评测设计缺陷，不是模型能力问题。
#
# 解决方案：提供**群体层面的分位数**（不含任何单个事件的目标值）。
# 这既给了 Agent 判断标尺，又不构成标签泄漏：
#   · 它知道"全样本中位数是 0.183"
#   · 但不知道"当前这个事件的 neg_ratio 是多少"
# 这正是真实分析师的工作方式——先看基线，再判断个体偏离。
@registry.register(
    name="get_label_reference",
    category="测度",
    tags=["参照系", "分档"],
    description=(
        "获取舆情目标指标（消极评论占比、情感极化度、情绪强度）在**全样本 3027 个事件**上的"
        "分布分位数，作为判断单个事件高低的**标尺**。"
        "注意：本工具只给出群体层面的统计量，不含任何单个事件的目标值。"
        "当你需要判断某个事件的消极情绪是否偏高时，先取这个参照系。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "field": {
                "type": "string",
                "description": "目标指标名，如 'neg_ratio'（消极占比）、'polarization'（极化度）",
                "enum": TARGET_FIELDS,
            }
        },
        "required": ["field"],
    },
)
def get_label_reference(view: MeasurementView, field: str = "neg_ratio") -> dict[str, Any]:
    from ..data import TARGET_FIELDS

    if field not in TARGET_FIELDS:
        raise KeyError(f"未知目标指标 {field!r}，可选: {TARGET_FIELDS}")

    import pandas as pd

    from ..config import DataConfig

    df = pd.read_csv(DataConfig.events_master())
    df.columns = [str(c).strip() for c in df.columns]
    df = df[pd.to_numeric(df["n_comments"], errors="coerce") >= 30]
    s = pd.to_numeric(df[field], errors="coerce").dropna().astype(float)

    q = {f"P{int(p*100)}": round(float(s.quantile(p)), 4) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}
    label_cn = {
        "neg_ratio": "消极评论占比",
        "polarization": "情感极化度",
        "intensity": "情绪强度",
        "mean_score": "平均情感分数",
        "strong_neg_ratio": "强消极评论占比",
        "pos_ratio": "积极评论占比",
        "neu_ratio": "中性评论占比",
        "strong_pos_ratio": "强积极评论占比",
        "escalation": "升级速率",
    }.get(field, field)

    return {
        "field": field,
        "label": label_cn,
        "n_events_in_reference": int(len(s)),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std()), 4),
        "quantiles": q,
        "tier_definition": {
            "low": f"≤ {q['P25']:.4f}（低于 P25）",
            "mid": f"{q['P25']:.4f} ~ {q['P75']:.4f}（P25~P75）",
            "high": f"≥ {q['P75']:.4f}（高于 P75）",
        },
        "usage_hint": (
            f"先把目标事件的可观测事实与其在全样本中的百分位对上，"
            f"再据此判断它的{label_cn}更可能落在 low / mid / high 哪一档，"
            f"并给出具体数值估计。"
            f"若判断为偏高，取值应 ≥ {q['P75']:.4f}；偏低则 ≤ {q['P25']:.4f}；"
            f"中等则落在 {q['P25']:.4f} ~ {q['P75']:.4f} 之间。"
        ),
        "disclaimer": "本工具只提供群体分布，不含任何单个事件的该指标取值。",
    }


# ====================================================================== #
# 工具 10：极值事件排行
# ====================================================================== #
@registry.register(
    name="rank_events_by_fact",
    category="测度",
    tags=["排名", "极值"],
    description=(
        "按某个可观测指标对事件排序，返回最高或最低的若干个。"
        "默认只看评论数 ≥100 的事件，避免小样本事件占据榜首。"
        "用于寻找'讨论最集中'、'大V参与最多'、'地域最分散'的极端案例。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": FACT_FIELDS, "description": "可观测事实字段名"},
            "top_k": {"type": "integer", "description": "返回条数，1~20，默认 5"},
            "order": {"type": "string", "enum": ["desc", "asc"], "description": "默认 desc"},
            "min_comments": {"type": "integer", "description": "最小评论量过滤，默认 100"},
        },
        "required": ["field"],
    },
)
def rank_events_by_fact(
    view: MeasurementView,
    field: str,
    top_k: int = 5,
    order: str = "desc",
    min_comments: int = 100,
) -> dict[str, Any]:
    if field not in view.fact_columns:
        raise KeyError(f"未知字段 {field!r}。可用字段: {view.fact_columns}")
    top_k = max(1, min(int(top_k), 20))
    pairs = []
    for i in range(view.n_events):
        ev = view.get_event(i)
        if ev.n_comments < int(min_comments) or field not in ev.facts:
            continue
        pairs.append((ev.topic, ev.facts[field], ev.n_comments))
    pairs.sort(key=lambda kv: kv[1], reverse=(order != "asc"))
    return {
        "field": field,
        "meaning": FIELD_DIRECTION.get(field, ""),
        "order": order,
        "min_comments": int(min_comments),
        "distribution": view.describe_fact(field),
        "ranking": [
            {"topic": t, "value": round(v, 6), "n_comments": n} for t, v, n in pairs[:top_k]
        ],
        "n_candidates": len(pairs),
    }
