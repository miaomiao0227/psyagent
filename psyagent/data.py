"""
数据访问层（舆情版）。

与旧版的区别
------------
旧版：3215 事件 × 37 个心理学指标 + 一个被证明含义错误的 `总分`。
新版：3128 事件 × 舆情标签 + 传播指标 + 用户构成 + 时间摘要 + 地域摘要，
      数据源是 `scripts/05_aggregate_full.py` 从 426 万条原始评论重算的结果。

仍然保留两个视图的物理隔离
------------------------
    MeasurementView  分析视角 —— Agent 只能用这个
    BenchmarkView    评测视角 —— 只有评测脚本能用

区别在于"隔离什么"：旧版隔离的是 TOPSIS 总分；
新版隔离的是**所有舆情标签**（neg_ratio / polarization / intensity / escalation）。
原因一样：这些标签是 Agent 要预测／解释的目标，让它看见就是标签泄漏。

但要注意一个语义差别：分析过程中有些量**不是标签而是事实**
（如评论总数、时间跨度、参与微博数），Agent 必须能看到。
因此本模块按"是否属于待预测目标"划分，而不是按"是否经过计算"划分。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import DataConfig

# ====================================================================== #
# 字段分组：哪些是「可观测事实」（Agent 可见），哪些是「待解释目标」（不可见）
# ====================================================================== #

# 待解释目标（标签）：Agent 不可见
TARGET_FIELDS: list[str] = [
    "neg_ratio",          # 消极评论占比 —— 主目标
    "pos_ratio",          # 积极评论占比
    "neu_ratio",          # 中性评论占比
    "polarization",       # 情感极化度
    "mean_score",         # 平均情感分数
    "intensity",          # 情绪强度（情感分数绝对值均值）
    "strong_neg_ratio",   # 强消极评论占比
    "strong_pos_ratio",   # 强积极评论占比
    "escalation",         # 升级速率（后段 - 前段消极占比）
]

# 可观测事实（特征 / 描述）：Agent 可见
FACT_GROUPS: dict[str, list[str]] = {
    "规模与热度": ["n_comments", "like_sum", "like_mean", "like_median", "like_p90", "like_max"],
    "互动结构": ["high_like_ratio", "zero_like_ratio", "n_weibo", "comments_per_weibo"],
    "用户构成": ["fans_mean", "fans_median", "fans_p90", "big_v_ratio"],
    "时间特征": ["span_days", "active_days", "peak_ratio", "n_active_days"],
    "地域特征": ["n_provinces"],
}

FACT_FIELDS: list[str] = [f for fields in FACT_GROUPS.values() for f in fields]
FIELD_TO_GROUP: dict[str, str] = {f: g for g, fs in FACT_GROUPS.items() for f in fs}

# 每个事实字段的"越大越好/越坏"方向，用于 Agent 解释时的措辞
FIELD_DIRECTION: dict[str, str] = {
    "n_comments": "热度",
    "like_sum": "热度",
    "like_mean": "关注度",
    "like_median": "关注度",
    "like_p90": "头部关注度",
    "like_max": "爆款评论",
    "high_like_ratio": "共鸣广度",
    "zero_like_ratio": "冷评论比例",
    "n_weibo": "涉及微博数",
    "comments_per_weibo": "单微博讨论深度",
    "fans_mean": "账号平均影响力",
    "fans_median": "账号影响力中位数",
    "fans_p90": "头部账号影响力",
    "big_v_ratio": "大V参与度",
    "span_days": "舆情持续天数",
    "active_days": "有讨论的天数",
    "peak_ratio": "峰值集中度",
    "n_active_days": "活跃天数",
    "n_provinces": "地域扩散广度",
}

# 事件类型的语义标签（沿用原编号）
EVENT_TYPE_LABELS: dict[int, str] = {
    1: "公共卫生与灾害",
    2: "社会安全",
    3: "国际与政治",
    4: "社会生活",
    5: "其他",
}


class EventsStore:
    """事件总表的内存单例。"""

    _instance: "EventsStore | None" = None

    def __init__(self, path: Path) -> None:
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("需要 pandas：pip install pandas") from exc

        if not path.is_file():
            raise FileNotFoundError(
                f"找不到事件总表: {path}\n"
                f"请先运行: python scripts/05_aggregate_full.py"
            )
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        if "topic" not in df.columns:
            raise ValueError(f"事件总表缺少 'topic' 列，实际列: {list(df.columns)}")

        self.path = path
        self.df = df
        self._idx = {str(t): i for i, t in enumerate(df["topic"].tolist())}

        # 派生：事件规模分层，供 Agent 判断讨论量级
        if "n_comments" in df.columns:
            q = df["n_comments"].quantile([0.25, 0.5, 0.75]).tolist()
            self._size_quantiles = q
        else:
            self._size_quantiles = [0, 0, 0]

    @classmethod
    def get(cls) -> "EventsStore":
        if cls._instance is None:
            path = DataConfig.events_master()
            cls._instance = cls(path)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    def size_tier(self, n_comments: float) -> str:
        q1, q2, q3 = self._size_quantiles
        if n_comments >= q3:
            return "头部热点"
        if n_comments >= q2:
            return "中等热度"
        if n_comments >= q1:
            return "小众讨论"
        return "长尾冷门"


@dataclass(frozen=True)
class EventFacts:
    """Agent 可见的事件事实（不含标签）。"""

    topic: str
    facts: dict[str, float]
    n_comments: int
    size_tier: str
    t_start: str
    t_end: str

    def group_of(self, field: str) -> str:
        return FIELD_TO_GROUP.get(field, "未归类")


class MeasurementView:
    """分析视角：**不暴露任何标签字段**。Agent 只能用这个。"""

    def __init__(self, store: EventsStore | None = None) -> None:
        self._s = store or EventsStore.get()
        self._leak_guard()

    def _leak_guard(self) -> None:
        """启动即自检：事实字段与标签字段绝不能重叠。"""
        overlap = set(FACT_FIELDS) & set(TARGET_FIELDS)
        if overlap:
            raise RuntimeError(f"字段分类冲突，以下字段同时被当作事实和目标: {overlap}")

    # ---------------- 元信息 ---------------- #
    @property
    def n_events(self) -> int:
        return int(self._s.df.shape[0])

    @property
    def fact_columns(self) -> list[str]:
        return [c for c in FACT_FIELDS if c in self._s.df.columns]

    def fact_groups(self) -> dict[str, list[str]]:
        return {g: [f for f in fs if f in self._s.df.columns] for g, fs in FACT_GROUPS.items()}

    def topics(self) -> list[str]:
        return list(self._s._idx.keys())

    def has_topic(self, key: str) -> bool:
        return str(key) in self._s._idx

    def resolve(self, key: str | int) -> str:
        # A numeric topic string is still a topic; only explicit ints are row IDs.
        if isinstance(key, int):
            i = int(key)
            if 0 <= i < self.n_events:
                return str(self._s.df["topic"].iloc[i])
            raise KeyError(f"行号 {i} 越界（共 {self.n_events} 个事件）")
        if str(key) in self._s._idx:
            return str(key)
        raise KeyError(f"找不到事件: {key!r}")

    # ---------------- 读取事实 ---------------- #
    def get_event(self, key: str | int) -> EventFacts:
        topic = self.resolve(key)
        row = self._s.df.iloc[self._s._idx[topic]]
        facts = {}
        for c in self.fact_columns:
            v = row.get(c)
            if v is not None and v == v:  # 非 NaN
                facts[c] = float(v)
        n_comments = int(row.get("n_comments") or 0)
        return EventFacts(
            topic=topic,
            facts=facts,
            n_comments=n_comments,
            size_tier=self._s.size_tier(n_comments),
            t_start=str(row.get("t_start") or ""),
            t_end=str(row.get("t_end") or ""),
        )

    def raw_row(self, key: str | int) -> dict[str, Any]:
        """返回不含标签字段的原始行（供工具自行取用）。"""
        topic = self.resolve(key)
        row = self._s.df.iloc[self._s._idx[topic]]
        return {k: v for k, v in row.items() if k not in TARGET_FIELDS}

    def fact_matrix(self) -> dict[str, list[float]]:
        out = {}
        for c in self.fact_columns:
            import pandas as pd

            s = pd.to_numeric(self._s.df[c], errors="coerce").dropna()
            out[c] = s.astype(float).tolist()
        return out

    def describe_fact(self, field: str) -> dict[str, float]:
        if field not in self.fact_columns:
            raise KeyError(f"未知事实字段: {field}（可用: {self.fact_columns}）")
        import pandas as pd

        s = pd.to_numeric(self._s.df[field], errors="coerce").dropna().astype(float)
        return {
            "count": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "p90": float(s.quantile(0.90)),
            "max": float(s.max()),
        }

    def percentile_of(self, field: str, value: float) -> float:
        if field not in self.fact_columns:
            raise KeyError(f"未知事实字段: {field}")
        import pandas as pd

        s = pd.to_numeric(self._s.df[field], errors="coerce").dropna().astype(float)
        return float((s <= value).mean() * 100.0)

    # ---------------- 事件检索 ---------------- #
    def search_topics(self, keyword: str = "", limit: int = 50, offset: int = 0) -> list[str]:
        names = self.topics()
        if keyword:
            names = [n for n in names if keyword in n]
        return names[offset : offset + limit]

    def as_public_dict(self) -> dict[str, Any]:
        return {
            "n_events": self.n_events,
            "n_fact_fields": len(self.fact_columns),
            "fact_groups": self.fact_groups(),
            "fact_fields": self.fact_columns,
            "field_meaning": {k: FIELD_DIRECTION.get(k, "") for k in self.fact_columns},
            "event_type_labels": {str(k): v for k, v in EVENT_TYPE_LABELS.items()},
            "target_fields_hidden": TARGET_FIELDS,
            "note": (
                "本视图只暴露可观测事实（规模/热度/互动/用户/时间/地域）。"
                "消极占比、极化度、情绪强度、升级速率等分析目标已隐藏，需要你从事实中推导。"
            ),
        }


class BenchmarkView:
    """评测视角：**可读全部标签**。绝不可传给 Agent。"""

    def __init__(self, store: EventsStore | None = None) -> None:
        self._s = store or EventsStore.get()

    def label(self, topic: str, field: str = "neg_ratio") -> float:
        if field not in TARGET_FIELDS:
            raise KeyError(f"{field!r} 不是标签字段，可选: {TARGET_FIELDS}")
        if str(topic) not in self._s._idx:
            raise KeyError(f"找不到事件: {topic!r}")
        return float(self._s.df.iloc[self._s._idx[str(topic)]][field])

    def all_labels(self, field: str = "neg_ratio") -> dict[str, float]:
        if field not in TARGET_FIELDS:
            raise KeyError(f"{field!r} 不是标签字段")
        import pandas as pd

        s = pd.to_numeric(self._s.df[field], errors="coerce")
        return {
            str(t): float(v)
            for t, v in zip(self._s.df["topic"], s)
            if v == v
        }

    def ranking(self, field: str = "neg_ratio", min_comments: int = 30) -> list[tuple[str, float]]:
        """按标签排序，默认过滤小样本（≥30 条评论）。"""
        import pandas as pd

        df = self._s.df
        mask = pd.to_numeric(df["n_comments"], errors="coerce") >= min_comments
        sub = df[mask]
        pairs = [
            (str(t), float(v))
            for t, v in zip(sub["topic"], pd.to_numeric(sub[field], errors="coerce"))
            if v == v
        ]
        return sorted(pairs, key=lambda kv: kv[1], reverse=True)

    def top_k(self, k: int = 10, field: str = "neg_ratio", min_comments: int = 30):
        return self.ranking(field, min_comments)[:k]

    def bottom_k(self, k: int = 10, field: str = "neg_ratio", min_comments: int = 30):
        return self.ranking(field, min_comments)[-k:]

    def label_dict_for(self, topics: list[str], fields: list[str] | None = None) -> list[dict]:
        fields = fields or TARGET_FIELDS
        out = []
        for t in topics:
            if str(t) not in self._s._idx:
                continue
            row = self._s.df.iloc[self._s._idx[str(t)]]
            rec = {"topic": t}
            for f in fields:
                if f in row:
                    v = row[f]
                    rec[f] = float(v) if v == v else None
            out.append(rec)
        return out

    def distribution(self, field: str = "neg_ratio") -> dict[str, float]:
        import pandas as pd

        s = pd.to_numeric(self._s.df[field], errors="coerce").dropna().astype(float)
        return {
            "mean": float(s.mean()), "std": float(s.std()),
            "p25": float(s.quantile(.25)), "p50": float(s.median()),
            "p75": float(s.quantile(.75)), "p90": float(s.quantile(.90)),
            "min": float(s.min()), "max": float(s.max()),
        }
