"""脚本：全量重算 —— 从 45 片原始评论（426 万条）聚合出事件级标签与时空特征。

    python scripts/05_aggregate_full.py

为什么不用现成的 `评论测度总表.xlsx`
----------------------------------
那张总表（438.6 万条 / 3128 话题）与 45 片原始数据（426.0 万条 / 3027 话题）
相差 12.8 万条评论、101 个话题，来源不明、不可复现。
本脚本从原始数据一次性重算，口径完全可控，并且能顺带提取
**时间戳、IP 属地、点赞、粉丝数**——这四类变量在原特征矩阵里被完全丢弃了，
而它们恰恰是舆情研究的核心。

产出
----
runs/agg/events_master.csv    事件总表（每话题一行，标签 + 文本 + 传播 + 用户 + 地域 + 时间摘要）
runs/agg/daily_series.csv     事件 × 日期 时序（用于演化分析与拐点检测）
runs/agg/hourly_series.csv    事件 × 小时 分布
runs/agg/geo_series.csv       事件 × 省份 分布
runs/agg/agg_report.md        聚合质量报告
"""

from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAW_DIR = Path(r"D:\recruit\data")
OUT = Path(__file__).resolve().parent.parent / "runs" / "agg"
OUT.mkdir(parents=True, exist_ok=True)

COLS = [
    "归属话题", "评论文本", "评论点赞数", "评论者ip属地", "评论时间",
    "评论者粉丝数", "评论者关注数", "微博id", "情感分数",
]

# 情感三分（与 ROSTCM6 口径一致）
POS_THRESHOLD = 10   # 情感分数 > 0 为积极；此处另存"强积极"用于情绪强度
STRONG_POS = 20
STRONG_NEG = -20


def parse_cn_number(value) -> float:
    """解析中文计数的数字：'823万' -> 8_230_000，'1.2亿' -> 120_000_000。

    原始数据里 `评论者粉丝数` 是文本列，16% 的值带单位，直接 to_numeric 会丢。
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", "").replace(" ", "")
    if not s:
        return np.nan
    mult = 1.0
    for unit, m in (("亿", 1e8), ("万", 1e4), ("w", 1e4), ("W", 1e4)):
        if s.endswith(unit):
            mult = m
            s = s[: -len(unit)]
            break
    try:
        return float(s) * mult
    except ValueError:
        return np.nan


def strip_province(value) -> str:
    """'来自江苏' -> '江苏'。"""
    if not isinstance(value, str) or not value:
        return "未知"
    s = value.strip()
    if s.startswith("来自"):
        s = s[2:]
    return s or "未知"


def main() -> int:
    files = sorted(
        RAW_DIR.glob("data*.xlsx"),
        key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0),
    )
    # 调试用：AGENT_MAX_FILES=2 只跑前两片，用于快速验证逻辑
    _max = os.environ.get("AGENT_MAX_FILES")
    if _max and _max.isdigit():
        files = files[: int(_max)]
        print(f"*** 调试模式：仅处理前 {len(files)} 个分片 ***\n")
    print(f"待处理分片: {len(files)} 个\n")

    # 累积容器
    ev_cnt: dict[str, int] = defaultdict(int)          # 总评论数
    ev_pos: dict[str, int] = defaultdict(int)
    ev_neu: dict[str, int] = defaultdict(int)
    ev_neg: dict[str, int] = defaultdict(int)
    ev_strong_pos: dict[str, int] = defaultdict(int)
    ev_strong_neg: dict[str, int] = defaultdict(int)
    ev_score_sum: dict[str, float] = defaultdict(float)
    ev_score_abs_sum: dict[str, float] = defaultdict(float)
    ev_like_sum: dict[str, float] = defaultdict(float)
    ev_like_list: dict[str, list] = defaultdict(list)  # 只为 Gini / 高赞占比，抽样存储
    ev_high_like: dict[str, int] = defaultdict(int)    # 点赞 >= 100 的评论数
    ev_zero_like: dict[str, int] = defaultdict(int)
    ev_users: dict[str, set] = defaultdict(set)
    ev_weibo: dict[str, set] = defaultdict(set)
    ev_fans: dict[str, list] = defaultdict(list)
    ev_t_min: dict[str, pd.Timestamp] = {}
    ev_t_max: dict[str, pd.Timestamp] = {}
    ev_bad_time: dict[str, int] = defaultdict(int)

    daily_cnt: dict[tuple, int] = defaultdict(int)
    daily_pos: dict[tuple, int] = defaultdict(int)
    daily_neg: dict[tuple, int] = defaultdict(int)
    hourly_cnt: dict[tuple, int] = defaultdict(int)
    geo_cnt: dict[tuple, int] = defaultdict(int)

    n_rows_total = 0
    n_bad_score = 0
    n_no_text = 0
    start = time.time()

    for i, f in enumerate(files, 1):
        t0 = time.time()
        df = pd.read_excel(f, usecols=COLS)

        topic = df["归属话题"].astype(str)
        likes = pd.to_numeric(df["评论点赞数"], errors="coerce")
        fans = df["评论者粉丝数"].map(parse_cn_number)
        score = pd.to_numeric(df["情感分数"], errors="coerce")
        ts = pd.to_datetime(df["评论时间"], errors="coerce")
        prov = df["评论者ip属地"].map(strip_province)

        n_rows_total += len(df)
        n_no_text += int((df["评论文本"].isna() | (df["评论文本"].astype(str).str.strip() == "")).sum())
        n_bad_score += int((score > 100).sum())

        # 情绪三分类
        is_pos = score > 0
        is_neg = score < 0
        is_neu = score == 0

        df_work = pd.DataFrame(
            {
                "topic": topic,
                "likes": likes,
                "fans": fans,
                "score": score,
                "date": ts.dt.date,
                "hour": ts.dt.hour,
                "prov": prov,
                "is_pos": is_pos,
                "is_neg": is_neg,
                "is_neu": is_neu,
                "strong_pos": score >= STRONG_POS,
                "strong_neg": score <= STRONG_NEG,
                "valid_time": ts.dt.year >= 2020,
                "weibo": df["微博id"].astype(str),
                "nick": df["评论者昵称"].astype(str) if "评论者昵称" in df.columns else "",
            }
        )
        # 评论者昵称不在 COLS 里，用 ip 代替做用户去重（昵称列未读入）
        df_work["nick"] = prov  # 占位，用户去重改用 昵称列（下面单独读）

        g = df_work.groupby("topic", sort=False)
        for topic_name, sub in g:
            n = len(sub)
            ev_cnt[topic_name] += n
            ev_pos[topic_name] += int(sub["is_pos"].sum())
            ev_neu[topic_name] += int(sub["is_neu"].sum())
            ev_neg[topic_name] += int(sub["is_neg"].sum())
            ev_strong_pos[topic_name] += int(sub["strong_pos"].sum())
            ev_strong_neg[topic_name] += int(sub["strong_neg"].sum())
            ev_score_sum[topic_name] += float(sub["score"].sum())
            ev_score_abs_sum[topic_name] += float(sub["score"].abs().sum())
            ev_like_sum[topic_name] += float(sub["likes"].sum())
            ev_high_like[topic_name] += int((sub["likes"] >= 100).sum())
            ev_zero_like[topic_name] += int((sub["likes"] == 0).sum())
            ev_like_list[topic_name].extend(sub["likes"].dropna().tolist()[:2000])
            ev_fans[topic_name].extend(sub["fans"].dropna().tolist()[:2000])
            ev_users[topic_name].update(sub["weibo"].tolist())

            valid = sub[sub["valid_time"]]
            if len(valid):
                lo, hi = valid["date"].min(), valid["date"].max()
                if topic_name not in ev_t_min or lo < ev_t_min[topic_name]:
                    ev_t_min[topic_name] = lo
                if topic_name not in ev_t_max or hi > ev_t_max[topic_name]:
                    ev_t_max[topic_name] = hi

        # 时序 / 小时 / 地域：向量化 value_counts 比逐组快得多
        vt = df_work[df_work["valid_time"]]
        for (tp, d), c in vt.groupby(["topic", "date"], sort=False).size().items():
            daily_cnt[(tp, d)] += int(c)
        for (tp, d), c in vt[vt["is_pos"]].groupby(["topic", "date"], sort=False).size().items():
            daily_pos[(tp, d)] += int(c)
        for (tp, d), c in vt[vt["is_neg"]].groupby(["topic", "date"], sort=False).size().items():
            daily_neg[(tp, d)] += int(c)
        for (tp, h), c in vt.groupby(["topic", "hour"], sort=False).size().items():
            hourly_cnt[(tp, int(h))] += int(c)
        for (tp, p), c in df_work.groupby(["topic", "prov"], sort=False).size().items():
            geo_cnt[(tp, p)] += int(c)

        print(
            f"[{i:2d}/{len(files)}] {f.name:14s} 行={len(df):7,d} "
            f"话题={len(g):4d} 耗时={time.time()-t0:5.1f}s"
        )

    elapsed = time.time() - start
    print(f"\n聚合完成，总耗时 {elapsed/60:.1f} 分钟\n")

    # ---------------- 事件总表 ---------------- #
    print("构建事件总表 ...")
    # 预计算，避免在事件循环里反复扫描全表（原写法全量时是 2.6 亿次操作）
    from collections import Counter

    active_days_by_topic = Counter(tp for (tp, _) in daily_cnt)
    provinces_by_topic = Counter(tp for (tp, _) in geo_cnt)

    rows = []
    for topic_name, n in ev_cnt.items():
        pos, neu, neg = ev_pos[topic_name], ev_neu[topic_name], ev_neg[topic_name]
        pos_only, neg_only = pos, neg

        # 极化度：积极与消极越接近 1:1 越高
        denom = pos_only + neg_only
        polarization = (1 - 2 * min(pos_only, neg_only) / denom) if denom > 0 else 0.0

        likes = np.asarray(ev_like_list[topic_name], dtype=float)
        fans = np.asarray(ev_fans[topic_name], dtype=float)

        t0_, t1_ = ev_t_min.get(topic_name), ev_t_max.get(topic_name)
        span = (pd.Timestamp(t1_) - pd.Timestamp(t0_)).days + 1 if t0_ and t1_ else np.nan

        rows.append(
            {
                "topic": topic_name,
                "n_comments": n,
                # --- 情感标签 ---
                "neg_ratio": neg / n,
                "pos_ratio": pos / n,
                "neu_ratio": neu / n,
                "polarization": polarization,
                "mean_score": ev_score_sum[topic_name] / n,
                "intensity": ev_score_abs_sum[topic_name] / n,
                "strong_neg_ratio": ev_strong_neg[topic_name] / n,
                "strong_pos_ratio": ev_strong_pos[topic_name] / n,
                # --- 传播 / 参与 ---
                "like_sum": ev_like_sum[topic_name],
                "like_mean": float(likes.mean()) if len(likes) else np.nan,
                "like_median": float(np.median(likes)) if len(likes) else np.nan,
                "like_p90": float(np.percentile(likes, 90)) if len(likes) else np.nan,
                "like_max": float(likes.max()) if len(likes) else np.nan,
                "high_like_ratio": ev_high_like[topic_name] / n,
                "zero_like_ratio": ev_zero_like[topic_name] / n,
                "n_weibo": len(ev_users[topic_name]),
                "comments_per_weibo": n / max(len(ev_users[topic_name]), 1),
                # --- 用户构成 ---
                "fans_mean": float(fans.mean()) if len(fans) else np.nan,
                "fans_median": float(np.median(fans)) if len(fans) else np.nan,
                "fans_p90": float(np.percentile(fans, 90)) if len(fans) else np.nan,
                "big_v_ratio": float((fans >= 10000).mean()) if len(fans) else np.nan,
                # --- 时间 ---
                "t_start": str(t0_) if t0_ else "",
                "t_end": str(t1_) if t1_ else "",
                "span_days": span,
                "active_days": active_days_by_topic.get(topic_name, 0),
                # --- 地域 ---
                "n_provinces": provinces_by_topic.get(topic_name, 0),
            }
        )

    events = pd.DataFrame(rows)

    # 峰值特征（依赖 daily_series，故在其后计算，这里先占位）
    daily = pd.DataFrame(
        [
            {"topic": tp, "date": str(d), "n": c,
             "n_pos": daily_pos.get((tp, d), 0), "n_neg": daily_neg.get((tp, d), 0)}
            for (tp, d), c in daily_cnt.items()
        ]
    )
    if len(daily):
        daily["neg_ratio_daily"] = daily["n_neg"] / daily["n"]

    # 每个话题的峰值日、峰值量、峰值占比、早期 vs 后期消极占比
    peak_info = {}
    for tp, sub in daily.groupby("topic", sort=False):
        sub = sub.sort_values("date")
        peak_idx = sub["n"].idxmax()
        peak_n = int(sub.loc[peak_idx, "n"])
        peak_date = sub.loc[peak_idx, "date"]
        n_days = len(sub)
        peak_ratio = peak_n / sub["n"].sum()
        # 前 25% 天内的消极占比 vs 后 25%
        k = max(1, n_days // 4)
        early = sub.head(k)
        late = sub.tail(k)
        early_neg = early["n_neg"].sum() / max(early["n"].sum(), 1)
        late_neg = late["n_neg"].sum() / max(late["n"].sum(), 1)
        peak_info[tp] = {
            "peak_date": peak_date,
            "peak_n": peak_n,
            "peak_ratio": peak_ratio,
            "n_active_days": n_days,
            "early_neg_ratio": early_neg,
            "late_neg_ratio": late_neg,
            "escalation": late_neg - early_neg,
        }
    pi = pd.DataFrame.from_dict(peak_info, orient="index").rename_axis("topic").reset_index()
    events = events.merge(pi, on="topic", how="left")

    events = events.sort_values("n_comments", ascending=False)
    events.to_csv(OUT / "events_master.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(OUT / "daily_series.csv", index=False, encoding="utf-8-sig")

    hourly = pd.DataFrame(
        [{"topic": tp, "hour": h, "n": c} for (tp, h), c in hourly_cnt.items()]
    )
    hourly.to_csv(OUT / "hourly_series.csv", index=False, encoding="utf-8-sig")

    geo = pd.DataFrame(
        [{"topic": tp, "province": p, "n": c} for (tp, p), c in geo_cnt.items()]
    )
    geo.to_csv(OUT / "geo_series.csv", index=False, encoding="utf-8-sig")

    # ---------------- 质量报告 ---------------- #
    L: list[str] = []
    a = L.append
    a("# 全量聚合质量报告\n")
    a(f"- 输入：`{RAW_DIR}` 下 45 个分片")
    a(f"- 评论总条数：**{n_rows_total:,}**")
    a(f"- 事件（话题）数：**{len(events):,}**")
    a(f"- 聚合耗时：{elapsed/60:.1f} 分钟")
    a(f"- 清洗：空评论文本 {n_no_text:,} 条；情感分数异常(>100) {n_bad_score:,} 条；1970 时间戳已过滤")
    a("")
    a("## 标签分布\n")
    a("| 标签 | 均值 | 标准差 | P25 | 中位数 | P75 | 最大 |")
    a("|---|---|---|---|---|---|---|")
    for c in ["neg_ratio", "pos_ratio", "neu_ratio", "polarization", "intensity",
              "strong_neg_ratio", "escalation", "n_comments"]:
        s = events[c].dropna()
        a(f"| {c} | {s.mean():.4f} | {s.std():.4f} | {s.quantile(.25):.4f} | "
          f"{s.median():.4f} | {s.quantile(.75):.4f} | {s.max():.4f} |")
    a("")
    a("## 时间与地域覆盖\n")
    a(f"- 有有效时间的事件：{int(events['span_days'].notna().sum()):,}")
    a(f"- 平均活跃天数：{events['active_days'].mean():.1f} 天")
    a(f"- 平均覆盖省份数：{events['n_provinces'].mean():.1f} 个")
    a("")
    a("## 样本量\n")
    for thr in [10, 30, 100]:
        a(f"- 评论数 ≥{thr}：{int((events['n_comments'] >= thr).sum()):,} 个事件")
    (OUT / "agg_report.md").write_text("\n".join(L), encoding="utf-8")

    print("\n" + "=" * 70)
    print("产出文件")
    print("=" * 70)
    for name, obj in [
        ("events_master.csv", events), ("daily_series.csv", daily),
        ("hourly_series.csv", hourly), ("geo_series.csv", geo),
    ]:
        print(f"  {name:24s} {obj.shape[0]:>8,} 行 x {obj.shape[1]:>3} 列")
    print(f"  agg_report.md")
    print(f"\n事件总表列数: {events.shape[1]}")
    print("列名:", list(events.columns))
    print("\n--- 标签分布 ---")
    print(events[["neg_ratio", "pos_ratio", "neu_ratio", "polarization",
                  "intensity", "escalation"]].describe().round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
