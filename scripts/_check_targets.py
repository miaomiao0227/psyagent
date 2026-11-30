"""快速检查：各候选目标的信号强度，决定基线模型预测什么。

只做相关性分析（不依赖 sklearn），用于选出"有真实信号可学"的目标变量。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

EVENTS = Path(__file__).resolve().parent.parent / "runs" / "agg" / "events_master.csv"

FACT_FIELDS = [
    "n_comments", "like_sum", "like_mean", "like_median", "like_p90", "like_max",
    "high_like_ratio", "zero_like_ratio", "n_weibo", "comments_per_weibo",
    "fans_mean", "fans_median", "fans_p90", "big_v_ratio",
    "span_days", "active_days", "peak_ratio", "n_active_days", "n_provinces",
]
TARGETS = [
    "neg_ratio", "polarization", "intensity",
    "strong_neg_ratio", "strong_pos_ratio", "escalation", "mean_score",
]

df = pd.read_csv(EVENTS)
print(f"事件数: {len(df):,}   特征数: {len(FACT_FIELDS)}   候选目标: {len(TARGETS)}")

# 样本量与可靠性
print(f"\n可靠样本(>=30条评论): {(df['n_comments'] >= 30).sum():,}")
sub = df[df["n_comments"] >= 30].copy()

# 缺失情况
print("\n=== 特征缺失率 ===")
for f in FACT_FIELDS:
    na = sub[f].isna().mean()
    if na > 0:
        print(f"  {f:22s} 缺失 {na:.1%}")

# 偏度（决定要不要 log 变换）
print("\n=== 特征偏度（>2 建议 log1p）===")
for f in FACT_FIELDS:
    s = pd.to_numeric(sub[f], errors="coerce").dropna()
    if len(s) > 10:
        sk = float(s.skew())
        flag = " <-- 高度右偏" if sk > 2 else ""
        print(f"  {f:22s} skew={sk:8.2f}{flag}")

# 各目标与特征的相关系数
print("\n" + "=" * 78)
print("各候选目标的信号强度（与 19 个事实字段的最大 |相关系数|）")
print("=" * 78)
rows = []
for t in TARGETS:
    if t not in sub.columns:
        continue
    y = pd.to_numeric(sub[t], errors="coerce")
    cors = {}
    for f in FACT_FIELDS:
        x = pd.to_numeric(sub[f], errors="coerce")
        m = x.notna() & y.notna()
        if m.sum() > 50 and x[m].std() > 0 and y[m].std() > 0:
            cors[f] = float(np.corrcoef(x[m], y[m])[0, 1])
    if not cors:
        continue
    top = sorted(cors.items(), key=lambda kv: -abs(kv[1]))[:4]
    rows.append((t, y.std(), top))

print(f"{'目标':18s} {'标准差':>8s}  最强的四个相关特征")
print("-" * 78)
for t, sd, top in rows:
    s = "  ".join(f"{f}={v:+.3f}" for f, v in top)
    print(f"{t:18s} {sd:8.4f}  {s}")

# 特别看 neg_ratio 的完整相关排序
print("\n" + "=" * 78)
print("neg_ratio 与全部特征的相关系数（完整排序）")
print("=" * 78)
y = pd.to_numeric(sub["neg_ratio"], errors="coerce")
full = {}
for f in FACT_FIELDS:
    x = pd.to_numeric(sub[f], errors="coerce")
    m = x.notna() & y.notna()
    if m.sum() > 50 and x[m].std() > 0:
        full[f] = float(np.corrcoef(x[m], y[m])[0, 1])
for f, v in sorted(full.items(), key=lambda kv: -abs(kv[1])):
    bar = "#" * int(abs(v) * 50)
    print(f"  {f:22s} {v:+.4f}  {bar}")
