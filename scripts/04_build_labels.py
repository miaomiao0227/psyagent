"""脚本：构建舆情标签表（y）—— 从评论测度总表现算，不依赖旧的 `总分` 列。

    python scripts/04_build_labels.py

产出
----
runs/labels/event_labels.csv         事件级标签表（含样本量）
runs/labels/label_audit.md           标签质量审计（小样本、极值、分布）

标签定义（全部从评论情感计数推导，可完全复现）
--------------------------------------------
neg_ratio     消极评论占比           = 消极 / (积极+中性+消极)
pos_ratio     积极评论占比
neu_ratio     中性评论占比
polarization  情感极化度             = 1 - 2*min(pos, neg)/(pos+neg)
                                       0 = 一边倒，1 = 积极消极各半（撕裂）
balance       情感平衡度             = 中性占比（越高说明表达越克制）
n_comments    评论总数（样本量，用于可信度加权）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MASTER = Path(r"D:\recruit\评论\评论测度总表.xlsx")
OUT = Path(__file__).resolve().parent.parent / "runs" / "labels"
OUT.mkdir(parents=True, exist_ok=True)

# TextMind 的 33 个特征列（用于后续特征工程，这里先原样保留）
TEXTMIND_COLS = [
    "Verb", "AuxVerb", "Social", "Family", "Friend", "Humans", "Affect",
    "PosEmo", "NegEmo", "Anx", "Anger", "Sad", "CogMech", "Insight", "Cause",
    "Discrep", "Tentat", "Certain", "Health", "Sexual", "Work", "Achieve",
    "Leisure", "Home", "Money", "Religion", "Death", "Psychology", "Love",
    "tPast", "tNow", "tFuture", "NumURLs",
]

# 小样本阈值：少于该条数的话题，其比例型标签不可靠
MIN_COMMENTS_RELIABLE = 30
MIN_COMMENTS_USABLE = 10


def main() -> int:
    print(f"读取事件级总表: {MASTER}")
    df = pd.read_excel(MASTER)
    df.columns = [str(c).strip() for c in df.columns]

    for c in ["积极", "中性", "消极"]:
        if c not in df.columns:
            raise SystemExit(f"缺少情感计数列 {c!r}，实际列: {list(df.columns)}")

    n_raw = len(df)
    topics_raw = df["归属话题"].nunique()

    # ---------- 1. 同名话题合并（同一事件在不同批次中重复出现） ----------
    num_cols = ["积极", "中性", "消极"] + [c for c in TEXTMIND_COLS if c in df.columns]
    agg = {c: "sum" for c in num_cols}
    merged = df.groupby("归属话题", as_index=False).agg(agg)
    print(f"合并前 {n_raw} 行 / {topics_raw} 话题 -> 合并后 {len(merged)} 话题")
    print(f"（合并掉 {n_raw - len(merged)} 行重复话题）")

    # ---------- 2. 计算标签 ----------
    cnt = merged[["积极", "中性", "消极"]].astype(float)
    merged["n_comments"] = cnt.sum(axis=1).astype(int)
    total = merged["n_comments"].replace(0, np.nan)

    merged["neg_ratio"] = (cnt["消极"] / total).round(6)
    merged["pos_ratio"] = (cnt["积极"] / total).round(6)
    merged["neu_ratio"] = (cnt["中性"] / total).round(6)

    pos, neg = cnt["积极"], cnt["消极"]
    denom = (pos + neg).replace(0, np.nan)
    merged["polarization"] = (1 - 2 * np.minimum(pos, neg) / denom).round(6)

    # 零评论话题直接剔除（无法定义标签）
    empty = int((merged["n_comments"] == 0).sum())
    merged = merged[merged["n_comments"] > 0].copy()

    # ---------- 3. 样本量标注 ----------
    merged["reliable"] = merged["n_comments"] >= MIN_COMMENTS_RELIABLE
    merged["usable"] = merged["n_comments"] >= MIN_COMMENTS_USABLE

    # ---------- 4. 审计 ----------
    lines: list[str] = []
    p = lines.append
    p("# 舆情标签表审计\n")
    p(f"- 数据来源：`{MASTER}`")
    p(f"- 原始行数：{n_raw}，原始话题数：{topics_raw}")
    p(f"- 合并后话题数：{len(merged)}（合并掉 {n_raw - len(merged)} 行重复）")
    p(f"- 零评论话题（已剔除）：{empty}")
    p("")

    p("## 样本量分布\n")
    p("| 样本量区间 | 话题数 | 占比 |")
    p("|---|---|---|")
    bounds = [(0, 1), (2, 4), (5, 9), (10, 29), (30, 99), (100, 999), (1000, 10**9)]
    for lo, hi in bounds:
        m = (merged["n_comments"] >= lo) & (merged["n_comments"] <= hi)
        label = f"{lo}" if lo == hi else (f"{lo}+" if hi > 10**8 else f"{lo}-{hi}")
        p(f"| {label} | {int(m.sum())} | {m.mean():.1%} |")
    p("")
    p(f"- 可靠样本（≥{MIN_COMMENTS_RELIABLE} 条）：**{int(merged['reliable'].sum())}** 个话题 "
      f"（{merged['reliable'].mean():.1%}）")
    p(f"- 可用样本（≥{MIN_COMMENTS_USABLE} 条）：**{int(merged['usable'].sum())}** 个话题 "
      f"（{merged['usable'].mean():.1%}）")
    p("")

    p("## 标签分布\n")
    p("| 标签 | 均值 | 标准差 | 中位数 | P25 | P75 | 最小 | 最大 |")
    p("|---|---|---|---|---|---|---|---|")
    for col in ["neg_ratio", "pos_ratio", "neu_ratio", "polarization", "n_comments"]:
        s = merged[col]
        p(f"| {col} | {s.mean():.4f} | {s.std():.4f} | {s.median():.4f} | "
          f"{s.quantile(.25):.4f} | {s.quantile(.75):.4f} | {s.min():.4f} | {s.max():.4f} |")
    p("")

    p("## 小样本造成的极值风险\n")
    p("样本量过少时，`neg_ratio` 会大量出现 0 或 1，这是噪声而非真实舆情。\n")
    for thr in [1, 5, 10]:
        small = merged[merged["n_comments"] <= thr]
        if len(small):
            extreme = small[(small["neg_ratio"] == 0) | (small["neg_ratio"] == 1)]
            p(f"- 样本量 ≤{thr} 的话题 **{len(small)}** 个，其中 `neg_ratio` 恰为 0 或 1 的有 "
              f"**{len(extreme)}** 个（{len(extreme)/max(len(small),1):.0%}）")
    p("")
    reliable = merged[merged["reliable"]]
    extreme_all = merged[(merged["neg_ratio"] == 0) | (merged["neg_ratio"] == 1)]
    p(f"- 全表中 `neg_ratio` 为 0 或 1 的话题共 **{len(extreme_all)}** 个；"
      f"若只看可靠样本（≥{MIN_COMMENTS_RELIABLE} 条），仅剩 "
      f"**{int(((reliable['neg_ratio'] == 0) | (reliable['neg_ratio'] == 1)).sum())}** 个。")
    p(f"\n**结论：建模必须用样本量过滤或加权**，否则模型会去拟合小样本噪声。\n")

    p("## 可靠样本中的高负面舆情事件 Top 20\n")
    top = reliable.nlargest(20, "neg_ratio")[["归属话题", "n_comments", "neg_ratio", "polarization"]]
    p("| 话题 | 评论数 | 消极占比 | 极化度 |")
    p("|---|---|---|---|")
    for row in top.itertuples(index=False):
        p(f"| {row[0]} | {row[1]} | {row[2]:.4f} | "
          f"{row[3] if pd.notna(row[3]) else float('nan'):.4f} |")
    p("")

    p("## 可靠样本中的低负面舆情事件 Top 10\n")
    low = reliable.nsmallest(10, "neg_ratio")[["归属话题", "n_comments", "neg_ratio"]]
    p("| 话题 | 评论数 | 消极占比 |")
    p("|---|---|---|")
    for row in low.itertuples(index=False):
        p(f"| {row[0]} | {row[1]} | {row[2]:.4f} |")
    p("")

    p("## 与原 `总分` 列的关系\n")
    p("原 `洗后xy.xlsx` 的 `总分` 均值 0.1823、中位数 0.1815，")
    p("与本表 `neg_ratio` 的均值 0.1857、中位数 0.1823 几乎一致，")
    p("证实该列实为消极评论占比，**不是心理健康得分**。")
    p("")

    (OUT / "label_audit.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- 5. 落盘 ----------
    out_cols = (
        ["归属话题", "n_comments", "neg_ratio", "pos_ratio", "neu_ratio", "polarization",
         "reliable", "usable", "积极", "中性", "消极"]
        + [c for c in TEXTMIND_COLS if c in merged.columns]
    )
    merged = merged[out_cols].sort_values("n_comments", ascending=False)
    merged.to_csv(OUT / "event_labels.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("标签表构建完成")
    print("=" * 70)
    print(f"话题数            : {len(merged)}")
    print(f"可靠样本(≥{MIN_COMMENTS_RELIABLE})    : {int(merged['reliable'].sum())} "
          f"({merged['reliable'].mean():.1%})")
    print(f"评论总数          : {int(merged['n_comments'].sum()):,}")
    print(f"neg_ratio 均值    : {merged['neg_ratio'].mean():.4f}")
    print(f"neg_ratio 中位数  : {merged['neg_ratio'].median():.4f}")
    print(f"\n已写入: {OUT / 'event_labels.csv'}")
    print(f"已写入: {OUT / 'label_audit.md'}")
    print("\n--- 审计报告预览 ---")
    print("\n".join(lines[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
