"""全量数据摸底：45 个分片文件的规模、话题数、时间跨度、字段完整性。

输出 runs/profile/raw_profile.json 与一份可读摘要。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

RAW_DIR = Path(r"D:\recruit\data")
OUT_DIR = Path(__file__).resolve().parent.parent / "runs" / "profile"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("data*.xlsx"), key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0))
print(f"发现 {len(files)} 个分片文件\n")

total_rows = 0
topics: set[str] = set()
t_min, t_max = None, None
col_sum: dict[str, int] = {}
rows_per_file: dict[str, int] = {}
start = time.time()

for i, f in enumerate(files, 1):
    t0 = time.time()
    df = pd.read_excel(f, usecols=["归属话题", "评论时间", "评论文本", "评论点赞数", "评论者ip属地"])
    n = len(df)
    total_rows += n
    rows_per_file[f.name] = n

    topics.update(df["归属话题"].dropna().astype(str).unique().tolist())

    ts = pd.to_datetime(df["评论时间"], errors="coerce").dropna()
    if len(ts):
        lo, hi = ts.min(), ts.max()
        t_min = lo if t_min is None else min(t_min, lo)
        t_max = hi if t_max is None else max(t_max, hi)

    for c in df.columns:
        col_sum[c] = col_sum.get(c, 0) + int(df[c].notna().sum())

    print(
        f"[{i:2d}/{len(files)}] {f.name:14s} 行={n:7,d} 话题累计={len(topics):5d} "
        f"耗时={time.time()-t0:5.1f}s"
    )

elapsed = time.time() - start
summary = {
    "n_files": len(files),
    "total_rows": total_rows,
    "n_topics": len(topics),
    "time_min": str(t_min),
    "time_max": str(t_max),
    "span_days": int((t_max - t_min).days) + 1 if t_min is not None else None,
    "rows_per_file": rows_per_file,
    "nonnull_per_column": col_sum,
    "elapsed_seconds": round(elapsed, 1),
}

(OUT_DIR / "raw_profile.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
(OUT_DIR / "topics.txt").write_text("\n".join(sorted(topics)), encoding="utf-8")

print("\n" + "=" * 70)
print("全量摸底结果")
print("=" * 70)
print(f"分片文件数      : {len(files)}")
print(f"评论总条数      : {total_rows:,}")
print(f"不同话题(事件)数: {len(topics):,}")
print(f"时间跨度        : {t_min}  ~  {t_max}  （{summary['span_days']} 天）")
print(f"总耗时          : {elapsed:.1f}s")
print(f"\n各字段非空合计（占全量比例）:")
for c, v in sorted(col_sum.items(), key=lambda kv: -kv[1]):
    print(f"  {c:14s} {v:>10,d}  {v/total_rows:6.1%}")
print(f"\n已写入: {OUT_DIR / 'raw_profile.json'}")
print(f"已写入: {OUT_DIR / 'topics.txt'}（全部话题名，供后续构造事件指标）")
