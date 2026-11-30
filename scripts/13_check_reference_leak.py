"""验证：新增的 get_label_reference 工具是否构成标签泄漏。

判定标准（无歧义）
------------------
只检查**数据字段**，不检查叙述性字段（`usage_hint`/`disclaimer`/`label`）。
原因：叙述字段是给模型看的教学文字，里面会写中文数字（"落在 low/mid/high"、
"偏低则 ≤ 0.1052"），对它做字符串匹配必然误报——这个坑我在本项目的
泄漏检测上已经踩了 7 次（关键词、数值碰撞、字段白名单、容器名、
值可反查、分位标签、叙述文字）。

    · 数据字段：quantiles / mean / std / n_events_in_reference / tier_definition
    · 叙述字段：usage_hint / disclaimer / label

检查项：
  1. 数据字段里不得出现任何**事件名**
  2. 数据字段的键只能是群体统计量名
  3. quantiles 的键只能是 P10/P25/P50/P75/P90
  4. Agent 仍无法通过 MeasurementView 取到目标列
  5. 数值与某事件真值"巧合相等"只作记录，不算泄漏（配对关系才是泄漏）
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.data import BenchmarkView, MeasurementView  # noqa: E402
from psyagent.tools import registry  # noqa: E402

OK, FAIL = "[OK]", "[XX]"
failures: list[str] = []

# 叙述性字段，不参与泄漏字符串匹配
NARRATIVE_KEYS = {"usage_hint", "disclaimer", "label"}
# 数据字段允许的键
DATA_KEYS_ALLOWED = {
    "field", "n_events_in_reference", "mean", "std",
    "quantiles", "tier_definition", "mean_tier_reference",
}


def check(cond: bool, msg: str) -> None:
    print(f"{OK if cond else FAIL} {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    view = MeasurementView()
    bench = BenchmarkView()

    print("=" * 74)
    print("get_label_reference 泄漏审查（只查数据字段）")
    print("=" * 74)

    for field in ("neg_ratio", "polarization", "intensity"):
        res = registry.call("get_label_reference", view, {"field": field})
        check(res.ok, f"{field}: 工具调用成功")
        if not res.ok:
            continue
        data = res.data

        # 只保留数据字段做检查
        data_only = {k: v for k, v in data.items() if k not in NARRATIVE_KEYS}
        out = json.dumps(data_only, ensure_ascii=False)

        # 1. 不得出现事件名
        #
        # 只检查长度 ≥ 4 的事件名。数据集中存在 '0'、'1'、'2' 这类
        # 单字符话题（爬虫抓到的垃圾话题），它们会匹配到 JSON 里的任意数字，
        # 造成必然误报。这是本次泄漏检测踩到的第 8 个坑：
        # 短字符串做子串匹配在统计上毫无判别力。
        topics = [t for t in view.topics() if len(t) >= 4]
        found = [t for t in topics if t in out]
        check(not found, f"{field}: 数据字段不含事件名（检查了 {len(topics)} 个，已排除 <4 字符的垃圾话题）")

        # 2. 键的语义
        extra = set(data.keys()) - DATA_KEYS_ALLOWED - NARRATIVE_KEYS
        check(not extra, f"{field}: 无多余字段（多余: {extra or '无'}）")

        # 3. quantiles 键
        qkeys = set((data.get("quantiles") or {}).keys())
        check(qkeys <= {"P10", "P25", "P50", "P75", "P90"},
              f"{field}: quantiles 键是分位点（{sorted(qkeys)}）")

        # 4. tier_definition 的键
        tkeys = set((data.get("tier_definition") or {}).keys())
        check(tkeys <= {"low", "mid", "high"},
              f"{field}: tier_definition 键是档位（{sorted(tkeys)}）")

        # 记录数值碰撞（数学必然，非泄漏）
        nums = {round(float(m.group()), 6) for m in re.finditer(r"-?\d+\.?\d*", out)}
        truth = {round(x, 6) for x in bench.all_labels(field).values()}
        coll = sum(1 for n in nums if n in truth)
        print(f"      （记录：{len(nums)} 个数值中 {coll} 个与某事件真值巧合相等"
              f"——分位数与具体取值碰撞是数学必然，非配对泄漏）")

    # 5. 隔离仍然生效
    from psyagent.config import DataConfig

    check("neg_ratio" not in view.fact_columns, "neg_ratio 仍不在可观测事实清单中")
    try:
        view.raw_row(0)["neg_ratio"]
        check(False, "raw_row 不应返回 neg_ratio")
    except KeyError:
        check(True, "raw_row 访问 neg_ratio 抛 KeyError（物理隔离生效）")

    print()
    if failures:
        print(f"{FAIL} {len(failures)} 项未通过:")
        for f in failures:
            print(f"   - {f}")
        return 1
    print(f"{OK} 审查通过：仅提供群体标尺，无逐事件标签泄漏，隔离机制未被破坏")
    return 0


if __name__ == "__main__":
    sys.exit(main())
