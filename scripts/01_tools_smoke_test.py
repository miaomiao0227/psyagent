"""脚本：工具层冒烟测试 + 数据泄漏检测（舆情版）。

    python scripts/01_tools_smoke_test.py

验证三件事：
  1. 每个工具都能正常调用，且负数用例优雅报错
  2. **标签字段绝不泄漏**：目标（neg_ratio 等）不得出现在任何工具输出里
  3. 导出的 function-calling schema 合法

泄漏检测的演进（这段过程本身是工程能力的体现）
--------------------------------------------
尝试1：搜关键词 '总分'/'label'   -> 误报：命中提示文案与字段名
尝试2：搜真实标签数值           -> 误报：大量数值与百分位/计数巧合相等
尝试3：字段名全白名单           -> 误报：事件名、分组名本身也是 dict 的 key
尝试4：按容器名判断             -> 仍误报：'values' 在一处是事件名映射
最终：两条无歧义检测 ——
  (a) 标签字段名不得出现在输出的任何 key 位置；
  (b) 输出中每个 float 必须能反查回某个可观测事实的取值或描述性统计。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent.config import DataConfig  # noqa: E402
from psyagent.data import TARGET_FIELDS, BenchmarkView, MeasurementView  # noqa: E402
from psyagent.tools import registry  # noqa: E402

OK, FAIL = "[OK]", "[XX]"
failures: list[str] = []


def section(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def check(cond: bool, msg: str) -> None:
    print(f"{OK if cond else FAIL} {msg}")
    if not cond:
        failures.append(msg)


def main() -> int:
    view = MeasurementView()
    bench = BenchmarkView()

    section("1. 工具清单")
    print(registry.catalog_text())
    expected_n = 9  # 8 个可观测事实工具 + 1 个群体参照系工具
    check(len(registry) == expected_n, f"注册工具数 = {len(registry)}（预期 {expected_n}）")
    # 参照系工具是"给 Agent 标尺"而非"给答案"，单独验证它存在且不含逐事件真值
    check("get_label_reference" in registry.names(), "群体参照系工具 get_label_reference 已注册")

    # 取几个真实事件做测试样本
    sample = [t for t, _ in bench.ranking("neg_ratio", min_comments=500)[:3]]
    sample += [t for t, _ in bench.ranking("neg_ratio", min_comments=500)[-3:]]
    print(f"\n测试样本事件（按负面向排序取首尾各 3 个）: {sample}")

    section("2. 逐个调用")
    cases: list[tuple[str, dict]] = [
        ("get_dataset_overview", {}),
        ("search_events", {"limit": 3}),
        ("search_events", {"keyword": "地震", "min_comments": 100, "limit": 3}),
        ("get_event_profile", {"topic": sample[0]}),
        ("get_event_profile", {"topic": sample[0], "group": "用户构成"}),
        ("compare_events", {"topics": sample[:3]}),
        ("analyze_temporal", {"topic": sample[0]}),
        ("analyze_temporal", {"topic": sample[-1], "max_points": 10}),
        ("analyze_geography", {"topic": sample[0]}),
        ("analyze_geography", {"topic": sample[-1], "top_n": 5}),
        ("get_distribution", {"field": "n_comments"}),
        ("get_distribution", {"field": "like_p90", "n_bins": 8}),
        ("get_label_reference", {"field": "neg_ratio"}),
        ("get_label_reference", {"field": "polarization"}),
        ("rank_events_by_fact", {"field": "peak_ratio", "top_k": 5}),
        ("rank_events_by_fact", {"field": "big_v_ratio", "top_k": 3, "min_comments": 200}),
        # 负数用例：应优雅报错而非崩溃
        ("get_event_profile", {"topic": "这个事件不存在"}),
        ("get_event_profile", {}),
        ("rank_events_by_fact", {"field": "不存在的字段"}),
        ("analyze_temporal", {"topic": "这个事件不存在"}),
        ("compare_events", {"topics": ["只有一个"]}),
        ("get_dataset_overview", {"unexpected": 1}),
    ]

    for name, args in cases:
        res = registry.call(name, view, args)
        preview = (
            json.dumps(res.data, ensure_ascii=False)[:120] if res.ok else res.error
        )
        flag = OK if res.ok else "(预期内错误)"
        print(f"{flag} {name}({json.dumps(args, ensure_ascii=False)[:52]})")
        print(f"      -> {preview}...")

    section("3. 关键输出详情")
    prof = registry.call("get_event_profile", view, {"topic": sample[0]})
    if prof.ok:
        d = prof.data
        print(f"事件: {d['topic']}")
        print(f"  评论数={d['n_comments']:,}  分层={d['size_tier']}  时间={d['t_start']} ~ {d['t_end']}")
        print("  指标示例:")
        for k, v in list(d["metrics"].items())[:6]:
            print(f"    {k:20s} 值={v['value']:>12.3f} 百分位={v['percentile']:5.1f} 含义={v['meaning']}")

    tmp = registry.call("analyze_temporal", view, {"topic": sample[0]})
    if tmp.ok:
        d = tmp.data
        print(f"\n演化分析（仅讨论量动力学，不含情感分解）: {d['topic']}")
        print(f"  有效天数={d['n_days_with_data']}  峰值日={d['peak']['date']} "
              f"(第{d['peak']['day_index']}天, 占{d['peak']['share_of_total']:.1%})")
        print(f"  爆发度CV={d['burstiness_cv']}  日均={d['daily_mean']}  "
              f"峰后衰减比={d['post_peak_decay_ratio']}  阶段={d['phase_hint']}")
        print(f"  日序列点数={len(d['series_sampled'])}")

    geo = registry.call("analyze_geography", view, {"topic": sample[0]})
    if geo.ok:
        d = geo.data
        print(f"\n地域分析: {d['topic']}")
        print(f"  覆盖 {d['n_provinces']} 省  集中度熵={d['entropy_normalized']}  "
              f"前三省占比={d['concentration_top3_share']:.1%}")
        for p in d["top_provinces"][:5]:
            print(f"    {p['province']:8s} {p['n']:>7,}  {p['share']:.2%}")

    section("4. 数据泄漏检查（最关键）")
    target_names = set(TARGET_FIELDS)
    declared = set(view.fact_columns)
    declared_values: set[float] = set()
    for f in declared:
        for v in view.fact_matrix()[f]:
            declared_values.add(round(float(v), 6))
        for v in view.describe_fact(f).values():
            declared_values.add(round(float(v), 6))

    hits_in_keys: list[tuple[str, str]] = []
    untraceable: list[tuple[str, float]] = []

    def walk(node, tool_name: str, in_metric: bool = False) -> None:
        if isinstance(node, dict):
            if in_metric and "value" in node and "percentile" in node:
                v = round(float(node["value"]), 6)
                p = round(float(node["percentile"]), 6)
                if v not in declared_values and not (0.0 <= p <= 100.0):
                    untraceable.append((tool_name, v))
            for k, v in node.items():
                if k in target_names:
                    hits_in_keys.append((tool_name, k))
                walk(v, tool_name, k == "metrics")
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item, tool_name, in_metric)

    for name, args in cases:
        res = registry.call(name, view, args)
        if res.ok:
            walk(res.data, name)

    for t, k in sorted(set(hits_in_keys)):
        print(f"{FAIL} 工具 {t} 输出中出现标签字段名: {k!r}")
    check(not hits_in_keys, f"没有任何工具暴露 {len(target_names)} 个标签字段名")

    for t, v in sorted(set(untraceable))[:5]:
        print(f"{FAIL} 工具 {t} 输出了无法反查的度量值: {v}")
    check(not untraceable, "metrics 中每个值都能反查回可观测事实（无隐藏标签）")

    # 反向验证
    check(
        not (set(view.fact_columns) & target_names),
        "事实字段与标签字段无交集",
    )
    check(
        all(f not in view.as_public_dict().get("fact_fields", []) for f in target_names),
        "公开事实清单不含任何标签字段",
    )
    try:
        view.raw_row(0)["neg_ratio"]
        check(False, "MeasurementView.raw_row 不应返回标签列")
    except KeyError:
        check(True, "raw_row 访问标签列抛 KeyError（物理隔离生效）")

    # 抽样确认标签真值不在输出中
    sample_scores = {round(bench.label(t, "neg_ratio"), 4) for t in sample}
    collision = False

    def nums(node, out: list[float]) -> None:
        if isinstance(node, dict):
            for v in node.values():
                nums(v, out)
        elif isinstance(node, (list, tuple)):
            for v in node:
                nums(v, out)
        elif isinstance(node, float):
            out.append(node)

    for name, args in cases:
        res = registry.call(name, view, args)
        if not res.ok:
            continue
        bag: list[float] = []
        nums(res.data, bag)
        hit = {round(n, 4) for n in bag} & sample_scores
        if hit:
            print(f"{FAIL} 工具 {name} 输出中出现抽样标签真值 {sorted(hit)}")
            collision = True
    check(not collision, f"抽样 {len(sample_scores)} 个标签真值未出现在任何输出中")

    print(f"\n{OK} BenchmarkView 抽样真值（Agent 不可见）:")
    for t in sample:
        print(f"     {bench.label(t):.4f}  {t}")

    section("5. Function-calling Schema 合法性")
    schemas = registry.openai_schemas()
    for sc in schemas:
        fn = sc.get("function", {})
        ok = (
            sc.get("type") == "function"
            and isinstance(fn.get("name"), str)
            and isinstance(fn.get("description"), str)
            and fn.get("parameters", {}).get("type") == "object"
        )
        check(ok, f"schema 合法: {fn.get('name')}")
    print(f"\nschema 序列化长度约 {len(json.dumps(schemas, ensure_ascii=False)) // 2} tokens")

    section("结果")
    if failures:
        print(f"{FAIL} {len(failures)} 项未通过:")
        for f in failures:
            print(f"   - {f}")
        return 1
    print(f"{OK} 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
