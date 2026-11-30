"""脚本：基线建模 —— 用可观测事实预测舆情标签（XGBoost + 置换重要性）。

    python scripts/06_baseline_model.py                      # 默认建 two 个强信号目标
    python scripts/06_baseline_model.py --targets neg_ratio polarization mean_score
    python scripts/06_baseline_model.py --all-modelable      # 建全部可建模目标
    python scripts/06_baseline_model.py --skip-importance    # 跳过置换重要性（快很多）

产物
----
runs/models/<target>.joblib        训练好的 Pipeline（预处理+模型）
runs/models/<target>.meta.json     元数据（log 字段、特征顺序、指标）
runs/models/baseline_report.md     基线报告（含特征重要性排序，可直接用作论文素材）
runs/models/model_comparison.json  各模型交叉验证结果

设计说明
--------
· 候选模型只用 sklearn 自带（Ridge/RandomForest/GradientBoosting），
  XGBoost 与 LightGBM 若已安装则自动加入 —— 保证"装了 sklearn 就能跑"。
· 同时训练 **均值基线**（DummyRegressor），确认模型确实学到东西而不是自嗨。
· 用**置换重要性**而非 tree.feature_importances_，因为后者对高基数特征有偏。
· 目标选择基于实测信号（scripts/_check_targets.py）：max |r| < 0.15 的目标
  默认不建模，并在报告里写明原因，而不是硬塞进模型制造虚假指标。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from psyagent import modeling as M  # noqa: E402

OK, WARN, FAIL = "[OK]", "[!!]", "[XX]"


def train_one(
    target: str,
    min_comments: int,
    n_splits: int,
    skip_importance: bool,
    verbose: bool = True,
) -> M.TrainResult | None:
    print(f"\n{'=' * 74}")
    print(f"目标: {target}  ({M.TARGET_INFO[target]['label']})")
    print(f"{'=' * 74}")

    ds = M.load_dataset(target=target, min_comments=min_comments)
    print(f"  {ds.summary()}")

    # 均值基线
    base = M.baseline_scores(ds, n_splits=n_splits)
    print(f"  基线(均值)          R2={base['r2']:+.4f}  RMSE={base['rmse']:.5f}")

    # 候选模型对比
    print(f"  候选模型（{n_splits} 折交叉验证）:")
    best_name, best_model, all_scores = M.select_best_model(ds, n_splits=n_splits, verbose=verbose)
    best_scores = all_scores[best_name]
    print(f"  -> 选中 {best_name}: R2={best_scores['r2']:+.4f}")

    gain = best_scores["r2"] - base["r2"]
    if gain <= 0.01:
        print(f"  {WARN} 相对基线提升仅 {gain:+.4f}，该目标可能没有可学信号")
    else:
        print(f"  {OK} 相对基线提升 {gain:+.4f}")

    # 全量拟合 + 置换重要性
    pipeline = M.train_pipeline(ds, best_model)
    importance: list[dict] = []
    if not skip_importance:
        importance = M.permutation_importance(pipeline, ds, n_repeats=10)
        print("  训练集置换重要性 Top 8（仅诊断，不是留出集解释）:")
        for item in importance[:8]:
            bar = "#" * max(0, int(item["importance_mean"] * 400))
            print(f"    {item['feature']:22s} {item['importance_mean']:+.5f} ± "
                  f"{item['importance_std']:.5f}  {bar}")

    bundle = M.ModelBundle(
        pipeline=pipeline,
        target=target,
        feature_names=ds.feature_names,
        log_fields=M.LOG_FIELDS,
        model_name=best_name,
        metrics={**best_scores, "baseline_r2": base["r2"], "gain_over_baseline": round(gain, 4)},
        min_comments=min_comments,
        trained_at=datetime.now().isoformat(timespec="seconds"),
    )
    path = M.save_bundle(bundle)
    print(f"  {OK} 模型已保存: {path.name}")

    return M.TrainResult(
        target=target,
        model_name=best_name,
        cv_scores=best_scores,
        baseline_scores=base,
        n_samples=len(ds),
        n_features=len(ds.feature_names),
        feature_importance=importance,
        extra={"all_models": all_scores, "min_comments": min_comments},
    )


def write_report(results: list[M.TrainResult], started: float, target_arg: str) -> Path:
    L: list[str] = []
    a = L.append
    a("# 舆情基线建模报告\n")
    a(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}")
    a(f"- 目标：`{target_arg}`")
    a(f"- 总耗时：{time.time() - started:.1f} 秒")
    a(f"- 数据源：`{M.DataConfig.events_master()}`")
    a("")

    a("## 一、各目标的可学性判定（基于实测相关系数）\n")
    a("| 目标 | 含义 | max \\|r\\| | 最强特征 | 是否建模 |")
    a("|---|---|---|---|---|")
    for t, info in M.TARGET_INFO.items():
        modeled = any(r.target == t for r in results)
        a(f"| `{t}` | {info['label']} | {info['max_abs_corr']:.3f} | "
          f"`{info['top_feature']}` | {'是' if modeled else '否'} |")
    a("")
    a("**不建模的目标及原因：**\n")
    for t, info in M.TARGET_INFO.items():
        if not any(r.target == t for r in results):
            a(f"- `{t}`（{info['label']}）：{info['note']}")
    a("")

    a("## 二、模型性能\n")
    for r in results:
        if not r.feature_importance:
            pass
        info = M.TARGET_INFO[r.target]
        a(f"### {r.target} —— {info['label']}\n")
        a(f"- 样本数：{r.n_samples:,}（评论数 ≥ {r.extra['min_comments']} 的事件）")
        a(f"- 特征数：{r.n_features}")
        a(f"- 选中模型：**{r.model_name}**")
        a(f"- 均值基线 R²：{r.baseline_scores['r2']:+.4f}")
        a(f"- **最优模型 R²：{r.cv_scores['r2']:+.4f}**"
          f"（提升 {r.cv_scores['r2'] - r.baseline_scores['r2']:+.4f}）")
        a(f"- RMSE：{r.cv_scores['rmse']:.5f}　MAE：{r.cv_scores['mae']:.5f}")
        a(f"- RMSE / 目标标准差：{r.cv_scores['rmse_over_std']:.4f}（<1 说明模型优于『直接猜均值』）")
        a("")
        a("**各模型交叉验证对比：**\n")
        a("| 模型 | R² | RMSE | MAE |")
        a("|---|---|---|---|")
        for name, sc in sorted(r.extra["all_models"].items(), key=lambda kv: -kv[1]["r2"]):
            mark = " **←**" if name == r.model_name else ""
            a(f"| {name}{mark} | {sc['r2']:+.4f} | {sc['rmse']:.5f} | {sc['mae']:.5f} |")
        a(f"| 均值基线 | {r.baseline_scores['r2']:+.4f} | {r.baseline_scores['rmse']:.5f} | "
          f"{r.baseline_scores['mae']:.5f} |")
        a("")
        if r.feature_importance:
            a("**训练集置换重要性排序（Top 15，仅诊断）：**\n")
            a("| 排名 | 特征 | 含义 | 重要性 | 标准差 |")
            a("|---|---|---|---|---|")
            for i, item in enumerate(r.feature_importance[:15], 1):
                a(f"| {i} | `{item['feature']}` | {item['meaning']} | "
                  f"{item['importance_mean']:+.5f} | {item['importance_std']:.5f} |")
            a("")

    a("## 三、结论\n")
    if results:
        a("基于可观测事实（热度、互动结构、用户构成、时间形态、地域广度）预测舆情标签的结果：\n")
        for r in results:
            info = M.TARGET_INFO[r.target]
            a(f"- **{info['label']}（`{r.target}`）**：{r.model_name} 取得 R² = "
              f"{r.cv_scores['r2']:+.4f}（基线 {r.baseline_scores['r2']:+.4f}），"
              f"这是模型选择交叉验证结果，不能替代独立留出集验证。")
            if r.feature_importance:
                top3 = "、".join(f"`{x['feature']}`" for x in r.feature_importance[:3])
                a(f"  - 最重要的三个事实：{top3}")
        a("")
        a("**方法学说明**：性能指标用于模型选择交叉验证（非独立测试集）；置换重要性在训练集上计算，仅作诊断。")
        a("并给出了均值基线作为参照，避免『模型看起来很好但其实没有信号』。")
        a("")
        a("**局限**：`escalation`（升级速率）与 `intensity`（情绪强度）")
        a("在当前特征集下无可学信号，已明确排除而非强行建模。")
        a("若要预测舆情升级，需要从原始评论构造**评论级时序特征**")
        a("（如单位时间评论量增速、负面情绪变化率），这是后续工作方向。")

    p = M.model_dir() / "baseline_report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description="舆情基线建模")
    ap.add_argument(
        "--targets", nargs="*", default=None,
        help="要建模的目标，默认 neg_ratio 与 polarization（信号最强的两个）",
    )
    ap.add_argument("--all-modelable", action="store_true", help="建模全部标记为 modelable 的目标")
    ap.add_argument("--min-comments", type=int, default=30, help="最小评论数过滤，默认 30")
    ap.add_argument("--n-splits", type=int, default=5, help="交叉验证折数，默认 5")
    ap.add_argument("--skip-importance", action="store_true", help="跳过置换重要性（快很多）")
    args = ap.parse_args()

    if args.all_modelable:
        targets = [t for t, i in M.TARGET_INFO.items() if i["modelable"]]
    elif args.targets:
        targets = args.targets
    else:
        targets = ["neg_ratio", "polarization"]

    for t in targets:
        if t not in M.TARGET_INFO:
            print(f"{FAIL} 未知目标 {t!r}，可选: {list(M.TARGET_INFO)}")
            return 2

    started = time.time()
    print("=" * 74)
    print("舆情基线建模")
    print("=" * 74)
    print(f"建模目标: {targets}")
    print(f"样本过滤: 评论数 >= {args.min_comments}")
    print(f"交叉验证: {args.n_splits} 折")
    print(f"置换重要性: {'跳过' if args.skip_importance else '计算'}")

    try:
        import sklearn  # noqa: F401
    except ImportError:
        print(f"\n{FAIL} 缺少 scikit-learn。请先安装：")
        print("    pip install scikit-learn xgboost shap")
        return 1

    from psyagent.modeling import candidate_models

    names = list(candidate_models().keys())
    print(f"\n可用候选模型: {names}")
    if "XGBoost" not in names:
        print(f"{WARN} 未检测到 xgboost，将只用 sklearn 自带模型")
        print("     如需 XGBoost: pip install xgboost")

    results: list[M.TrainResult] = []
    for t in targets:
        try:
            r = train_one(t, args.min_comments, args.n_splits, args.skip_importance)
            if r:
                results.append(r)
        except Exception as exc:
            print(f"{FAIL} 目标 {t} 训练失败: {type(exc).__name__}: {exc}")

    if not results:
        print(f"\n{FAIL} 没有成功训练任何模型")
        return 1

    report = write_report(results, started, ", ".join(targets))
    (M.model_dir() / "model_comparison.json").write_text(
        json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n{'=' * 74}")
    print("汇总")
    print(f"{'=' * 74}")
    print(f"{'目标':20s} {'模型':18s} {'R2':>8s} {'基线R2':>8s} {'RMSE/σ':>8s}")
    print("-" * 74)
    for r in results:
        print(f"{r.target:20s} {r.model_name:18s} {r.cv_scores['r2']:+8.4f} "
              f"{r.baseline_scores['r2']:+8.4f} {r.cv_scores['rmse_over_std']:8.3f}")

    print(f"\n{OK} 报告: {report}")
    print(f"{OK} 模型: {M.model_dir()}")
    print(f"{OK} 耗时: {time.time() - started:.1f} 秒")
    print(
        "\n下一步：Agent 的 explain_attribution 工具会加载这些模型，"
        "\n         对单个事件做归因（'为什么这个事件的负面情绪偏高'）。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
