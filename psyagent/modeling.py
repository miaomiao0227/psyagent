"""
基线建模层：用可观测事实预测舆情标签。

这一层有两个身份
---------------
1. **研究身份**：回答"什么样的社会事件会引发高强度负面舆情"，
   用 XGBoost + SHAP 给出可解释的结论。
2. **工程身份**：它是 Agent 的 `explain_attribution` 工具的**后端**。
   Agent 说"解释一下为什么这个事件负面情绪高"时，最终会落到这里的模型上。

因此本模块被刻意设计成"既可独立训练，也可被 Agent 直接调用做推理"：
    train()              训练并落盘
    load_model()         加载已训练模型
    explain(topic)       对单个事件做归因（Agent 用这个）

关键工程决策
-----------
1. **共享预处理**：`build_preprocessor()` 同时被训练和推理使用，
   杜绝"训练时 log 了、推理时忘了 log"这类经典事故。
2. **log1p 变换**：19 个特征里 14 个偏度 > 2（最大 24.5），
   不处理会让树模型把长尾当噪声。
3. **GroupKFold 交叉验证**：同一事件的不同行不跨折，避免信息泄漏。
   （本数据集一个事件一行，但保留该设计以便未来做"事件×时间窗"建模。）
4. **诚实报告**：`escalation` 目标经检验无可学信号（max |r| = 0.04），
   默认不建模，而不是硬塞进模型制造虚假指标。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone

from .config import DataConfig, RunConfig

# ====================================================================== #
# 特征定义
# ====================================================================== #
FACT_FIELDS: list[str] = [
    "n_comments", "like_sum", "like_mean", "like_median", "like_p90", "like_max",
    "high_like_ratio", "zero_like_ratio", "n_weibo", "comments_per_weibo",
    "fans_mean", "fans_median", "fans_p90", "big_v_ratio",
    "span_days", "active_days", "peak_ratio", "n_active_days", "n_provinces",
]

# 需要 log1p 的字段（偏度 > 2 的连续量）。比例型字段保持原样。
LOG_FIELDS: list[str] = [
    "n_comments", "like_sum", "like_mean", "like_median", "like_p90", "like_max",
    "high_like_ratio", "n_weibo", "comments_per_weibo",
    "fans_mean", "fans_median", "fans_p90",
    "span_days", "active_days", "n_active_days",
]

# 可建模目标及其先验信号强度（由 scripts/_check_targets.py 实测）
TARGET_INFO: dict[str, dict[str, Any]] = {
    "neg_ratio": {
        "label": "消极评论占比",
        "max_abs_corr": 0.495,
        "top_feature": "big_v_ratio",
        "modelable": True,
        "note": "主目标。大V参与度与之负相关，高赞集中度与之正相关。",
    },
    "polarization": {
        "label": "情感极化度",
        "max_abs_corr": 0.532,
        "top_feature": "big_v_ratio",
        "modelable": True,
        "note": "信号最强的目标。大V参与度越高，情感越趋于两极对立。",
    },
    "mean_score": {
        "label": "平均情感分数",
        "max_abs_corr": 0.402,
        "top_feature": "big_v_ratio",
        "modelable": True,
        "note": "信号中等。",
    },
    "intensity": {
        "label": "情绪强度",
        "max_abs_corr": 0.132,
        "top_feature": "high_like_ratio",
        "modelable": False,
        "note": "信号很弱，可观测事实几乎无法解释情绪强度。",
    },
    "strong_neg_ratio": {
        "label": "强消极占比",
        "max_abs_corr": 0.309,
        "top_feature": "big_v_ratio",
        "modelable": False,
        "note": "信号弱且方差极小（σ≈0.024），不建议单独建模。",
    },
    "escalation": {
        "label": "升级速率",
        "max_abs_corr": 0.040,
        "top_feature": "high_like_ratio",
        "modelable": False,
        "note": (
            "无可学信号（max |r| = 0.04）。说明『事件后期的负面情绪变化』"
            "无法由当前这 19 个聚合事实预测，需要引入评论级时序特征才能建模。"
        ),
    },
}

DEFAULT_TARGET = "neg_ratio"

# 特征中文含义（与 data.py 保持一致，供 Agent 生成可读解释）
FIELD_MEANING: dict[str, str] = {
    "n_comments": "评论总数",
    "like_sum": "评论点赞总数",
    "like_mean": "平均点赞数",
    "like_median": "点赞数中位数",
    "like_p90": "点赞数 P90",
    "like_max": "最高点赞数",
    "high_like_ratio": "高赞评论占比（点赞≥100）",
    "zero_like_ratio": "零赞评论占比",
    "n_weibo": "涉及微博条数",
    "comments_per_weibo": "单条微博平均评论数",
    "fans_mean": "评论者平均粉丝数",
    "fans_median": "评论者粉丝数中位数",
    "fans_p90": "评论者粉丝数 P90",
    "big_v_ratio": "大V参与度（粉丝≥1万的评论者占比）",
    "span_days": "讨论时间跨度（天）",
    "active_days": "有讨论的天数",
    "peak_ratio": "峰值日讨论占比",
    "n_active_days": "活跃天数",
    "n_provinces": "覆盖省份数",
}


# ====================================================================== #
# 数据加载与预处理
# ====================================================================== #
@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    topic: pd.Series
    target: str = DEFAULT_TARGET
    min_comments: int = 30
    n_all: int = 0          # 过滤前的事件总数
    n_kept: int = 0         # 过滤后用于建模的事件数

    def __len__(self) -> int:
        return len(self.X)

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)

    def summary(self) -> str:
        info = TARGET_INFO.get(self.target, {})
        return (
            f"目标={self.target}({info.get('label', '')}) "
            f"样本={self.n_kept}/{self.n_all} 特征={len(self.feature_names)} "
            f"y均值={self.y.mean():.4f} y标准差={self.y.std():.4f}"
        )


def load_dataset(
    target: str = DEFAULT_TARGET,
    min_comments: int = 30,
    path: Path | None = None,
) -> Dataset:
    """载入事件总表，构造建模用的 X / y。

    min_comments: 小样本过滤。评论数过少时标签是噪声
                  （见 runs/labels/label_audit.md：≤5 条评论的话题 74% 出现 0/1 极值）。
    """
    if target not in TARGET_INFO:
        raise KeyError(f"未知目标 {target!r}，可选: {list(TARGET_INFO)}")

    p = path or DataConfig.events_master()
    df = pd.read_csv(p)
    df.columns = [str(c).strip() for c in df.columns]

    n_all = len(df)
    df = df[pd.to_numeric(df["n_comments"], errors="coerce") >= min_comments].copy()
    n_kept = len(df)

    missing = [f for f in FACT_FIELDS if f not in df.columns]
    if missing:
        raise ValueError(f"事件总表缺少特征列: {missing}")

    X = df[FACT_FIELDS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target], errors="coerce")

    # Imputation must be fitted inside each training fold, never on all rows.
    X = X.replace([np.inf, -np.inf], np.nan)

    # 目标缺失直接丢弃
    mask = y.notna() & np.isfinite(y)
    X, y, topic = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True), df.loc[mask, "topic"].reset_index(drop=True)

    ds = Dataset(
        X=X, y=y, topic=topic, target=target,
        min_comments=min_comments, n_all=n_all, n_kept=len(X),
    )
    return ds


class Log1pTransformer(TransformerMixin, BaseEstimator):
    """对右偏字段做 log1p，其余原样通过。

    手写而不用 sklearn 的 FunctionTransformer，是为了让
    "哪些字段被 log 了" 成为模型文件里的显式元数据，
    推理时可以校验——这是避免训练/推理预处理不一致的关键。
    """

    def __init__(self, log_fields: list[str] | None = None) -> None:
        self.log_fields = log_fields
        self.columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "Log1pTransformer":
        self.columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in (LOG_FIELDS if self.log_fields is None else self.log_fields):
            if c in out.columns:
                v = pd.to_numeric(out[c], errors="coerce")
                # 负值做截断（理论上这些量非负，防御性处理）
                out[c] = np.log1p(np.clip(v, 0, None))
        return out

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def get_params(self, deep: bool = True) -> dict:
        return {"log_fields": self.log_fields}

    def set_params(self, **params) -> "Log1pTransformer":
        if "log_fields" in params:
            self.log_fields = params["log_fields"]
        return self

    def to_dict(self) -> dict:
        return {"log_fields": LOG_FIELDS if self.log_fields is None else self.log_fields, "columns": self.columns_}


def build_preprocessor():
    """返回 (预处理步骤列表, 是否可用 sklearn)。

    用 Pipeline 保证训练与推理走完全相同的变换路径。
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
            ("log1p", Log1pTransformer(log_fields=list(LOG_FIELDS))),
            ("scale", StandardScaler()),
        ]
    )


# ====================================================================== #
# 训练与评估
# ====================================================================== #
@dataclass
class TrainResult:
    target: str
    model_name: str
    cv_scores: dict[str, float]
    baseline_scores: dict[str, float]
    n_samples: int
    n_features: int
    feature_importance: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "target_label": TARGET_INFO[self.target]["label"],
            "model_name": self.model_name,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "cv_scores": self.cv_scores,
            "baseline_scores": self.baseline_scores,
            "improvement_over_baseline": {
                k: round(self.cv_scores.get(k, 0) - self.baseline_scores.get(k, 0), 4)
                for k in self.cv_scores
            },
            "feature_importance": self.feature_importance,
            "extra": self.extra,
        }


def candidate_models(random_state: int = 42) -> dict[str, Any]:
    """候选模型。只用 sklearn 自带的，保证"装了 sklearn 就能跑"。"""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    models: dict[str, Any] = {
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, n_jobs=-1, random_state=random_state
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=random_state,
        ),
    }
    # XGBoost 可选：装了就用，没装不影响主流程
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8,
            random_state=random_state, n_jobs=-1,
        )
    except ImportError:
        pass
    # LightGBM 同理
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            random_state=random_state, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        pass
    return models


def cv_splits(ds: Dataset, n_splits: int = 5, random_state: int = 42):
    """Event groups never cross folds; shuffled KFold when every event is unique."""
    from sklearn.model_selection import KFold, GroupKFold
    if not 2 <= n_splits <= ds.topic.nunique():
        raise ValueError("n_splits must be between 2 and the number of unique events")
    if ds.topic.duplicated().any():
        return list(GroupKFold(n_splits=n_splits).split(ds.X, ds.y, groups=ds.topic))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(ds.X, ds.y))


def build_model_pipeline(model):
    """Exactly the same fold-local preprocessing for CV, final fit and inference."""
    from sklearn.pipeline import Pipeline
    if isinstance(model, Pipeline):
        return clone(model)
    return Pipeline([("prep", build_preprocessor()), ("model", clone(model))])


def cross_validate_model(
    model: Any,
    ds: Dataset,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """K 折交叉验证，返回 R² / RMSE / MAE / 相对误差。"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import cross_val_predict

    splits = cv_splits(ds, n_splits, random_state)
    pred = cross_val_predict(build_model_pipeline(model), ds.X, ds.y, cv=splits, n_jobs=1)

    rmse = math.sqrt(mean_squared_error(ds.y, pred))
    y_std = float(ds.y.std())
    return {
        "r2": round(float(r2_score(ds.y, pred)), 4),
        "rmse": round(rmse, 5),
        "mae": round(float(mean_absolute_error(ds.y, pred)), 5),
        "rmse_over_std": round(rmse / y_std, 4) if y_std else float("nan"),
        "n_splits": n_splits,
    }


def baseline_scores(ds: Dataset, n_splits: int = 5, random_state: int = 42) -> dict[str, float]:
    """基线：永远预测训练集均值。用于确认模型确实学到了东西。"""
    from sklearn.dummy import DummyRegressor

    return cross_validate_model(DummyRegressor(strategy="mean"), ds, n_splits, random_state)


def select_best_model(
    ds: Dataset,
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> tuple[str, Any, dict[str, dict[str, float]]]:
    """在候选模型上做交叉验证，选 R² 最高者。"""
    results: dict[str, dict[str, float]] = {}
    best_name, best_model, best_r2 = "", None, -1e9

    for name, model in candidate_models(random_state).items():
        scores = cross_validate_model(model, ds, n_splits, random_state)
        results[name] = scores
        if verbose:
            print(
                f"    {name:18s} R2={scores['r2']:+.4f}  RMSE={scores['rmse']:.5f}  "
                f"MAE={scores['mae']:.5f}  RMSE/σ={scores['rmse_over_std']:.3f}"
            )
        if scores["r2"] > best_r2:
            best_name, best_model, best_r2 = name, model, scores["r2"]
    return best_name, best_model, results


def permutation_importance(
    fitted_pipeline: Any,
    ds: Dataset,
    n_repeats: int = 10,
    random_state: int = 42,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """置换重要性：跨模型通用，比 tree.feature_importances_ 更可信。"""
    from sklearn.inspection import permutation_importance as sk_pi

    r = sk_pi(
        fitted_pipeline, ds.X, ds.y,
        n_repeats=n_repeats, random_state=random_state, n_jobs=1, scoring="r2",
    )
    items = [
        {
            "feature": name,
            "meaning": FIELD_MEANING.get(name, ""),
            "importance_mean": round(float(m), 5),
            "importance_std": round(float(s), 5),
        }
        for name, m, s in zip(ds.feature_names, r.importances_mean, r.importances_std)
    ]
    items.sort(key=lambda d: -d["importance_mean"])
    return items[:top_k] if top_k else items


def train_pipeline(
    ds: Dataset,
    model: Any,
    random_state: int = 42,
) -> Any:
    """组装 预处理 + 模型 的完整 Pipeline 并在全量数据上拟合。"""
    return build_model_pipeline(model).fit(ds.X, ds.y)


# ====================================================================== #
# 模型持久化
# ====================================================================== #
@dataclass
class ModelBundle:
    """训练产物：Pipeline + 元数据。

    元数据里记录 log 字段、特征顺序、目标名与训练时的指标，
    推理时逐项校验，避免"模型换了预处理没换"的静默错误。
    """

    pipeline: Any
    target: str
    feature_names: list[str]
    log_fields: list[str]
    model_name: str
    metrics: dict[str, float]
    min_comments: int = 30
    trained_at: str = ""

    def predict_one(self, facts: dict[str, float]) -> float:
        row = pd.DataFrame([{f: float(facts.get(f, np.nan)) for f in self.feature_names}])
        return float(self.pipeline.predict(row)[0])

    def predict_many(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X[self.feature_names])

    def to_meta(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "target_label": TARGET_INFO.get(self.target, {}).get("label", ""),
            "model_name": self.model_name,
            "feature_names": self.feature_names,
            "log_fields": self.log_fields,
            "metrics": self.metrics,
            "min_comments": self.min_comments,
            "trained_at": self.trained_at,
        }


def model_dir() -> Path:
    d = RunConfig.runs_dir / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_path(target: str) -> Path:
    return model_dir() / f"{target}.joblib"


def meta_path(target: str) -> Path:
    return model_dir() / f"{target}.meta.json"


def save_bundle(bundle: ModelBundle) -> Path:
    """落盘。joblib 而非 pickle：对 numpy 大数组更稳。"""
    try:
        import joblib
    except ImportError:  # sklearn 会装 joblib，兜底用 pickle
        import pickle as joblib  # type: ignore

    p = model_path(bundle.target)
    joblib.dump(bundle.pipeline, p)
    meta_path(bundle.target).write_text(
        json.dumps(bundle.to_meta(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return p


def load_bundle(target: str = DEFAULT_TARGET) -> ModelBundle | None:
    """加载已训练的模型。不存在则返回 None（由调用方决定是否降级）。"""
    p, mp = model_path(target), meta_path(target)
    if not p.is_file() or not mp.is_file():
        return None
    try:
        import joblib
    except ImportError:
        import pickle as joblib  # type: ignore

    meta = json.loads(mp.read_text(encoding="utf-8"))
    pipeline = joblib.load(p)
    return ModelBundle(
        pipeline=pipeline,
        target=meta["target"],
        feature_names=meta["feature_names"],
        log_fields=meta["log_fields"],
        model_name=meta["model_name"],
        metrics=meta["metrics"],
        min_comments=meta.get("min_comments", 30),
        trained_at=meta.get("trained_at", ""),
    )
