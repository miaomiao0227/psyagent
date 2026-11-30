"""
配置加载：只用标准库实现，不依赖 pydantic / python-dotenv。

读取优先级：真实环境变量 > 项目根目录 .env 文件 > 代码内默认值。

这样设计的原因：面试里"零依赖可跑通"是可加分项，也方便你换环境时不用先装一堆包。
"""

from __future__ import annotations

import os
from pathlib import Path

# 项目根目录 = 本文件上两级（psyagent/psyagent/config.py -> psyagent/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> int:
    """把 .env 里的 k=v 写进 os.environ。已存在的环境变量不覆盖。"""
    if not path.is_file():
        return 0
    loaded = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded += 1
    return loaded


DOTENV_LOADED = _load_dotenv(PROJECT_ROOT / ".env")


def _get(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _get_int(key: str, default: int) -> int:
    try:
        return int(_get(key) or default)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    try:
        return float(_get(key) or default)
    except ValueError:
        return default


class LLMConfig:
    """LLM 接入配置。任何 OpenAI 兼容服务都能用。"""

    api_key: str = _get("LLM_API_KEY")
    base_url: str = _get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    model: str = _get("LLM_MODEL", "deepseek-chat")
    temperature: float = _get_float("LLM_TEMPERATURE", 0.0)
    timeout: int = _get_int("LLM_TIMEOUT", 60)
    max_retries: int = _get_int("LLM_MAX_RETRIES", 3)

    @classmethod
    def is_ready(cls) -> bool:
        return bool(cls.api_key)

    @classmethod
    def describe(cls) -> str:
        if not cls.is_ready():
            return f"LLM 未配置（缺少 LLM_API_KEY），model={cls.model}, base_url={cls.base_url}"
        masked = cls.api_key[:6] + "..." + cls.api_key[-4:] if len(cls.api_key) > 12 else "***"
        return f"LLM 就绪: model={cls.model}, base_url={cls.base_url}, key={masked}"


def _path(key: str, default: str) -> Path:
    """把配置值解析成绝对路径。

    相对路径以项目根目录为基准，这样无论从哪个工作目录启动脚本都能找到数据
    （PyCharm 的 Working directory 经常和项目根不一致，这是个实际踩过的坑）。
    """
    raw = _get(key, default)
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


class DataConfig:
    """数据路径配置。

    注意：这些是 classmethod 而非类属性，因为相对路径必须在 **读取时**
    结合 PROJECT_ROOT 解析，而不是在模块导入时。
    """

    # ---- 舆情主数据（全量重算产物）----
    # 由 scripts/05_aggregate_full.py 从 426 万条原始评论生成
    @classmethod
    def events_master(cls) -> Path:
        return _path("DATA_EVENTS_MASTER", "runs/agg/events_master.csv")

    @classmethod
    def daily_series(cls) -> Path:
        return _path("DATA_DAILY_SERIES", "runs/agg/daily_series.csv")

    @classmethod
    def geo_series(cls) -> Path:
        return _path("DATA_GEO_SERIES", "runs/agg/geo_series.csv")

    @classmethod
    def hourly_series(cls) -> Path:
        return _path("DATA_HOURLY_SERIES", "runs/agg/hourly_series.csv")

    @classmethod
    def raw_dir(cls) -> Path:
        return _path("DATA_RAW_DIR", r"D:\recruit\data")

    @classmethod
    def legacy_feature_matrix(cls) -> Path:
        return _path("DATA_LEGACY_MATRIX", r"D:\recruit\洗后xy.xlsx")

    # ---- 兼容旧调用 ----
    @classmethod
    def feature_matrix(cls) -> Path:
        return cls.events_master()


class RunConfig:
    """运行与成本护栏配置。"""

    runs_dir: Path = PROJECT_ROOT / _get("RUNS_DIR", "runs")
    max_tokens_per_run: int = _get_int("MAX_TOKENS_PER_RUN", 200_000)
    max_agent_steps: int = _get_int("MAX_AGENT_STEPS", 12)


def summary() -> str:
    lines = [
        "=" * 64,
        "psyagent 配置摘要",
        "=" * 64,
        f"项目根目录   : {PROJECT_ROOT}",
        f".env 已加载  : {DOTENV_LOADED} 项",
        f"{LLMConfig.describe()}",
        f"事件总表     : {DataConfig.events_master()}",
        f"日时序/地域   : {DataConfig.daily_series().name} / {DataConfig.geo_series().name}",
        f"运行产物目录 : {RunConfig.runs_dir}",
        f"护栏         : max_tokens={RunConfig.max_tokens_per_run}, max_steps={RunConfig.max_agent_steps}",
        "=" * 64,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
