"""评测基准模块：任务集生成、自动评分、消融实验。

    dataset.py    确定性任务生成（ground truth 程序化计算，无人工标注）
    evaluator.py  五个维度评分：工具选择/参数/答案/可溯源率/成本
    runner.py     跑遍消融配置并汇总对比
"""

from .dataset import BenchTask, ToolPlanStep, benchmark_summary, build_benchmark, load_benchmark, save_benchmark
from .evaluator import ConfigScore, TaskScore, aggregate, extract_tier_and_value, format_comparison, score_run
from .runner import run_ablation, run_config_on_tasks

__all__ = [
    "BenchTask",
    "ToolPlanStep",
    "build_benchmark",
    "save_benchmark",
    "load_benchmark",
    "benchmark_summary",
    "TaskScore",
    "ConfigScore",
    "score_run",
    "aggregate",
    "format_comparison",
    "extract_tier_and_value",
    "run_ablation",
    "run_config_on_tasks",
]
