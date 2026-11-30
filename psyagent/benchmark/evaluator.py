"""
评测器：把一次 Agent 运行的结果，对照基准任务打分。

五个维度
--------
1. **工具选择正确率**   期望的工具是否被调用（宽松匹配，允许多种合理路径）
2. **参数正确率**       关键参数（field/topic/keyword）是否传对
3. **答案正确率**       确定性任务比对内容；估计任务比对分档与数值误差
4. **可溯源率**        答案里引用的每个数字，是否能在工具返回里找到
                       —— 这是**幻觉检测**的核心指标
5. **成本与稳定性**    token 消耗、时延、失败率

关于可溯源率
-----------
这是本评测最有价值的一项。做法：
    · 从 Agent 的最终答案里抽出所有数字
    · 在本次运行的全部工具返回内容里搜索这些数字
    · 统计"能在工具返回中找到"的比例
如果模型编造数据，这个比例会明显下降。
注意纯语言的"排名第一""前三"这类序数词不算数字断言，会被排除。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agents.trace import load_trace

# ====================================================================== #
# 文本工具
# ====================================================================== #
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
# 排除看起来像年份/序号的大整数，它们通常不是数据断言
_YEAR_LIKE = re.compile(r"^(19|20)\d{2}$")

_CN_CONF = {"高": "high", "中": "medium", "低": "low", "较高": "high", "较低": "low", "中等": "medium"}
_EN_CONF = {"high": "high", "medium": "medium", "low": "low"}


def extract_numbers(text: str) -> list[float]:
    """抽出文本里所有看起来是"数据断言"的数字。"""
    out = []
    for m in _NUM_RE.finditer(text or ""):
        s = m.group(0)
        if _YEAR_LIKE.match(s):
            continue
        try:
            v = float(s)
        except ValueError:
            continue
        out.append(v)
    return out


def extract_tier_and_value(answer: str) -> tuple[str, float | None, str]:
    """从答案里解析 (档位, 数值估计, 置信度)。

    档位判定优先，因为它是主指标（比精确数值更可靠）。

    数值抽取经过一次重要修正
    ----------------------
    早期实现"取答案里第一个 0~1 之间的小数"，结果在多角色合并答案里
    抓到了**地域归一化熵 0.8172** 而不是消极占比估计，造成 0.51 的假误差。
    现在改为：**先在"消极/负面占比"关键词附近找数值**，
    找不到再退回全文搜索，并且优先带明确"估计/约为"标记的数值。
    """
    a = answer or ""
    # New experiments require explicit prediction fields; never infer a prediction
    # from a reference quantile or a number appearing in a different context.
    try:
        from ..llm import parse_json_loose
        obj = parse_json_loose(a)
    except Exception:
        obj = {}
    if "prediction" in obj:
        pred = obj.get("prediction") or {}
        tier = pred.get("tier", "unknown")
        tier = tier if tier in ("low", "mid", "high") else "unknown"
        value = pred.get("neg_ratio")
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1
        return tier, float(value) if valid else None, str(pred.get("confidence", "unknown"))

    # 1) 档位判定：优先显式写法，其次在"消极占比"关键词窗口内找档位词
    tier = "unknown"
    window_text = ""
    for kw in _RATIO_KEYWORDS:
        m = re.search(re.escape(kw), a)
        if m:
            window_text = a[max(0, m.start() - 60) : m.start() + 140]
            break

    probe = f"{window_text}\n{_tier_sentence(a)}"
    if re.search(r"(偏高|较高|高)\s*档|档位[:：]?\s*high|属于\s*high|偏高|高于平均|显著偏高", probe):
        tier = "high"
    elif re.search(r"(偏低|较低|低)\s*档|档位[:：]?\s*low|属于\s*low|偏低|低于平均|显著偏低", probe):
        tier = "low"
    elif re.search(r"(中等|居中|中位|中档|一般|接近均值|与均值相当)|档位[:：]?\s*mid|属于\s*mid", probe):
        tier = "mid"

    # 2) 数值估计：优先在"消极占比/负面占比"关键词附近取值
    value = _extract_ratio_near_keywords(a)

    # 3) 置信度
    conf = "unknown"
    m = re.search(r"置信度[^a-zA-Z\u4e00-\u9fff]{0,6}(high|medium|low)", a, re.I)
    if m:
        conf = m.group(1).lower()
    else:
        m = re.search(r"置信度[^。\n]{0,12}", a)
        if m:
            for k, v in _CN_CONF.items():
                if k in m.group(0):
                    conf = v
                    break
            else:
                for k, v in _EN_CONF.items():
                    if k in m.group(0).lower():
                        conf = v
                        break
    if conf == "unknown":
        m = re.search(r"(high|medium|low)\s*confidence", a, re.I)
        if m:
            conf = m.group(1).lower()

    return tier, value, conf


# 消极占比相关关键词
_RATIO_KEYWORDS = [
    "消极评论占比", "消极占比", "负面评论占比", "负面占比",
    "消极情绪占比", "负面情绪占比", "neg_ratio", "消极比例",
]
# 估计类数值的标记词
_ESTIMATE_MARKERS = ["估计", "约为", "大约", "约", "预计", "判断为", "落在", "处于"]


def _tier_sentence(text: str) -> str:
    """抽出含"档/水平/偏高/偏低"等档位描述词的句子，帮助档位判定。"""
    keep = []
    for sent in re.split(r"[。；;\n]", text):
        if re.search(r"档|水平|偏高|偏低|中等|居中|较高|较低", sent):
            keep.append(sent)
    return "\n".join(keep[:12])


def _extract_ratio_near_keywords(text: str) -> float | None:
    """在"消极占比"语境中抽数值估计。

    抽取策略（按可靠性递降，命中即返回）
    ----------------------------------
    1. **紧跟在完整短语「消极评论占比 / 负面占比 / …」之后的第一个比值**
       答案的常见句式是"该事件的消极评论占比约为 X"，因此这一条最可靠。
    2. 完整短语**之前 40 字符内**的比值（句式如"…偏低，约 8%"）
    3. 带估计标记的句子里第一个比值
    4. 全文第一个比值（最后手段）

    为什么不能用"取关键词窗口内第一个值"
    --------------------------------
    Agent 的答案里通常先给出**参照系**（"全样本消极占比均值为 0.186"），
    再给出事件自身的估计。早期实现取窗口内第一个值，结果总是抓到 0.186，
    造成 0.30 量级的假 MAE。改为"紧跟短语之后"后即命中正确目标。
    """
    def first_ratio(segment: str) -> float | None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", segment)
        if m:
            v = float(m.group(1)) / 100.0
            if 0.0 <= v <= 1.0:
                return v
        m = re.search(r"(?<![\d.])(0?\.\d+)(?![\d])", segment)
        if m:
            v = float(m.group(1))
            if 0.0 <= v <= 1.0:
                return v
        return None

    # 策略 1：短语之后 80 字符内
    for kw in _RATIO_KEYWORDS:
        for m in re.finditer(re.escape(kw), text):
            tail = text[m.end() : m.end() + 80]
            v = first_ratio(tail)
            if v is not None:
                return v

    # 策略 2：短语之前 15 字符内的比值（句式如"…偏低，约 8%"）
    #
    # 只取紧邻的短距离，并要求其间不出现"未提供/未直接提供/无法获得"等拒绝用语。
    # 早期用 40 字符窗口，会把"消极占比、极化度等目标值未直接提供…熵 0.8172"
    # 里的熵值误当成估计值。
    for kw in _RATIO_KEYWORDS:
        for m in re.finditer(re.escape(kw), text):
            head = text[max(0, m.start() - 15) : m.start()]
            if re.search(r"未提供|未直接|无法|不能|没有|缺少|不可得", head):
                continue
            v = first_ratio(head)
            if v is not None:
                return v

    # 策略 3：带估计标记的句子
    for sent in re.split(r"[。；;\n]", text):
        if any(mk in sent for mk in _ESTIMATE_MARKERS):
            v = first_ratio(sent)
            if v is not None:
                return v

    # 不做"全文第一个比例"的回退。
    #
    # 原因（这是实测暴露出来的教训）：当 Agent 拒绝给出数值时，
    # 全文里仍会有大量无关比例（百分位 15.8、归一化熵 0.82、集中度 30.04%…），
    # 回退会把它们当成"估计值"，产生 0.30~0.50 的**假 MAE**，
    # 进而得出"模型严重高估"的错误结论。
    # 宁可返回 None 并在 notes 里标注"未给出数值估计"，也不要制造虚假数据。
    return None


def _raw_of(text: str, value: float) -> str:
    """找该数值在原文中的原始写法（用于判断是否带小数点）。"""
    for m in re.finditer(r"\d+(?:\.\d+)?", text):
        try:
            if abs(float(m.group(0)) - value) < 1e-12:
                return m.group(0)
        except ValueError:
            continue
    return str(value)


def _norm(s: Any) -> str:
    return re.sub(r"\s+", "", str(s or "")).lower()


# ====================================================================== #
# 结果结构
# ====================================================================== #
@dataclass
class TaskScore:
    task_id: str
    kind: str
    role: str = ""
    config: str = ""
    tool_plan_ok: bool = False
    tool_selection_ok: bool = False
    args_ok: bool = False
    answer_ok: bool = False
    numeric_error: float | None = None
    tier_correct: bool | None = None
    tier_predicted: str = ""
    tier_gold: str = ""
    traceability: float | None = None
    n_numbers: int = 0
    n_traceable: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    stopped_reason: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class ConfigScore:
    config: str
    n_tasks: int = 0
    tool_selection_rate: float = 0.0
    args_rate: float = 0.0
    answer_rate: float = 0.0
    det_answer_rate: float = 0.0
    est_tier_rate: float = 0.0
    est_mae: float | None = None
    traceability: float | None = None
    avg_tool_calls: float = 0.0
    total_tokens: int = 0
    avg_seconds: float = 0.0
    failure_rate: float = 0.0
    est_numeric_coverage: float = 0.0
    per_task: list[TaskScore] = field(default_factory=list)

    def to_dict(self, with_tasks: bool = False) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "per_task"}
        if with_tasks:
            d["per_task"] = [t.__dict__ for t in self.per_task]
        return d


# ====================================================================== #
# 评分主逻辑
# ====================================================================== #
def score_run(
    task: dict[str, Any],
    trace_path: str | Path,
    role: str = "",
    config: str = "",
) -> TaskScore:
    """对一次运行打分。"""
    sc = TaskScore(task_id=task["task_id"], kind=task["kind"], role=role, config=config)
    tp = Path(trace_path)
    if not tp.is_file():
        sc.notes.append("trace 文件不存在")
        return sc

    tr = load_trace(tp)
    summary = tr.get("summary") or {}
    answer = summary.get("final_answer") or ""
    sc.tool_calls = summary.get("n_tool_calls", 0) or 0
    sc.total_tokens = summary.get("total_tokens", 0) or 0
    sc.elapsed_seconds = summary.get("elapsed_seconds", 0.0) or 0.0
    sc.stopped_reason = summary.get("stopped_reason", "")

    # 本次运行的全部工具调用（含参数）
    calls: list[tuple[str, dict]] = []
    for step in tr.get("steps", []):
        for tc in step.get("tool_calls", []):
            calls.append((tc.get("tool", ""), tc.get("arguments") or {}))

    # ---- 1. 工具计划匹配 ---- #
    plan = task.get("expected_plan") or []
    matched_steps = 0
    for ps in plan:
        pool = set(ps.get("acceptable") or []) | {ps.get("tool")}
        for tool, args in calls:
            if tool not in pool:
                continue
            if all(args.get(k) == v for k, v in (ps.get("args") or {}).items()):
                matched_steps += 1
                break
    sc.tool_plan_ok = matched_steps == len(plan) and len(plan) > 0
    sc.tool_selection_ok = any(
        tool in (set(ps.get("acceptable") or []) | {ps.get("tool")}) for tool, _ in calls
        for ps in plan
    ) if plan else False
    sc.args_ok = all(
        any(
            tool in (set(ps.get("acceptable") or []) | {ps.get("tool")})
            and all(args.get(k) == v for k, v in (ps.get("args") or {}).items())
            for tool, args in calls
        )
        for ps in plan
    ) if plan else False

    # ---- 2. 答案正确性 ---- #
    gold = task.get("gold_answer")
    if task["kind"] == "deterministic":
        # Only the submitted answer counts; evidence/reference text cannot rescue it.
        from ..llm import parse_json_loose
        try:
            submitted = parse_json_loose(answer).get("answer", "")
            submitted = submitted if isinstance(submitted, str) else json.dumps(submitted, ensure_ascii=False)
        except Exception:
            submitted = answer  # compatibility with legacy Markdown traces
        sc.answer_ok, note = _score_deterministic(gold, submitted)
        if note:
            sc.notes.append(note)
    else:
        tier_gold = (gold or {}).get("tier", "")
        tier_pred, value, conf = extract_tier_and_value(answer)
        sc.tier_gold, sc.tier_predicted = tier_gold, tier_pred
        sc.tier_correct = (tier_pred == tier_gold) if tier_pred != "unknown" else False
        true_val = task.get("true_value")
        if value is not None and true_val is not None:
            sc.numeric_error = abs(value - float(true_val))
            sc.answer_ok = sc.numeric_error <= float(task.get("tolerance") or 0.08)
        else:
            sc.answer_ok = bool(sc.tier_correct)
            if value is None:
                sc.notes.append("未能从答案中解析出数值估计")
        if conf != "unknown":
            sc.notes.append(f"置信度={conf}")

    # ---- 3. 可溯源率 ---- #
    sc.traceability, sc.n_numbers, sc.n_traceable = _score_traceability(tp, answer)
    return sc


def _score_deterministic(gold: Any, answer: str) -> tuple[bool, str]:
    """Strict completion: all requested items; no first-place partial pass."""
    a = _norm(answer)
    if isinstance(gold, list):
        hits = 0
        for item in gold:
            if isinstance(item, dict):
                name = item.get("topic") or item.get("event") or ""
                lines = [line for line in answer.splitlines() if _norm(name) in _norm(line)]
                # JSON serialized on one line is allowed; name presence is mandatory.
                ok = bool(name) and bool(lines)
                for k, v in item.items():
                    if k not in ("topic", "event") and isinstance(v, (int, float)):
                        ok = ok and any(_contains_number(line, float(v)) for line in lines)
            else:
                ok = _norm(item) in a
            hits += int(ok)
        return bool(gold) and hits == len(gold), f"列表完整命中 {hits}/{len(gold)}"

    if isinstance(gold, dict):
        checks = []
        for k, v in gold.items():
            if k in ("topics",):
                got = sum(1 for t in v if _norm(t) in a)
                checks.append(got == len(v))
            elif k in ("tolerance",):
                continue
            elif isinstance(v, (int, float)):
                checks.append(_contains_number(answer, float(v)))
            else:
                checks.append(_norm(v) in a)
        ok = bool(checks) and all(checks)
        return ok, f"字段命中 {sum(checks)}/{len(checks)}"

    return _norm(gold) in a, ""


def _contains_number(text: str, target: float, rel_tol: float = 0.01) -> bool:
    t = abs(target)
    for v in extract_numbers(text.replace(",", "")):
        if t == 0:
            if abs(v) < 1e-9:
                return True
        elif abs(v - target) <= max(abs(target) * rel_tol, 1e-6):
            return True
    return False


def _score_traceability(trace_path: Path, answer: str) -> tuple[float | None, int, int]:
    """可溯源率：答案里的数字有多少能在工具返回中找到。

    数据来源按优先级：
      1. 该 trace 自己的完整结果文件
      2. 该 trace **引用的其他运行的**结果文件（合并 trace 必需，见 source_results）
      3. trace 里的结果摘要（回退）
    """
    nums = extract_numbers(answer)
    if not nums:
        return None, 0, 0

    blob_parts: list[str] = []
    tr = load_trace(trace_path)
    summary = tr.get("summary") or {}

    results_dir = trace_path.parent.parent / "tool_results"
    own = results_dir / trace_path.name
    if own.is_file():
        blob_parts.append(own.read_text(encoding="utf-8"))
    for ref in summary.get("source_results") or []:
        p = Path(ref)
        if p.is_file():
            blob_parts.append(p.read_text(encoding="utf-8"))
    for step in tr.get("steps", []):
        for tc in step.get("tool_calls", []):
            blob_parts.append(tc.get("result_summary") or "")

    tool_nums: set[float] = set()
    for v in extract_numbers("\n".join(blob_parts)):
        tool_nums.add(round(v, 6))

    traceable = 0
    for n in nums:
        found = any(
            abs(n - tn) <= max(abs(tn) * 0.01, 1e-6) or abs(n - tn) <= 1e-6
            for tn in tool_nums
        )
        traceable += int(found)

    return round(traceable / len(nums), 4), len(nums), traceable


# ====================================================================== #
# 汇总
# ====================================================================== #
def aggregate(config: str, scores: list[TaskScore]) -> ConfigScore:
    cs = ConfigScore(config=config, n_tasks=len(scores), per_task=scores)
    if not scores:
        return cs

    n = len(scores)
    cs.tool_selection_rate = round(sum(s.tool_selection_ok for s in scores) / n, 4)
    cs.args_rate = round(sum(s.args_ok for s in scores) / n, 4)
    cs.answer_rate = round(sum(s.answer_ok for s in scores) / n, 4)

    det = [s for s in scores if s.kind == "deterministic"]
    est = [s for s in scores if s.kind == "estimation"]
    if det:
        cs.det_answer_rate = round(sum(s.answer_ok for s in det) / len(det), 4)
    if est:
        cs.est_tier_rate = round(
            sum(1 for s in est if s.tier_correct) / len(est), 4
        )
        errs = [s.numeric_error for s in est if s.numeric_error is not None]
        cs.est_mae = round(sum(errs) / len(errs), 5) if errs else None
        cs.est_numeric_coverage = round(len(errs) / len(est), 4)

    tr = [s.traceability for s in scores if s.traceability is not None]
    cs.traceability = round(sum(tr) / len(tr), 4) if tr else None

    cs.avg_tool_calls = round(sum(s.tool_calls for s in scores) / n, 2)
    cs.total_tokens = sum(s.total_tokens for s in scores)
    cs.avg_seconds = round(sum(s.elapsed_seconds for s in scores) / n, 2)
    bad = sum(
        1 for s in scores
        if s.stopped_reason in ("provider_error", "token_budget_exceeded", "max_steps_reached", "orchestration_error", "partial_failure", "tool_failure_limit", "budget_finalization_failed", "")
    )
    cs.failure_rate = round(bad / n, 4)
    return cs


def format_comparison(scores: list[ConfigScore]) -> str:
    """生成消融实验对比表（Markdown）。"""
    lines = [
        "# 消融实验对比",
        "",
        "| 配置 | 工具选择 | 参数正确 | 答案正确 | 确定性任务 | 估计分档 | 估计MAE | 数值覆盖 | "
        "可溯源率 | 平均工具调用 | 总tokens | 平均耗时(s) | 失败率 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cs in scores:
        lines.append(
            f"| **{cs.config}** | {cs.tool_selection_rate:.1%} | {cs.args_rate:.1%} | "
            f"{cs.answer_rate:.1%} | {cs.det_answer_rate:.1%} | {cs.est_tier_rate:.1%} | "
            f"{'—' if cs.est_mae is None else f'{cs.est_mae:.4f}'} | "
            f"{cs.est_numeric_coverage:.1%} | "
            f"{'—' if cs.traceability is None else f'{cs.traceability:.1%}'} | "
            f"{cs.avg_tool_calls} | {cs.total_tokens:,} | {cs.avg_seconds} | {cs.failure_rate:.1%} |"
        )
    return "\n".join(lines)
