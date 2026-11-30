"""Conservative local baseline for Chinese comment polarity."""

import re

POSITIVE = ("值得点赞", "处理得当", "做得好", "很满意", "很放心", "很棒", "支持", "感谢", "满意", "欣慰")
NEGATIVE = ("令人失望", "不满意", "不放心", "不支持", "太离谱", "太过分", "失望", "愤怒", "担忧", "反对")
UNCERTAIN = ("呵呵", "可真", "真是厉害", "阴阳怪气", "吗", "？", "?")
NEGATION = ("不", "没", "未", "并非", "谈不上")
PATTERN = re.compile("|".join(sorted(map(re.escape, POSITIVE + NEGATIVE), key=len, reverse=True)))
METHOD = "中文词典规则基线 v1（未进行人工准确率评测）"


def classify(text: str) -> str:
    """Abstain on mixed cues, questions and text without reliable cues."""
    if any(cue in text for cue in UNCERTAIN):
        return "unknown"
    labels = set()
    for match in PATTERN.finditer(text):
        prefix = text[max(0, match.start() - 4):match.start()]
        if any(cue in prefix for cue in NEGATION):
            return "unknown"
        labels.add("positive" if match.group() in POSITIVE else "negative")
    return next(iter(labels)) if len(labels) == 1 else "unknown"
