"""Conservative event membership checks for collected Weibo records."""

from datetime import date
import unicodedata


def normalize(text):
    return unicodedata.normalize("NFKC", str(text)).casefold()


class EventScope:
    def __init__(self, start, end, anchors, exclusions=()):
        self.start = date.fromisoformat(start)
        self.end = date.fromisoformat(end)
        self.anchors = tuple(normalize(term.strip()) for term in anchors if term.strip())
        self.exclusions = tuple(normalize(term.strip()) for term in exclusions if term.strip())
        if self.start > self.end or not self.anchors:
            raise ValueError("需要有效的起止日期和至少一个子事件识别词")

    def excludes(self, text):
        return any(term in normalize(text) for term in self.exclusions)

    def post_reason(self, row):
        try:
            published = date.fromisoformat(str(row.get("create_date_time", ""))[:10])
        except ValueError:
            return "unknown_post_date"
        if not self.start <= published <= self.end:
            return "outside_post_dates"
        text = normalize(row.get("content", ""))
        if self.excludes(text):
            return "excluded_post"
        if not any(term in text for term in self.anchors):
            return "missing_subevent_anchor"
        return None

