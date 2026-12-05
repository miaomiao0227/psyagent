"""Event-first video collection. Providers must supply authorized platform access."""

from typing import Iterable, Protocol

from .comment_spool import enqueue
from .event_scope import EventScope
from .video_comments import PARENT_FIELDS, normalize


class VideoProvider(Protocol):
    def search(self, platform: str, query: str, limit: int) -> Iterable[dict]:
        """Yield candidates with id, text and published_on (ISO date)."""

    def comments(self, platform: str, video_id: str, limit: int) -> Iterable[dict]:
        """Yield platform comment records for a single video."""


def collect_event(provider: VideoProvider, *, topic, queries, platforms, scope: EventScope,
                  batch_id, spool, candidate_limit=10, comment_limit=20):
    """Discover candidate videos, check event membership, and persist one batch."""
    if not topic.strip() or not batch_id.strip():
        raise ValueError("topic and batch ID are required")
    if not queries or len(queries) > 5 or any(not q.strip() for q in queries):
        raise ValueError("provide 1–5 nonempty search queries")
    if not platforms or any(p not in PARENT_FIELDS for p in platforms):
        raise ValueError("choose douyin or kuaishou")
    if not 1 <= candidate_limit <= 30 or not 1 <= comment_limit <= 100:
        raise ValueError("candidate or comment limit out of bounds")

    query_limit=getattr(provider, 'query_limit', 5)
    if len(set(queries)) > query_limit:
        raise ValueError(f'This provider permits at most {query_limit} queries per demo task')
    from itertools import islice
    from collections import Counter
    discovered = {}
    for platform in dict.fromkeys(platforms):
        for query in dict.fromkeys(queries):
            for row in islice(provider.search(platform, query, candidate_limit), candidate_limit):
                video_id = str(row.get("id") or "").strip()
                if video_id:
                    discovered.setdefault((platform, video_id), row)

    excluded = Counter()
    picked = []
    per_platform = Counter()
    accepted_limit = getattr(provider, 'accepted_per_platform', None)
    by_id = {}
    for (platform, video_id), row in discovered.items():
        reason = scope.post_reason({"content": row.get("text"), "create_date_time": row.get("published_on")})
        if reason:
            excluded[reason] += 1
            continue
        if accepted_limit is not None and per_platform[platform] >= accepted_limit:
            excluded['demo_video_limit'] += 1
            continue
        picked.append((platform, video_id))
        per_platform[platform] += 1
        for comment in islice(provider.comments(platform, video_id, comment_limit), comment_limit):
            if scope.excludes(comment.get("content", "")):
                excluded["excluded_comment"] += 1
                continue
            try:
                rows = normalize([comment], platform, video_id, topic, batch_id)
            except ValueError:
                excluded["invalid_comment"] += 1
                continue
            for item in rows:
                by_id.setdefault(item["id"], item)
    if by_id:
        enqueue(spool, list(by_id.values()))
    return {"batch_id":batch_id,"candidates":len(discovered),"accepted_videos":len(picked),
            "queued_comments":len(by_id),"excluded":dict(excluded)}


