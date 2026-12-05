"""Rescreen one stored capture batch against its original parent posts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import select
from psyagent.event_scope import EventScope
from psyagent.storage import Comment, Document, Store, digest


def rescreen(store, folder, topic, scope, apply):
    posts = {}
    sources = {}
    for line in (folder / "posts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        reason = scope.post_reason(row)
        for index, key in ((posts, str(row.get("note_id", ""))), (sources, row.get("note_url"))):
            if key:
                previous = index.get(key, reason)
                index[key] = reason if previous == reason else "conflicting_parent_records"
    event_id = digest(topic)
    counters = {"comments": Counter(), "documents": Counter()}
    policy = dict(start=scope.start.isoformat(), end=scope.end.isoformat(),
                  anchors=scope.anchors, exclusions=scope.exclusions, batch=folder.name)

    def record(row, category, reason):
        counters[category][reason or "accepted"] += 1
        if apply:
            row.details = {**row.details, "event_scope_review": {
                "status": "excluded" if reason else "accepted", "reason": reason, "policy": policy}}

    with store.Session.begin() as session:
        query = select(Comment).where(
            Comment.event_id == event_id,
            Comment.details["origin"].as_string() == "live_weibo_keyword_capture",
            Comment.details["source_batch"].as_string() == folder.name)
        for row in session.scalars(query):
            reason = posts.get(str(row.details.get("post_id", "")), "missing_parent")
            if reason is None and scope.excludes(row.text):
                reason = "excluded_comment"
            record(row, "comments", reason)
        if not counters["comments"]:
            raise ValueError("No matching imported comments for this topic and batch")
        for row in session.scalars(select(Document).where(Document.event_id == event_id)):
            if row.details.get("evidence_kind") == "weibo_post" and row.source in sources:
                record(row, "documents", sources[row.source])
    return {"applied": apply, "policy": policy, **counters}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--event-anchor", required=True, action="append")
    parser.add_argument("--exclude-term", action="append", default=[])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    scope = EventScope(args.start_date, args.end_date, args.event_anchor, args.exclude_term)
    print(json.dumps(rescreen(Store(), args.folder, args.topic, scope, args.apply), ensure_ascii=True))

