"""Enqueue a whole event through an operator-configured authorized provider."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psyagent.event_scope import EventScope
from psyagent.event_video_collection import collect_event
from psyagent.storage import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, help="trusted local module:factory")
    parser.add_argument("--topic", required=True)
    parser.add_argument("--query", action="append")
    parser.add_argument("--platform", choices=["douyin", "kuaishou"], action="append", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--event-anchor", action="append", required=True)
    parser.add_argument("--exclude-term", action="append", default=[])
    parser.add_argument("--spool", type=Path, required=True)
    args = parser.parse_args()
    module, sep, factory = args.provider.partition(":")
    if not sep or not module or not factory:
        parser.error("--provider requires module:factory")
    if not any(e["topic"] == args.topic for e in Store().events()):
        parser.error("register the event before collecting comments")
    scope = EventScope(args.start_date, args.end_date, args.event_anchor, args.exclude_term)
    provider = getattr(import_module(module), factory)()
    result = collect_event(provider, topic=args.topic, platforms=args.platform,
                           queries=args.query or [args.topic], scope=scope,
                           batch_id=str(uuid.uuid4()), spool=args.spool)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

