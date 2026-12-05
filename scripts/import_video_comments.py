"""Import comments from a confirmed Douyin or Kuaishou video JSONL export."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psyagent.comment_spool import drain, enqueue, upsert_comments
from psyagent.storage import Store

from psyagent.video_comments import PARENT_FIELDS, normalize, video_reference

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", required=True, type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--platform", choices=PARENT_FIELDS)
    parser.add_argument("--video-id")
    parser.add_argument("--share")
    parser.add_argument("--topic")
    parser.add_argument("--drain", action="store_true")
    args = parser.parse_args()
    if args.input:
        if args.share:
            if args.platform or args.video_id:
                parser.error("--share cannot be combined with --platform or --video-id")
            try:
                args.platform, args.video_id = video_reference(args.share)
            except ValueError as error:
                parser.error(str(error))
        if not all((args.platform, args.video_id, args.topic)):
            parser.error("--input requires --platform, --video-id and --topic")
        rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        normalized = normalize(rows, args.platform, args.video_id, args.topic)
        enqueue(args.spool, normalized)
        print(json.dumps({"queued": len(normalized), "skipped": len(rows) - len(normalized)}))
    if args.drain:
        store = Store()
        def write(batch):
            with store.Session.begin() as session:
                upsert_comments(session, batch)
        print(json.dumps({"acknowledged": drain(args.spool, write)}))


