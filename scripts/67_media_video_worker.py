"""Isolated adapter for MediaCrawler's noncommercial learning mode."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys


async def collect(args):
    os.chdir(args.vendor)
    sys.path.insert(0, str(args.vendor))
    import config

    is_douyin = args.platform == "douyin"
    config.PLATFORM = "dy" if is_douyin else "ks"
    config.CRAWLER_TYPE = args.mode
    config.LOGIN_TYPE = "qrcode"
    config.ENABLE_GET_COMMENTS = args.mode == "detail"
    config.ENABLE_GET_SUB_COMMENTS = False
    config.ENABLE_GET_MEDIA = False
    config.ENABLE_IP_PROXY = False
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    config.ENABLE_CDP_MODE = edge.is_file()
    config.CDP_CONNECT_EXISTING = False
    config.CDP_HEADLESS = False
    config.CDP_DEBUG_PORT = 9238
    if edge.is_file():
        config.CUSTOM_BROWSER_PATH = str(edge)
    config.HEADLESS = False
    config.MAX_CONCURRENCY_NUM = 1
    config.START_PAGE = 1
    config.CRAWLER_MAX_SLEEP_SEC = 3
    config.CRAWLER_MAX_NOTES_COUNT = 10 if is_douyin else 20
    config.CRAWLER_MAX_COMMENTS_COUNT_SINGLENOTES = args.limit
    config.SAVE_DATA_OPTION = "jsonl"
    if args.mode == "search":
        config.KEYWORDS = args.target
    elif is_douyin:
        config.DY_SPECIFIED_ID_LIST = [args.target]
    else:
        config.KS_SPECIFIED_ID_LIST = [args.target]

    if is_douyin:
        from media_platform.douyin.core import DouYinCrawler as Crawler
        from store.douyin import DouyinStoreFactory as Factory
        parent = "aweme_id"
    else:
        from media_platform.kuaishou.core import KuaishouCrawler as Crawler
        from store.kuaishou import KuaishouStoreFactory as Factory
        parent = "video_id"

    rows = []

    class Sink:
        async def store_content(self, content_item):
            if args.mode == "search" and len(rows) < args.limit:
                rows.append({k: content_item.get(k) for k in (parent, "title", "desc", "create_time")})

        async def store_comment(self, comment_item):
            if args.mode == "detail" and len(rows) < args.limit:
                rows.append({k: comment_item.get(k) for k in (parent, "comment_id", "content", "create_time")})

    Factory.create_store = staticmethod(Sink)
    await Crawler().start()
    args.output.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--platform", choices=("douyin", "kuaishou"), required=True)
    parser.add_argument("--mode", choices=("search", "detail"), required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(collect(parser.parse_args()))


