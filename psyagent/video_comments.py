"""Normalize authorized short-video comment exports."""
import re
from urllib.parse import urlsplit
from .storage import digest

PARENT_FIELDS = {"douyin": "aweme_id", "kuaishou": "video_id"}


def video_reference(share):
    links = re.findall(r'https://[^\s<>"，。；]+', share)
    hosts = {"www.douyin.com": ("douyin", "/video/"), "www.kuaishou.com": ("kuaishou", "/short-video/")}
    found = set()
    for link in links:
        url = urlsplit(link)
        platform, prefix = hosts.get(url.netloc.lower(), (None, ""))
        if platform and url.path.startswith(prefix):
            work = url.path[len(prefix):].strip("/")
            if re.fullmatch(r"[A-Za-z0-9_-]+", work):
                found.add((platform, work))
    if len(found) != 1:
        raise ValueError("Supply one full Douyin/Kuaishou video URL, or provide --platform and --video-id")
    return found.pop()


def normalize(rows, platform, video_id, topic, source_batch=None):
    parent = PARENT_FIELDS[platform]
    output = []
    for row in rows:
        raw_id = row.get("comment_id")
        raw_text = row.get("content")
        if not raw_id or not isinstance(raw_text, str) or not raw_text.strip():
            continue
        if str(row.get(parent)) != video_id:
            continue
        text = re.sub(r'(?<!\d)1[3-9]\d{9}(?!\d)|@[\w\-\u4e00-\u9fff]+', '[已脱敏]', raw_text)
        output.append(dict(id=digest(f"{platform}:{raw_id}"), topic=topic, text=text,
                           platform=platform, post_id=video_id, platform_comment_id=str(raw_id),
                           date=row.get("create_date_time") or row.get("create_time"), score=None,
                           origin="video_comment_import", source_batch=source_batch or video_id))
    if not output:
        raise ValueError("No usable comments matched the confirmed video ID")
    return output



