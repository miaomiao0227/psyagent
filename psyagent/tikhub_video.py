"""Bounded TikHub provider for realtime event collection."""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request

from .mediacrawler_video import publication_day
from .video_comments import PARENT_FIELDS

ORIGIN = "https://api.tikhub.io"


class VideoProviderError(RuntimeError):
    pass


def objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from objects(child)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (dict, list)):
                yield from objects(child)


class TikHubProvider:
    query_limit = 1
    accepted_per_platform = 1

    def __init__(self, key, *, call_limit=4):
        if not key or not key.strip():
            raise ValueError("TIKHUB_API_KEY is not configured")
        self._key = key.strip()
        self.remaining = call_limit

    def _request(self, path, params, method="GET"):
        from urllib.request import HTTPRedirectHandler, build_opener

        class RejectRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        if self.remaining <= 0:
            raise VideoProviderError("TikHub request limit reached")
        self.remaining -= 1
        url = ORIGIN + path
        body = None
        if method == "GET":
            url += "?" + urlencode(params)
        else:
            body = json.dumps(params).encode("utf-8")
        request = Request(url, data=body, method=method, headers={
            "Authorization": "Bearer " + self._key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        try:
            with build_opener(RejectRedirect()).open(request, timeout=20) as response:
                raw = response.read(4_000_001)
            if len(raw) > 4_000_000:
                raise VideoProviderError("TikHub response exceeds size limit")
            payload = json.loads(raw)
        except HTTPError as exc:
            raise VideoProviderError(f"TikHub HTTP {exc.code}") from None
        except (URLError, TimeoutError, ValueError):
            raise VideoProviderError("TikHub network or response error") from None
        if not isinstance(payload, dict) or payload.get("code") not in (200, "200") or "data" not in payload:
            raise VideoProviderError("TikHub did not return a successful data envelope")
        return payload["data"]

    def search(self, platform, query, limit):
        if platform == "douyin":
            data = self._request("/api/v1/douyin/search/fetch_video_search_v2",
                                 {"keyword": query, "cursor": 0}, "POST")
        elif platform == "kuaishou":
            data = self._request("/api/v1/kuaishou/app/search_video_v2", {"keyword": query})
        else:
            raise ValueError("unsupported platform")
        found = {}
        for row in objects(data):
            if platform == "douyin":
                identifier = row.get("aweme_id")
                message = row.get("desc")
                timestamp = row.get("create_time")
            else:
                identifier = row.get("photoId") or row.get("photo_id") or row.get("id")
                message = row.get("caption")
                timestamp = row.get("timestamp")
            if identifier and isinstance(message, str) and message.strip() and timestamp is not None:
                found.setdefault(str(identifier), {"id": str(identifier), "text": message,
                                                   "published_on": publication_day(timestamp)})
        if not found and data:
            raise VideoProviderError("No recognizable video records in TikHub response")
        return list(found.values())[:limit]

    def comments(self, platform, video_id, limit):
        if platform == "douyin":
            data = self._request("/api/v1/douyin/app/v3/fetch_video_comments",
                                 {"aweme_id": video_id, "cursor": 0, "count": limit})
            id_keys, text_keys = ("cid",), ("text",)
        elif platform == "kuaishou":
            data = self._request("/api/v1/kuaishou/app/fetch_video_comment", {"photo_id": video_id})
            id_keys, text_keys = ("comment_id", "commentId"), ("content", "text")
        else:
            raise ValueError("unsupported platform")
        found = {}
        for row in objects(data):
            identifier = next((row.get(key) for key in id_keys if row.get(key)), None)
            message = next((row.get(key) for key in text_keys if isinstance(row.get(key), str)), None)
            parent = row.get(PARENT_FIELDS[platform]) or row.get("photoId") or row.get("photo_id")
            if identifier and message and (parent is None or str(parent) == video_id):
                found.setdefault(str(identifier), {PARENT_FIELDS[platform]: video_id, "comment_id": str(identifier),
                    "content": message, "create_date_time": publication_day(row.get("create_time") or row.get("timestamp"))})
        if not found and data and not any(
            isinstance(node.get(key), list) and not node[key]
            for node in objects(data) for key in ("comments", "comment_list", "commentList")
        ):
            raise VideoProviderError("No recognizable comment records in TikHub response")
        return list(found.values())[:limit]


def create_provider():
    return TikHubProvider(os.environ.get("TIKHUB_API_KEY"))



