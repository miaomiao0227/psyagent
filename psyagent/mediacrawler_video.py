"""Search and comment provider for the workbench's local learning mode."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .config import PROJECT_ROOT
from .video_comments import PARENT_FIELDS

CHINA = timezone(timedelta(hours=8))


def publication_day(value):
    try:
        value = int(value)
        if abs(value) >= 10**12:
            value /= 1000
        return datetime.fromtimestamp(value, CHINA).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


class MediaCrawlerProvider:
    def __init__(self, vendor, python):
        self.vendor = Path(vendor).resolve()
        self.python = Path(python).resolve()
        if not (self.vendor / "LICENSE").is_file() or not self.python.is_file():
            raise ValueError("MediaCrawler or its Python environment is unavailable")

    def _call(self, platform, mode, target, limit):
        if platform not in PARENT_FIELDS or not 1 <= limit <= 100:
            raise ValueError("unsupported platform or limit")
        if mode == "search" and (not target.strip() or "," in target):
            raise ValueError("supply one nonempty query per search")
        if mode == "detail" and not re.fullmatch(r"[A-Za-z0-9_-]+", target):
            raise ValueError("invalid video ID")
        with TemporaryDirectory(prefix="psyagent-video-") as directory:
            output = Path(directory) / "result.json"
            worker = PROJECT_ROOT / "scripts/run_mediacrawler_video_worker.py"
            env = {key: value for key, value in os.environ.items()
                   if not any(part in key.upper() for part in ("KEY", "TOKEN", "PASSWORD", "SECRET"))}
            env.update(PYTHONUTF8="1", TEMP=directory, TMP=directory)
            subprocess.run([str(self.python), str(worker), "--vendor", str(self.vendor),
                            "--platform", platform, "--mode", mode, f"--target={target}",
                            "--limit", str(limit), "--output", str(output)],
                           check=True, timeout=180, env=env, cwd=self.vendor,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return json.loads(output.read_text(encoding="utf-8"))

    def search(self, platform, query, limit):
        for row in self._call(platform, "search", query, min(limit, 20)):
            yield {"id": row.get(PARENT_FIELDS[platform]),
                   "text": row.get("desc") or row.get("title") or "",
                   "published_on": publication_day(row.get("create_time"))}

    def comments(self, platform, video_id, limit):
        for row in self._call(platform, "detail", video_id, limit):
            row["create_date_time"] = publication_day(row.get("create_time"))
            yield row


def create_provider():
    root = Path(os.environ.get("PSYAGENT_MEDIACRAWLER_ROOT", PROJECT_ROOT / "tools/MediaCrawler-main"))
    interpreter = os.environ.get("PSYAGENT_MEDIACRAWLER_PYTHON", PROJECT_ROOT / ".venv-crawler/Scripts/python.exe")
    return MediaCrawlerProvider(root, interpreter)


