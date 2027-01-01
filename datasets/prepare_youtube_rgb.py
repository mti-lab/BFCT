"""Prepare YouTube-RGB: YouTube-8M video-level ``mean_rgb`` vectors with real numeric attributes.

The base is taken from the train split of the May 2018 release, the query from
its validate split. Two steps, run from the repository root:

- ``fetch`` downloads the train shards in their official order (``train0000``,
  ``train0001``, ...), maps each video's anonymized YouTube-8M ID to its YouTube
  ID, and looks up its publish time and view count with the YouTube Data API v3.
  Every definitive answer is appended to a cache in the work directory, so the
  step can be stopped (or run out of API quota) and resumed with the same
  command. It stops once ``--count`` videos are accepted. It also downloads
  ``vocabulary.csv`` and the validate shards that hold the first ``--queries``
  validate videos. When all of that is done it writes ``<work>/fetched.json``.
- ``build`` replays the same scan from the caches, without network access, and
  writes the base and query vectors, the attribute directory for the
  generator's ``distribution: file`` and the per-row metadata.

A train video is accepted when, checked in this order:

1. its anonymized ID maps to a YouTube ID (deleted or private videos do not);
2. the API returns the video with ``snippet.publishedAt`` and ``statistics.viewCount``;
3. both fit in int32: the publish time in Unix seconds in ``[0, 2^31)`` and the
   view count at most ``2^31 - 1``;
4. its YT-8M ID and its YouTube ID were not accepted before.

The base rows are the first ``--count`` accepted videos, in shard order, then
record order within a shard. The query rows are the first ``--queries`` videos
of the validate split in the same order, with no condition.

The API key is read from the environment variable ``YOUTUBE_API_KEY``.

Usage (from the repository root; see datasets/README.md):

    YOUTUBE_API_KEY=... uv run python datasets/prepare_youtube_rgb.py \
        fetch --work data/youtube_rgb/work
    uv run python datasets/prepare_youtube_rgb.py \
        build --work data/youtube_rgb/work --out data/youtube_rgb1m
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import itertools
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import final

import numpy as np

DIM = 1024
INT32_MAX = 2**31 - 1
API_BATCH = 50  # the most IDs one videos.list call accepts

PLAN_URL = "http://data.yt8m.org/2/download_plans/video_{split}.json"
SHARD_URL = "http://{mirror}.data.yt8m.org/2/video/{split}/{name}"
ID_URL = "http://data.yt8m.org/2/j/i/{prefix}/{id}.js"
VOCABULARY_URL = "https://research.google.com/youtube8m/csv/2/vocabulary.csv"
API_URL = "https://www.googleapis.com/youtube/v3/videos"
API_FIELDS = "items(id,snippet/publishedAt,statistics(viewCount,likeCount,commentCount),contentDetails/duration)"

# Shard numbering of the official download.py: the two-letter suffix of a
# shard name, in this alphabet, gives its number (``trainaa`` is train0000).
_ALPHABET = ([chr(c) for c in range(ord("a"), ord("z") + 1)]
             + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
             + [chr(c) for c in range(ord("0"), ord("9") + 1)])
SUFFIXES = ["".join(p) for p in itertools.product(_ALPHABET, repeat=2)]

# ``i("<yt8m id>","<youtube id>");``, the body of a successful ID lookup.
_ID_RESPONSE = re.compile(r'^i\("([^"]+)","([^"]+)"\);\s*$')

REJECT_REASONS = ("no_youtube_id", "not_found", "no_published_at", "no_view_count",
                  "published_at_out_of_range", "view_count_out_of_range",
                  "duplicate_yt8m_id", "duplicate_youtube_id")


class QuotaExceeded(RuntimeError):
    """The YouTube Data API refused a call because the daily quota is used up."""


# ---------------------------------------------------------------- HTTP


class TransientError(RuntimeError):
    """A request failed in a way that may succeed when retried."""


class Http:
    """GET over urllib. Returns the status and body; network failures raise TransientError."""

    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout

    def get(self, url: str) -> tuple[int, bytes]:
        # Reading the body can fail as well as opening the connection: a dropped
        # connection raises http.client.IncompleteRead (an HTTPException) or an
        # OSError from read(), for error responses too.
        try:
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()
        except (http.client.HTTPException, OSError) as e:  # OSError covers URLError, timeouts, resets
            # Do not put the URL in the message: an API URL holds the key.
            raise TransientError(f"request failed: {type(e).__name__}: {getattr(e, 'reason', e)}") from None


def get_with_retry(http: Http, url: str, *, retries: int = 6,
                   is_transient: Callable[[int, bytes], bool] | None = None) -> tuple[int, bytes]:
    """GET, retrying network failures and transient statuses with exponential backoff.

    Statuses 429 and 5xx are transient, plus those ``is_transient`` accepts.
    After the last retry the last status is returned (or the error raised).
    """

    for attempt in range(retries + 1):
        try:
            status, body = http.get(url)
        except TransientError:
            if attempt == retries:
                raise
        else:
            transient = status == 429 or status >= 500 or (is_transient is not None and is_transient(status, body))
            if not transient or attempt == retries:
                return status, body
        time.sleep(min(2**attempt, 60))
    raise AssertionError("unreachable")


# ---------------------------------------------------------------- TFRecord and tf.train.Example


@dataclass(frozen=True)
class Video:
    yt8m_id: str
    labels: tuple[int, ...]
    mean_rgb: np.ndarray  # float32, DIM values; empty when read by read_video_ids


def read_tfrecord(path: Path) -> Iterator[bytes]:
    """The records of a TFRecord file. Integrity is checked by the shard's MD5, not the CRCs."""

    with path.open("rb") as f:
        while True:
            header = f.read(12)  # uint64 length, uint32 masked CRC of the length
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f"{path}: truncated record header")
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            if len(data) < length or len(f.read(4)) < 4:
                raise ValueError(f"{path}: truncated record")
            yield data


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, pos
        shift += 7


def _fields(buf: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    """(field number, wire type, value) of a protobuf message; length-delimited values are bytes."""

    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
            yield number, wire, value
        elif wire == 2:
            n, pos = _varint(buf, pos)
            yield number, wire, buf[pos:pos + n]
            pos += n
        elif wire == 5:
            yield number, wire, buf[pos:pos + 4]
            pos += 4
        elif wire == 1:
            yield number, wire, buf[pos:pos + 8]
            pos += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def parse_example(buf: bytes, names: frozenset[str] | None = None) -> dict[str, list | np.ndarray]:
    """The features of a serialized ``tf.train.Example`` (only those in ``names``, if given).

    A bytes or int64 feature becomes a list, a float feature a ``float32`` array.
    Example {Features features = 1}; Features {map<string, Feature> feature = 1};
    Feature {oneof: BytesList = 1, FloatList = 2, Int64List = 3}, each with
    ``repeated value = 1`` (packed or not).
    """

    out: dict[str, list | np.ndarray] = {}
    for number, _, features in _fields(buf):
        if number != 1:
            continue
        for number, _, entry in _fields(features):  # type: ignore[arg-type]
            if number != 1:
                continue
            name, feature = "", b""
            for n, _, v in _fields(entry):  # type: ignore[arg-type]
                if n == 1:
                    name = bytes(v).decode("utf-8")  # type: ignore[arg-type]
                elif n == 2:
                    feature = v  # type: ignore[assignment]
            if names is not None and name not in names:
                continue
            values: list = []
            floats: list[np.ndarray] = []
            for kind, _, payload in _fields(feature):
                for n, wire, v in _fields(payload):  # type: ignore[arg-type]
                    if n != 1:
                        continue
                    if kind == 1:
                        values.append(bytes(v))  # type: ignore[arg-type]
                    elif kind == 2:
                        # Packed (wire type 2) or one fixed32 (wire type 5): little-endian floats either way.
                        floats.append(np.frombuffer(v, dtype="<f4"))  # type: ignore[arg-type]
                    elif kind == 3:
                        ints = [v] if wire == 0 else _packed_varints(v)  # type: ignore[arg-type]
                        values.extend(i - 2**64 if i >= 2**63 else i for i in ints)
            out[name] = np.concatenate(floats).astype(np.float32) if floats else values
    return out


def _packed_varints(buf: bytes) -> list[int]:
    values, pos = [], 0
    while pos < len(buf):
        v, pos = _varint(buf, pos)
        values.append(v)
    return values


def read_videos(path: Path) -> Iterator[Video]:
    """The videos of a video-level shard, in record order."""

    for i, record in enumerate(read_tfrecord(path)):
        features = parse_example(record)
        rgb = np.asarray(features.get("mean_rgb", np.zeros(0)), dtype=np.float32)
        if len(features.get("id", [])) != 1 or rgb.shape != (DIM,):
            raise ValueError(f"{path}: record {i} lacks an id or a {DIM}-dimensional mean_rgb")
        if not np.isfinite(rgb).all():
            raise ValueError(f"{path}: record {i} has a non-finite mean_rgb value")
        labels = tuple(sorted(set(features.get("labels", []))))
        yield Video(features["id"][0].decode("ascii"), labels, rgb)


_ID_ONLY = frozenset({"id"})
_NO_RGB = np.zeros(0, dtype=np.float32)


def read_video_ids(path: Path) -> Iterator[Video]:
    """The videos of a shard with only their IDs (no labels, an empty ``mean_rgb``).

    ``fetch`` needs only the IDs, and parsing just the ``id`` feature is about
    twice as fast. The records are not checked here; ``build`` reads them with
    ``read_videos``.
    """

    for i, record in enumerate(read_tfrecord(path)):
        ids = parse_example(record, _ID_ONLY).get("id", [])
        if len(ids) != 1:
            raise ValueError(f"{path}: record {i} lacks an id")
        yield Video(ids[0].decode("ascii"), (), _NO_RGB)  # type: ignore[union-attr]


# ---------------------------------------------------------------- work directory


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_names(split: str) -> list[str]:
    """The shard file names of a split, in the official numbering order."""

    return [f"{split}{s}.tfrecord" for s in SUFFIXES]


class Work:
    """The work directory: download plans, vocabulary, shards and the lookup caches.

    ``<work>/plans/video_<split>.json``  official download plans (file name -> MD5)
    ``<work>/vocabulary.csv``            the label vocabulary
    ``<work>/shards/<split>/<name>``     downloaded shards, under their plan names
    ``<work>/cache/yt8m_ids.jsonl``      ``{"id", "youtube_id"}``; ``youtube_id`` is null when the lookup is denied
    ``<work>/cache/videos.jsonl``        ``{"youtube_id", "fetched_at", "item"}``; ``item`` is null when the API
                                         does not return the video
    ``<work>/fetched.json``              ``{"count", "queries"}`` of the last fetch; exists only if that fetch finished
    """

    def __init__(self, root: Path, http: Http | None = None, mirror: str = "us", offline: bool = False) -> None:
        self.root = root
        self.http = http
        self.mirror = mirror
        self.offline = offline

    def _require_network(self, what: str) -> Http:
        if self.offline or self.http is None:
            raise RuntimeError(f"{what} is missing from {self.root}; run the fetch step first")
        return self.http

    def _download(self, url: str, dest: Path, md5: str | None = None) -> None:
        http = self._require_network(str(dest.relative_to(self.root)))
        status, body = get_with_retry(http, url)
        if status != 200:
            raise RuntimeError(f"GET {url}: HTTP {status}")
        if md5 is not None and hashlib.md5(body).hexdigest() != md5:
            raise RuntimeError(f"GET {url}: MD5 does not match the download plan")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(body)
        tmp.rename(dest)

    def plan_path(self, split: str) -> Path:
        return self.root / "plans" / f"video_{split}.json"

    def plan(self, split: str) -> dict[str, str]:
        path = self.plan_path(split)
        if not path.exists():
            self._download(PLAN_URL.format(split=split), path)
        files = json.loads(path.read_text(encoding="utf-8"))["files"]
        if sorted(files) != sorted(shard_names(split)):
            raise ValueError(f"{path}: the plan does not list exactly the {len(SUFFIXES)} expected shards")
        return files

    def vocabulary_path(self) -> Path:
        path = self.root / "vocabulary.csv"
        if not path.exists():
            self._download(VOCABULARY_URL, path)
        return path

    def shard(self, split: str, name: str, md5: str, verify: bool = True) -> Path:
        """The path of a shard, downloaded if absent. A present shard's MD5 is checked when ``verify``."""

        path = self.root / "shards" / split / name
        if path.exists():
            if verify and md5_file(path) != md5:
                raise ValueError(f"{path}: MD5 does not match the download plan; delete it to download it again")
            return path
        self._download(SHARD_URL.format(mirror=self.mirror, split=split, name=name), path, md5)
        return path

    def cache_path(self, name: str) -> Path:
        return self.root / "cache" / name

    def fetched_path(self) -> Path:
        return self.root / "fetched.json"


def load_cache(path: Path, key: str, repair: bool = True) -> dict[str, dict]:
    """Read an append-only JSONL cache into ``key -> line``.

    A last line without a newline (an interrupted append) is ignored; with
    ``repair`` it is also cut off the file, so that the next append starts on
    a new line. ``build`` passes ``repair=False`` so that it never changes the
    caches. Two lines for one key must be equal.
    """

    if not path.exists():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        print(f"warning: {'dropping' if repair else 'ignoring'} an incomplete last line of {path}", file=sys.stderr)
        if repair:
            with path.open("r+b") as f:
                f.truncate(cut)
        data = data[:cut]
    out: dict[str, dict] = {}
    for line_no, line in enumerate(data.decode("utf-8").splitlines(), 1):
        row = json.loads(line)
        k = row[key]
        if k in out and out[k] != row:
            raise ValueError(f"{path}:{line_no}: a second, different entry for {k}")
        out[k] = row
    return out


class Caches:
    """The ID map and the API results, loaded in memory and appended to on disk."""

    def __init__(self, work: Work, repair: bool = True) -> None:
        self.ids_path = work.cache_path("yt8m_ids.jsonl")
        self.videos_path = work.cache_path("videos.jsonl")
        self.ids = load_cache(self.ids_path, "id", repair)
        self.videos = load_cache(self.videos_path, "youtube_id", repair)

    def _append(self, path: Path, row: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def add_id(self, yt8m_id: str, youtube_id: str | None) -> None:
        row = {"id": yt8m_id, "youtube_id": youtube_id}
        self._append(self.ids_path, row)
        self.ids[yt8m_id] = row

    def add_video(self, youtube_id: str, fetched_at: str, item: dict | None) -> None:
        row = {"youtube_id": youtube_id, "fetched_at": fetched_at, "item": item}
        self._append(self.videos_path, row)
        self.videos[youtube_id] = row

    def resolved(self, video: Video) -> bool:
        """Whether the caches hold everything ``decide`` needs for ``video``."""

        row = self.ids.get(video.yt8m_id)
        return row is not None and (row["youtube_id"] is None or row["youtube_id"] in self.videos)


# ---------------------------------------------------------------- lookups


def lookup_youtube_id(http: Http, yt8m_id: str) -> str | None:
    """The YouTube ID of an anonymized YT-8M ID, or None when the lookup is denied (deleted or private)."""

    url = ID_URL.format(prefix=urllib.parse.quote(yt8m_id[:2]), id=urllib.parse.quote(yt8m_id))
    status, body = get_with_retry(http, url)
    if status in (403, 404):
        return None
    m = _ID_RESPONSE.match(body.decode("utf-8", "replace")) if status == 200 else None
    if m is None or m.group(1) != yt8m_id:
        raise RuntimeError(f"ID lookup of {yt8m_id}: unexpected response (HTTP {status}): {body[:200]!r}")
    return m.group(2)


def _api_error_reason(body: bytes) -> str:
    try:
        return json.loads(body)["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, IndexError, TypeError):
        return ""


def fetch_videos(http: Http, api_key: str, youtube_ids: list[str]) -> dict[str, dict]:
    """``videos.list`` for at most API_BATCH IDs: YouTube ID -> item, for the videos the API returns."""

    query = urllib.parse.urlencode({"part": "snippet,statistics,contentDetails", "id": ",".join(youtube_ids),
                                    "maxResults": API_BATCH, "fields": API_FIELDS, "key": api_key})
    status, body = get_with_retry(
        http, f"{API_URL}?{query}",
        is_transient=lambda s, b: s == 403 and _api_error_reason(b) in ("rateLimitExceeded", "userRateLimitExceeded"))
    if status == 403 and _api_error_reason(body) in ("quotaExceeded", "dailyLimitExceeded"):
        raise QuotaExceeded("the YouTube Data API quota is used up; run fetch again after it resets")
    if status != 200:
        raise RuntimeError(f"videos.list: HTTP {status} ({_api_error_reason(body) or body[:200]!r})")
    items = json.loads(body).get("items", [])
    return {item["id"]: item for item in items}


def keep_item(item: dict) -> dict:
    """The fields of an API item kept in the cache (values as the API returns them)."""

    snippet, stats, details = item.get("snippet", {}), item.get("statistics", {}), item.get("contentDetails", {})
    kept = {"published_at": snippet.get("publishedAt"), "view_count": stats.get("viewCount"),
            "like_count": stats.get("likeCount"), "comment_count": stats.get("commentCount"),
            "duration": details.get("duration")}
    return {k: v for k, v in kept.items() if v is not None}


# ---------------------------------------------------------------- selection


@dataclass(frozen=True)
class Accepted:
    youtube_id: str
    published_at: int  # Unix seconds
    view_count: int
    fetched_at: str
    item: dict


def parse_published_at(text: str) -> int:
    """Unix seconds of an RFC 3339 time such as ``2012-05-20T12:34:56Z``."""

    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"publishedAt without a time zone: {text}")
    return int(dt.timestamp() // 1)


def decide(caches: Caches, video: Video) -> Accepted | str:
    """The attributes of an accepted video, or the reason it is rejected (without the duplicate checks)."""

    youtube_id = caches.ids[video.yt8m_id]["youtube_id"]
    if youtube_id is None:
        return "no_youtube_id"
    row = caches.videos[youtube_id]
    item = row["item"]
    if item is None:
        return "not_found"
    if "published_at" not in item:
        return "no_published_at"
    if "view_count" not in item:
        return "no_view_count"
    published = parse_published_at(item["published_at"])
    if not 0 <= published <= INT32_MAX:
        return "published_at_out_of_range"
    views = int(item["view_count"])
    if not 0 <= views <= INT32_MAX:
        return "view_count_out_of_range"
    return Accepted(youtube_id, published, views, row["fetched_at"], item)


@dataclass
class Selection:
    """Running counts of the scan of the train split."""

    accepted: int = 0
    records: int = 0
    shards: int = 0
    rejected: Counter = field(default_factory=lambda: Counter({r: 0 for r in REJECT_REASONS}))
    last: tuple[str, int] | None = None  # (shard name, record index) of the last accepted video


def select_base(work: Work, count: int, caches: Caches, resolve: Callable[[list[Video], int], None],
                on_accept: Callable[[str, int, Video, Accepted], None] | None = None,
                verify: bool = True, read: Callable[[Path], Iterator[Video]] = read_videos) -> Selection:
    """Scan the train split in order and accept videos until ``count`` are accepted.

    When the caches lack what is needed to decide record ``i`` of a shard,
    ``resolve(videos, i)`` is called and must at least resolve that record
    (``fetch`` maps the YouTube IDs of the rest of the shard and calls the API
    for one batch from record ``i``; ``build`` fails). So ``build`` needs the
    caches only up to the last accepted record, and ``fetch`` makes no API call
    once ``count`` videos are accepted (its ID lookups may cover records after
    the last accepted one in the same shard). ``fetch`` and ``build`` share
    this function, so they make the same choices; ``read`` only changes how
    much of each record is parsed.
    """

    plan = work.plan("train")
    sel = Selection()
    seen_yt8m: set[str] = set()
    seen_youtube: set[str] = set()
    for name in shard_names("train"):
        videos = list(read(work.shard("train", name, plan[name], verify=verify)))
        sel.shards += 1
        for i, video in enumerate(videos):
            if not caches.resolved(video):
                resolve(videos, i)
                if not caches.resolved(video):
                    raise AssertionError(f"resolve left {video.yt8m_id} unresolved")
            sel.records += 1
            outcome = decide(caches, video)
            if isinstance(outcome, Accepted):
                if video.yt8m_id in seen_yt8m:
                    outcome = "duplicate_yt8m_id"
                elif outcome.youtube_id in seen_youtube:
                    outcome = "duplicate_youtube_id"
            if isinstance(outcome, str):
                sel.rejected[outcome] += 1
                continue
            seen_yt8m.add(video.yt8m_id)
            seen_youtube.add(outcome.youtube_id)
            if on_accept is not None:
                on_accept(name, i, video, outcome)
            sel.accepted += 1
            sel.last = (name, i)
            if sel.accepted == count:
                return sel
        print(f"{name} (#{sel.shards - 1:04d}): {len(videos)} records, "
              f"{sel.accepted:,} / {count:,} accepted", file=sys.stderr)
    raise RuntimeError(f"the train split has only {sel.accepted} acceptable videos, fewer than {count}")


def select_queries(work: Work, queries: int, on_video: Callable[[str, int, Video], None] | None = None,
                   verify: bool = True) -> list[str]:
    """Visit the first ``queries`` validate videos in order; returns the shards they come from."""

    plan = work.plan("validate")
    taken, used = 0, []
    for name in shard_names("validate"):
        if taken == queries:
            break
        used.append(name)
        for i, video in enumerate(read_videos(work.shard("validate", name, plan[name], verify=verify))):
            if on_video is not None:
                on_video(name, i, video)
            taken += 1
            if taken == queries:
                break
    if taken < queries:
        raise RuntimeError(f"the validate split has only {taken} videos, fewer than {queries}")
    return used


def download_query_shards(work: Work, queries: int) -> None:
    """Download the validate shards that hold the first ``queries`` videos.

    Only the records are counted (``build`` parses and checks them), and a
    present shard is not hashed again (its MD5 was checked at download).
    """

    plan = work.plan("validate")
    taken = 0
    for name in shard_names("validate"):
        taken += sum(1 for _ in read_tfrecord(work.shard("validate", name, plan[name], verify=False)))
        if taken >= queries:
            return
    raise RuntimeError(f"the validate split has only {taken} videos, fewer than {queries}")


# ---------------------------------------------------------------- fetch


def fetch(work: Work, count: int, queries: int, api_key: str | None, jobs: int = 16) -> Selection:
    """Download and look up until ``count`` train videos are accepted; resumable."""

    http = work.http
    assert http is not None
    # datasets/prepare.sh builds the dataset only when this file exists: a fetch
    # that stops, for example at the daily quota, must not leave an earlier one's.
    work.fetched_path().unlink(missing_ok=True)
    work.vocabulary_path()
    download_query_shards(work, queries)
    caches = Caches(work)
    api_calls = 0

    def resolve(videos: list[Video], start: int) -> None:
        """Map the IDs of the rest of the shard, then call the API once for the next batch.

        The ID lookups cost no quota, so the rest of the shard is mapped at once
        to keep the parallel lookups busy. The API batch takes the first
        API_BATCH unknown YouTube IDs from record ``start`` on, so the scan
        stops calling the API as soon as enough videos are accepted.
        """

        nonlocal api_calls
        rest = videos[start:]
        # A shard may hold an ID twice: look it up once, so the cache gets one row for it.
        missing = list(dict.fromkeys(v.yt8m_id for v in rest if v.yt8m_id not in caches.ids))
        if missing:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = {pool.submit(lookup_youtube_id, http, i): i for i in missing}
                try:
                    for future in as_completed(futures):
                        caches.add_id(futures[future], future.result())
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
        batch: list[str] = []
        for v in rest:
            youtube_id = caches.ids[v.yt8m_id]["youtube_id"]
            if youtube_id is not None and youtube_id not in caches.videos and youtube_id not in batch:
                batch.append(youtube_id)
                if len(batch) == API_BATCH:
                    break
        if not batch:
            return
        if api_key is None:
            raise RuntimeError("YOUTUBE_API_KEY is not set")
        items = fetch_videos(http, api_key, batch)
        api_calls += 1
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for youtube_id in batch:
            item = items.get(youtube_id)
            caches.add_video(youtube_id, fetched_at, None if item is None else keep_item(item))

    try:
        # A present shard is not hashed again: its MD5 was checked at download, and
        # build checks every shard it reads. Only the IDs are parsed.
        sel = select_base(work, count, caches, resolve, verify=False, read=read_video_ids)
    finally:
        print(f"videos.list calls in this run: {api_calls}", file=sys.stderr)
    print(f"accepted {sel.accepted:,} of {sel.records:,} records in {sel.shards} shards; "
          f"rejected: {dict(sel.rejected)}", file=sys.stderr)
    work.fetched_path().write_text(json.dumps({"count": count, "queries": queries}) + "\n", encoding="utf-8")
    return sel


# ---------------------------------------------------------------- build


def read_vocabulary(path: Path) -> list[dict]:
    """Return the rows of vocabulary.csv so that ``rows[i]`` is the label with Index ``i``.

    The published file lists every Index once but not in Index order, so sort by Index.
    """

    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["Index"]))
    if [int(r["Index"]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: Index is not a permutation of 0, 1, ..., {len(rows) - 1}")
    return rows


def build(work: Work, out: Path, count: int, queries: int) -> Path:
    """Write the dataset directory from the caches and shards, without network access."""

    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    vocabulary = read_vocabulary(work.vocabulary_path())
    caches = Caches(work, repair=False)  # build only reads the caches

    tmp = out.with_name(f".{out.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "attributes").mkdir(parents=True)
    try:
        write_dataset(work, tmp, count, queries, caches, vocabulary)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    return out


def write_dataset(work: Work, tmp: Path, count: int, queries: int, caches: Caches, vocabulary: list[dict]) -> None:
    def require_cached(videos: list[Video], i: int) -> None:
        raise RuntimeError(f"{videos[i].yt8m_id} has not been looked up; run the fetch step first")

    # Base: vectors straight into the .npy file, attributes and metadata in memory.
    base = np.lib.format.open_memmap(tmp / "youtube_rgb_base.npy", mode="w+", dtype=np.float32, shape=(count, DIM))
    labels: list[tuple[int, ...]] = []
    published = np.zeros(count, dtype=np.int32)
    views = np.zeros(count, dtype=np.int32)
    fetched: list[str] = []
    with (tmp / "youtube_rgb_base_meta.jsonl").open("w", encoding="utf-8") as meta:
        def on_accept(name: str, i: int, video: Video, a: Accepted) -> None:
            row = len(labels)
            base[row] = video.mean_rgb
            labels.append(video.labels)
            published[row], views[row] = a.published_at, a.view_count
            fetched.append(a.fetched_at)
            meta.write(json.dumps({"row_id": row, "yt8m_id": video.yt8m_id, "youtube_id": a.youtube_id,
                                   "shard": name, "record": i, "published_at": a.published_at,
                                   "view_count": a.view_count, "fetched_at": a.fetched_at, "api": a.item}) + "\n")

        sel = select_base(work, count, caches, require_cached, on_accept)
    base.flush()

    query = np.lib.format.open_memmap(tmp / "youtube_rgb_query.npy", mode="w+", dtype=np.float32,
                                      shape=(queries, DIM))
    with (tmp / "youtube_rgb_query_meta.jsonl").open("w", encoding="utf-8") as meta:
        taken = 0

        def on_query(name: str, i: int, video: Video) -> None:
            nonlocal taken
            query[taken] = video.mean_rgb
            meta.write(json.dumps({"row_id": taken, "yt8m_id": video.yt8m_id, "shard": name, "record": i}) + "\n")
            taken += 1

        query_shards = select_queries(work, queries, on_query)
    query.flush()

    attrs_index = write_attributes(tmp / "attributes", labels, published, views, vocabulary)

    files = ("youtube_rgb_base.npy", "youtube_rgb_query.npy", "youtube_rgb_base_meta.jsonl",
             "youtube_rgb_query_meta.jsonl")
    manifest = {
        "dataset": "youtube_rgb",
        "source": {
            "release": "YouTube-8M, May 2018, video-level features (mean_rgb)",
            "script": "datasets/prepare_youtube_rgb.py",
            "files": {str(p.relative_to(work.root)): sha256_file(p) for p in (
                work.plan_path("train"), work.plan_path("validate"), work.vocabulary_path(),
                caches.ids_path, caches.videos_path) if p.exists()},
        },
        "base": {
            "count": count, "dim": DIM, "dtype": "float32", "split": "train",
            "rule": "the first `count` accepted train videos in shard order (train0000, ...), then record order; "
                    "accepted: the YouTube ID lookup succeeds, the API returns publishedAt and viewCount, "
                    "both fit in int32, and neither ID was accepted before",
            "shards_scanned": sel.shards, "records_scanned": sel.records,
            "last_accepted": {"shard": sel.last[0], "record": sel.last[1]} if sel.last else None,
            "rejected": dict(sel.rejected),
            "fetched_at": {"min": min(fetched), "max": max(fetched)},
        },
        "query": {"count": queries, "dim": DIM, "dtype": "float32", "split": "validate",
                  "rule": "the first `count` validate videos in shard order, then record order",
                  "shards": query_shards},
        "normalized": False,
        "attributes_index_sha256": sha256_file(tmp / "attributes" / "attributes.json"),
        "attributes": [a["name"] for a in attrs_index["attributes"]],
        "files": {f: sha256_file(tmp / f) for f in files},
    }
    (tmp / "youtube_rgb_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write_attributes(root: Path, labels: list[tuple[int, ...]], published: np.ndarray, views: np.ndarray,
                     vocabulary: list[dict]) -> dict:
    """Write the attribute directory (bfct-bench ``src/bfct_bench/attributes.py``)."""

    n = len(labels)
    if any(lab >= len(vocabulary) or lab < 0 for ls in labels for lab in ls):
        raise ValueError("a video has a label outside vocabulary.csv")

    # The cardinality of a label attribute is its largest label plus one, as the
    # generator computes it from the files (bfct-bench src/bfct_bench/attributes.py); labels
    # that no base video has are not counted at the top end.
    def cardinality(flat: Iterator[int]) -> int:
        return max(flat, default=-1) + 1

    # label: the YT-8M label index (vocabulary.csv Index), as it is.
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(ls) for ls in labels])
    np.save(root / "label.offsets.npy", offsets)
    np.save(root / "label.labels.npy", np.fromiter(itertools.chain.from_iterable(labels), dtype=np.int32,
                                                   count=int(offsets[-1])))
    label_counts = Counter(itertools.chain.from_iterable(labels))
    (root / "label_vocabulary.json").write_text(json.dumps(
        [{"label": i, "name": r["Name"], "knowledge_graph_id": r["KnowledgeGraphId"], "vertical1": r["Vertical1"],
          "count": label_counts[i]} for i, r in enumerate(vocabulary)], indent=1) + "\n", encoding="utf-8")

    # vertical1: the set of Vertical1 of a video's labels; numbered by count descending, then name.
    vertical_of = [r["Vertical1"] for r in vocabulary]
    sets = [sorted({vertical_of[lab] for lab in ls}) for ls in labels]
    v_counts = Counter(itertools.chain.from_iterable(sets))
    names = sorted(set(vertical_of), key=lambda s: (-v_counts[s], s))
    number = {s: i for i, s in enumerate(names)}
    v_lists = [sorted(number[s] for s in vs) for vs in sets]
    v_offsets = np.zeros(n + 1, dtype=np.int64)
    v_offsets[1:] = np.cumsum([len(vs) for vs in v_lists])
    np.save(root / "vertical1.offsets.npy", v_offsets)
    np.save(root / "vertical1.labels.npy", np.fromiter(itertools.chain.from_iterable(v_lists), dtype=np.int32,
                                                       count=int(v_offsets[-1])))
    (root / "vertical1_labels.json").write_text(json.dumps(
        [{"label": i, "vertical1": s, "count": v_counts[s]} for i, s in enumerate(names)], indent=1) + "\n",
        encoding="utf-8")

    np.save(root / "published_at.npy", published.astype(np.int32))
    np.save(root / "view_count.npy", views.astype(np.int32))

    def digests(*files: str) -> dict[str, str]:
        return {f: sha256_file(root / f) for f in files}

    index = {
        "dataset": "youtube_rgb",
        "count": n,
        "source": {"script": "datasets/prepare_youtube_rgb.py",
                   "metadata": "youtube_rgb_base_meta.jsonl of the dataset directory"},
        "attributes": [
            {"name": "label", "kind": "label", "cardinality": cardinality(itertools.chain.from_iterable(labels)),
             "rule": "YT-8M labels of the video; label = vocabulary.csv Index",
             "mapping": "label_vocabulary.json",
             "files": digests("label.offsets.npy", "label.labels.npy", "label_vocabulary.json")},
            {"name": "vertical1", "kind": "label", "cardinality": cardinality(itertools.chain.from_iterable(v_lists)),
             "rule": "the set of vocabulary.csv Vertical1 of the video's labels; numbered by count descending, "
                     "then name",
             "mapping": "vertical1_labels.json",
             "files": digests("vertical1.offsets.npy", "vertical1.labels.npy", "vertical1_labels.json")},
            {"name": "published_at", "kind": "numeric", "dtype": "int32",
             "rule": "snippet.publishedAt of the YouTube Data API v3, Unix seconds",
             "files": digests("published_at.npy")},
            {"name": "view_count", "kind": "numeric", "dtype": "int32",
             "rule": "statistics.viewCount of the YouTube Data API v3 at fetch time (see fetched_at)",
             "files": digests("view_count.npy")},
        ],
    }
    (root / "attributes.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


# ---------------------------------------------------------------- CLI


@final
class Lock:
    """An exclusive lock file in the work directory, so two runs do not append to the caches at once."""

    def __init__(self, root: Path) -> None:
        self.path = root / "lock"

    def __enter__(self) -> Lock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"{self.path} exists: another run is active, or delete it after a crash") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc: object) -> None:
        self.path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    for step in ("fetch", "build"):
        p = sub.add_parser(step)
        p.add_argument("--work", type=Path, required=True, help="work directory (shards and caches)")
        p.add_argument("--count", type=int, default=1_000_000, help="number of base vectors (default 1000000)")
        p.add_argument("--queries", type=int, default=10_000, help="number of query vectors (default 10000)")
        if step == "fetch":
            p.add_argument("--mirror", choices=("us", "eu", "asia"), default="us", help="YT-8M download mirror")
            p.add_argument("--jobs", type=int, default=16, help="parallel YT-8M ID lookups (default 16)")
        else:
            p.add_argument("--out", type=Path, required=True, help="dataset directory to create")
    args = parser.parse_args(argv)
    if args.count < 1 or args.queries < 1:
        parser.error("--count and --queries must be positive")
    if args.step == "fetch" and not os.environ.get("YOUTUBE_API_KEY"):
        parser.error("set the YouTube Data API v3 key in the environment variable YOUTUBE_API_KEY")

    with Lock(args.work):
        if args.step == "fetch":
            work = Work(args.work, Http(), mirror=args.mirror)
            try:
                fetch(work, args.count, args.queries, os.environ.get("YOUTUBE_API_KEY"), jobs=args.jobs)
            except QuotaExceeded as e:
                print(f"stopped: {e}", file=sys.stderr)
                return 3
        else:
            print(build(Work(args.work, offline=True), args.out, args.count, args.queries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
