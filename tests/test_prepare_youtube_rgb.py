"""Tests of prepare_youtube_rgb.py against a fake YT-8M server and a fake YouTube Data API."""

from __future__ import annotations

import hashlib
import http.client
import json
import struct
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))

import prepare_youtube_rgb as p

# ---------------------------------------------------------------- encoding helpers


def varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def field(number: int, payload: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def example(yt8m_id: str, labels: list[int], rgb: np.ndarray) -> bytes:
    feats = {
        "id": field(1, field(1, yt8m_id.encode())),
        "labels": field(3, field(1, b"".join(varint(x) for x in labels))),
        "mean_rgb": field(2, field(1, rgb.astype("<f4").tobytes())),
        "mean_audio": field(2, field(1, np.zeros(128, "<f4").tobytes())),
    }
    entries = b"".join(field(1, field(1, k.encode()) + field(2, v)) for k, v in feats.items())
    return field(1, entries)


def tfrecord(records: list[bytes]) -> bytes:
    return b"".join(struct.pack("<Q", len(r)) + b"\0" * 4 + r + b"\0" * 4 for r in records)


def vector(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(p.DIM).astype(np.float32)


# Like the published file, the rows are not in Index order.
VOCABULARY = (
    "Index,TrainVideoCount,KnowledgeGraphId,Name,WikiUrl,Vertical1,Vertical2,Vertical3,WikiDescription\n"
    "0,10,/m/0,Game,u,Games,,,d\n"
    "2,10,/m/2,Guitar,u,Arts & Entertainment,,,d\n"
    "1,10,/m/1,Car,u,Autos & Vehicles,,,d\n"
    "3,10,/m/3,Racing game,u,Games,,,d\n"
)

# Train videos by shard: (yt8m id, labels, youtube id or None, API item or None).
OK = {"snippet": {"publishedAt": "2015-01-02T03:04:05Z"}, "statistics": {"viewCount": "1234"},
      "contentDetails": {"duration": "PT1M"}}
TRAIN = {
    "trainaa.tfrecord": [
        ("A1", [0, 3], "ytA", OK),                                                  # accepted, row 0
        ("B1", [1], None, None),                                                    # no_youtube_id
        ("C1", [2], "ytC", None),                                                   # not_found
        ("D1", [1], "ytD", {"snippet": {"publishedAt": "2015-01-02T03:04:05Z"}, "statistics": {}}),  # no_view_count
    ],
    "trainab.tfrecord": [
        ("E1", [0], "ytE", {"snippet": {"publishedAt": "2015-01-02T03:04:05Z"},
                            "statistics": {"viewCount": str(2**31)}}),             # view_count_out_of_range
        ("F1", [2, 1], "ytF", {"snippet": {"publishedAt": "2010-06-01T00:00:00Z"},
                               "statistics": {"viewCount": "7"}}),                 # accepted, row 1
        ("G1", [0], "ytA", OK),                                                     # duplicate_youtube_id
        ("H1", [], "ytH", OK),                                                      # accepted, row 2 (no labels)
        ("I1", [0], "ytI", OK),                                                     # beyond the count
    ],
}
VALIDATE = {"validateaa.tfrecord": [("Q1", [0], None, None), ("Q2", [1], None, None)],
            "validateab.tfrecord": [("Q3", [2], None, None)]}


def shard_bytes(rows, seed0: int) -> bytes:
    return tfrecord([example(i, labels, vector(seed0 + k)) for k, (i, labels, _, _) in enumerate(rows)])


class FakeHttp(p.Http):
    """Serves plans, shards, vocabulary, ID lookups and videos.list from the tables above."""

    def __init__(self, quota_after: int | None = None) -> None:
        self.shards = {"train": {n: shard_bytes(r, 100 * k) for k, (n, r) in enumerate(TRAIN.items())},
                       "validate": {n: shard_bytes(r, 1000 + 100 * k) for k, (n, r) in enumerate(VALIDATE.items())}}
        self.ids = {i: yt for rows in TRAIN.values() for i, _, yt, _ in rows}
        self.items = {yt: item for rows in TRAIN.values() for _, _, yt, item in rows if yt and item}
        self.quota_after = quota_after
        self.api_calls = 0
        self.urls: list[str] = []

    def get(self, url: str) -> tuple[int, bytes]:
        self.urls.append(url)
        u = urllib.parse.urlparse(url)
        if u.path.startswith("/2/download_plans/video_"):
            split = u.path.rsplit("_", 1)[1].removesuffix(".json")
            shards = self.shards[split]
            # Every expected shard is listed; the unserved ones get a dummy MD5.
            files = {n: hashlib.md5(shards[n]).hexdigest() if n in shards else "0" * 32 for n in p.shard_names(split)}
            return 200, json.dumps({"files": files}).encode()
        if u.path.startswith("/2/video/"):
            _, _, _, split, name = u.path.split("/")
            return (200, self.shards[split][name]) if name in self.shards[split] else (404, b"")
        if u.path.startswith("/2/j/i/"):
            yt8m_id = u.path.rsplit("/", 1)[1].removesuffix(".js")
            yt = self.ids.get(yt8m_id)
            return (200, f'i("{yt8m_id}","{yt}");'.encode()) if yt else (403, b"<Error>AccessDenied</Error>")
        if u.path.endswith("vocabulary.csv"):
            return 200, VOCABULARY.encode()
        if u.path == "/youtube/v3/videos":
            if self.quota_after is not None and self.api_calls >= self.quota_after:
                return 403, json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode()
            self.api_calls += 1
            ids = urllib.parse.parse_qs(u.query)["id"][0].split(",")
            assert len(ids) <= p.API_BATCH
            items = [dict(self.items[i], id=i) for i in ids if i in self.items]
            return 200, json.dumps({"items": items}).encode()
        return 404, b""


def run_fetch(work_dir: Path, http: FakeHttp, count: int = 3, queries: int = 3) -> p.Selection:
    return p.fetch(p.Work(work_dir, http), count, queries, api_key="KEY", jobs=2)


# ---------------------------------------------------------------- tests


def test_parse_example_roundtrip():
    rgb = vector(7)
    features = p.parse_example(example("Ab", [5, 3, 5], rgb))
    assert features["id"] == [b"Ab"]
    assert features["labels"] == [5, 3, 5]
    assert np.array_equal(features["mean_rgb"], rgb)


def test_shard_order_follows_download_py():
    names = p.shard_names("train")
    assert len(names) == 3844
    assert names[0] == "trainaa.tfrecord" and names[1] == "trainab.tfrecord"
    assert names[26] == "trainaA.tfrecord" and names[-1] == "train99.tfrecord"


def test_fetch_and_build(tmp_path):
    http = FakeHttp()
    sel = run_fetch(tmp_path / "work", http)
    assert sel.accepted == 3 and sel.last == ("trainab.tfrecord", 3)
    assert sel.rejected["no_youtube_id"] == 1 and sel.rejected["not_found"] == 1
    assert sel.rejected["no_view_count"] == 1 and sel.rejected["view_count_out_of_range"] == 1
    assert sel.rejected["duplicate_youtube_id"] == 1
    # The key is sent only to the API.
    assert all("KEY" not in url for url in http.urls if "googleapis" not in url)

    out = p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 3, 3)
    base = np.load(out / "youtube_rgb_base.npy")
    assert np.array_equal(base, np.stack([vector(0), vector(101), vector(103)]))
    query = np.load(out / "youtube_rgb_query.npy")
    assert np.array_equal(query, np.stack([vector(1000), vector(1001), vector(1100)]))

    attrs = out / "attributes"
    vocabulary = json.loads((attrs / "label_vocabulary.json").read_text())
    assert [(v["label"], v["name"]) for v in vocabulary] == [(0, "Game"), (1, "Car"), (2, "Guitar"), (3, "Racing game")]
    assert np.array_equal(np.load(attrs / "label.offsets.npy"), [0, 2, 4, 4])
    assert np.array_equal(np.load(attrs / "label.labels.npy"), [0, 3, 1, 2])
    # Vertical1: Games (row 0), Arts & Entertainment and Autos & Vehicles (row 1); all count 1, so by name.
    names = [v["vertical1"] for v in json.loads((attrs / "vertical1_labels.json").read_text())]
    assert names == ["Arts & Entertainment", "Autos & Vehicles", "Games"]
    assert np.array_equal(np.load(attrs / "vertical1.offsets.npy"), [0, 1, 3, 3])
    assert np.array_equal(np.load(attrs / "vertical1.labels.npy"), [2, 0, 1])
    assert np.array_equal(np.load(attrs / "published_at.npy"), [1420167845, 1275350400, 1420167845])
    assert np.array_equal(np.load(attrs / "view_count.npy"), [1234, 7, 1234])
    assert np.load(attrs / "view_count.npy").dtype == np.int32

    index = json.loads((attrs / "attributes.json").read_text())
    assert index["count"] == 3
    for attr in index["attributes"]:
        for name, digest in attr["files"].items():
            assert hashlib.sha256((attrs / name).read_bytes()).hexdigest() == digest

    meta = [json.loads(line) for line in (out / "youtube_rgb_base_meta.jsonl").read_text().splitlines()]
    assert [(m["yt8m_id"], m["youtube_id"], m["shard"], m["record"]) for m in meta] == [
        ("A1", "ytA", "trainaa.tfrecord", 0), ("F1", "ytF", "trainab.tfrecord", 1),
        ("H1", "ytH", "trainab.tfrecord", 3)]
    manifest = json.loads((out / "youtube_rgb_manifest.json").read_text())
    assert manifest["base"]["records_scanned"] == 8
    assert manifest["query"]["shards"] == ["validateaa.tfrecord", "validateab.tfrecord"]
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_quota_exhaustion_resumes_with_the_same_result(tmp_path):
    with pytest.raises(p.QuotaExceeded):
        run_fetch(tmp_path / "a", FakeHttp(quota_after=1))  # the second shard's call fails
    ids = p.load_cache(tmp_path / "a" / "cache" / "yt8m_ids.jsonl", "id")
    assert set(ids) >= {"A1", "B1", "C1", "D1"}
    marker = tmp_path / "a" / "fetched.json"  # what prepare.sh takes as a finished fetch
    assert not marker.exists()

    http = FakeHttp()
    run_fetch(tmp_path / "a", http)
    assert http.api_calls == 1  # only the second shard is looked up again
    assert json.loads(marker.read_text()) == {"count": 3, "queries": 3}
    run_fetch(tmp_path / "b", FakeHttp())
    a = p.build(p.Work(tmp_path / "a", offline=True), tmp_path / "out_a", 3, 3)
    b = p.build(p.Work(tmp_path / "b", offline=True), tmp_path / "out_b", 3, 3)
    for name in ("youtube_rgb_base.npy", "youtube_rgb_base_meta.jsonl"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_build_needs_the_caches(tmp_path):
    run_fetch(tmp_path / "work", FakeHttp(), count=1)
    with pytest.raises(RuntimeError, match="run the fetch step first"):
        p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 3, 3)
    assert not (tmp_path / "out").exists()


def test_fetch_fails_when_the_split_runs_out(tmp_path, monkeypatch):
    # A split of only the two served shards.
    real = p.shard_names
    monkeypatch.setattr(p, "shard_names", lambda split: real(split)[:2])
    run_fetch(tmp_path / "work", FakeHttp())  # its marker must not outlive the next, unfinished fetch
    with pytest.raises(RuntimeError, match="fewer than 10"):
        run_fetch(tmp_path / "work", FakeHttp(), count=10)
    assert not (tmp_path / "work" / "fetched.json").exists()


def test_load_cache_drops_an_incomplete_last_line(tmp_path):
    path = tmp_path / "c.jsonl"
    text = '{"id": "a", "youtube_id": "x"}\n{"id": "b", "you'
    path.write_text(text, encoding="utf-8")
    assert list(p.load_cache(path, "id", repair=False)) == ["a"]
    assert path.read_text(encoding="utf-8") == text  # without repair, the file is left as it is
    assert list(p.load_cache(path, "id")) == ["a"]
    assert path.read_text(encoding="utf-8") == '{"id": "a", "youtube_id": "x"}\n'


def test_build_does_not_change_the_caches(tmp_path):
    run_fetch(tmp_path / "work", FakeHttp())
    path = tmp_path / "work" / "cache" / "yt8m_ids.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write('{"id": "Z')  # an interrupted append
    before = path.read_bytes()
    p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 3, 3)
    assert path.read_bytes() == before


def test_shard_md5_mismatch_is_reported_by_build(tmp_path):
    http = FakeHttp()
    run_fetch(tmp_path / "work", http, count=1)
    shard = tmp_path / "work" / "shards" / "train" / "trainaa.tfrecord"
    data = bytearray(shard.read_bytes())
    data[-1] ^= 1  # the last record's CRC, which the reader does not check
    shard.write_bytes(bytes(data))
    run_fetch(tmp_path / "work", http, count=1)  # fetch does not hash a present shard again
    with pytest.raises(ValueError, match="MD5"):
        p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 1, 3)


def test_read_video_ids_matches_read_videos(tmp_path):
    path = tmp_path / "s.tfrecord"
    path.write_bytes(shard_bytes(TRAIN["trainab.tfrecord"], 0))
    assert [v.yt8m_id for v in p.read_video_ids(path)] == [v.yt8m_id for v in p.read_videos(path)]


def test_a_repeated_id_is_looked_up_once(tmp_path, monkeypatch):
    monkeypatch.setitem(TRAIN, "trainaa.tfrecord", [*TRAIN["trainaa.tfrecord"], ("A1", [0], "ytA", OK)])
    http = FakeHttp()
    sel = run_fetch(tmp_path / "work", http)
    assert sel.rejected["duplicate_yt8m_id"] == 1
    assert sum(url.endswith("/A1.js") for url in http.urls) == 1
    rows = (tmp_path / "work" / "cache" / "yt8m_ids.jsonl").read_text().splitlines()
    assert sum(json.loads(r)["id"] == "A1" for r in rows) == 1


def test_label_cardinality_is_the_largest_label_plus_one(tmp_path):
    # Labels 2 and 3 (and the vertical "Z") are in the vocabulary but in no video.
    vocabulary = [{"Name": f"n{i}", "KnowledgeGraphId": f"/m/{i}", "Vertical1": v}
                  for i, v in enumerate(["A", "B", "A", "Z"])]
    index = p.write_attributes(tmp_path, [(0,), (0, 1)], np.zeros(2, np.int32), np.zeros(2, np.int32), vocabulary)
    cardinality = {a["name"]: a.get("cardinality") for a in index["attributes"]}
    assert cardinality["label"] == 2 and cardinality["vertical1"] == 2


def test_fetch_stops_calling_the_api_once_enough_are_accepted(tmp_path, monkeypatch):
    # One ID per call: ytA (call 1) is accepted with --count 1, so no second call may be made,
    # and build needs only the records up to the last accepted one.
    monkeypatch.setattr(p, "API_BATCH", 1)
    http = FakeHttp(quota_after=1)
    sel = run_fetch(tmp_path / "work", http, count=1)
    assert sel.accepted == 1 and http.api_calls == 1
    out = p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 1, 3)
    assert np.array_equal(np.load(out / "youtube_rgb_base.npy"), vector(0)[None])


def test_build_needs_the_api_results_of_the_scanned_records(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "API_BATCH", 1)
    run_fetch(tmp_path / "work", FakeHttp(), count=1)  # ytC (record 2) is not looked up
    with pytest.raises(RuntimeError, match="C1 has not been looked up"):
        p.build(p.Work(tmp_path / "work", offline=True), tmp_path / "out", 2, 3)


class _Response:
    """A stand-in for ``urlopen``'s response; ``body=None`` ends early, as on a dropped connection."""

    status = 200

    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        if self.body is None:
            raise http.client.IncompleteRead(b"par", 10)
        return self.body


def test_truncated_body_is_retried(monkeypatch):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return _Response(None if len(calls) == 1 else b"ok")

    monkeypatch.setattr(p.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    assert p.get_with_retry(p.Http(), "http://example.org/x") == (200, b"ok")
    assert len(calls) == 2
