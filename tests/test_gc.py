"""End-to-end tests for blob garbage collection.

Covers orphan cleanup, shared layers, untagged/nested references, the
abort-on-any-problem rule (corrupt/missing/unknown references delete
nothing), in-flight release protection, concurrent runs and delete
failures.
"""

import os
import threading
import time

import pytest

from app.oci import (
    MT_OCI_INDEX,
    MT_OCI_MANIFEST,
    OciLayout,
    canonical_json,
)
from app.sampledata import build_sample_layout
from app.server import create_app

TERMINAL = {"done", "failed", "stale"}

CONFIG_MT = "application/vnd.oci.image.config.v1+json"
LAYER_MT = "application/vnd.oci.image.layer.v1.tar"


@pytest.fixture()
def layout_path(tmp_path):
    path = tmp_path / "layout"
    build_sample_layout(str(path))
    return str(path)


@pytest.fixture()
def client(layout_path):
    return create_app(layout_path, chunk_size=64).test_client()


def wait_gc(client, job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/gc/{job_id}").get_json()["job"]
        if job["status"] in TERMINAL:
            return job
        time.sleep(0.02)
    raise TimeoutError(f"gc job {job_id} still running")


def run_gc(client, timeout=15):
    resp = client.post("/api/gc")
    assert resp.status_code == 202
    return wait_gc(client, resp.get_json()["job"]["id"], timeout)


def wait_release(client, job_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/releases/{job_id}").get_json()["job"]
        if job["status"] in {"done", "failed", "conflict"}:
            return job
        time.sleep(0.02)
    raise TimeoutError(f"release job {job_id} still running")


def post_release(client, tag, amd64, arm64, expected):
    return client.post("/api/releases", json={
        "tag": tag, "amd64": amd64, "arm64": arm64,
        "expected_tag_digest": expected,
    })


def digest_by_tag(client):
    out = {}
    for cand in client.get("/api/overview").get_json()["candidates"]:
        for tag in cand["tags"]:
            out[tag] = cand["digest"]
    return out


def blob_files(layout_path):
    blob_dir = os.path.join(layout_path, "blobs", "sha256")
    return set(os.listdir(blob_dir))


def write_image_blobs(layout, layer_descriptors):
    """Write config + manifest blobs for the given layer descriptors.
    Returns ``(manifest_descriptor, [all written digests])``."""
    config = {
        "architecture": "amd64",
        "os": "linux",
        "config": {"Labels": {}},
        "rootfs": {"type": "layers", "diff_ids": []},
    }
    config_bytes = canonical_json(config)
    config_digest = layout.write_blob(config_bytes)
    manifest = {
        "schemaVersion": 2,
        "mediaType": MT_OCI_MANIFEST,
        "config": {"mediaType": CONFIG_MT, "digest": config_digest,
                   "size": len(config_bytes)},
        "layers": layer_descriptors,
    }
    manifest_bytes = canonical_json(manifest)
    manifest_digest = layout.write_blob(manifest_bytes)
    desc = {"mediaType": MT_OCI_MANIFEST, "digest": manifest_digest,
            "size": len(manifest_bytes)}
    return desc, [manifest_digest, config_digest]


def write_layer(layout, payload):
    digest = layout.write_blob(payload)
    return {"mediaType": LAYER_MT, "digest": digest, "size": len(payload)}


# ---------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------

def test_gc_deletes_unreferenced_blobs(client, layout_path):
    layout = OciLayout(layout_path)
    before = blob_files(layout_path)

    # Orphans of every kind: layer, config, manifest and a nested index.
    layer = write_layer(layout, b"orphan layer payload")
    manifest_desc, manifest_digests = write_image_blobs(layout, [layer])
    index = {"schemaVersion": 2, "mediaType": MT_OCI_INDEX,
             "manifests": [manifest_desc]}
    index_bytes = canonical_json(index)
    index_digest = layout.write_blob(index_bytes)

    orphans = {layer["digest"], index_digest} | set(manifest_digests)
    expected_bytes = (len(b"orphan layer payload") + len(index_bytes)
                      + sum(os.path.getsize(layout.blob_path(d))
                            for d in manifest_digests))

    job = run_gc(client)
    assert job["status"] == "done", job
    result = job["result"]
    assert result["deleted_files"] == 4
    assert result["deleted_bytes"] == expected_bytes
    assert result["failures"] == []
    assert result["candidates"] == 4
    assert result["referenced"] > 0

    for digest in orphans:
        assert not os.path.isfile(layout.blob_path(digest))
    assert blob_files(layout_path) == before
    # Referenced content is untouched.
    assert client.get("/api/tags/demo:latest").status_code == 200


def test_gc_clean_layout_deletes_nothing(client, layout_path):
    before = blob_files(layout_path)
    job = run_gc(client)
    assert job["status"] == "done"
    assert job["result"]["deleted_files"] == 0
    assert job["result"]["deleted_bytes"] == 0
    assert blob_files(layout_path) == before


def test_gc_keeps_shared_layer(client, layout_path):
    """An orphan manifest shares a layer with a tagged image: the layer
    stays, the manifest's own config/layer go."""
    layout = OciLayout(layout_path)
    tagged = layout.read_json_blob(layout.tags()["demo:1.0.0-amd64"])
    shared_layer = tagged["layers"][0]

    own_layer = write_layer(layout, b"only the orphan uses this")
    manifest_desc, manifest_digests = write_image_blobs(
        layout, [shared_layer, own_layer])

    job = run_gc(client)
    assert job["status"] == "done", job
    assert job["result"]["deleted_files"] == 3  # manifest + config + own layer
    # Shared layer survives; the orphan-only files are gone.
    layout.verify_blob(shared_layer["digest"], shared_layer["size"])
    assert not os.path.isfile(layout.blob_path(own_layer["digest"]))
    for digest in manifest_digests:
        assert not os.path.isfile(layout.blob_path(digest))
    # The tagged image still fully verifies.
    detail = client.get("/api/tags/demo:1.0.0-amd64").get_json()
    assert detail["manifest"]["architecture"] == "amd64"


def test_gc_untagged_entries_and_nested_index_count_as_references(
        client, layout_path):
    layout = OciLayout(layout_path)
    # Image A: listed in index.json without any tag annotation.
    layer_a = write_layer(layout, b"layer of untagged entry")
    desc_a, digests_a = write_image_blobs(layout, [layer_a])
    # Image B: reachable only through an untagged nested index.
    layer_b = write_layer(layout, b"layer behind nested index")
    desc_b, digests_b = write_image_blobs(layout, [layer_b])
    nested = {"schemaVersion": 2, "mediaType": MT_OCI_INDEX,
              "manifests": [desc_b]}
    nested_bytes = canonical_json(nested)
    nested_digest = layout.write_blob(nested_bytes)

    index = layout.read_index()
    index["manifests"].append(dict(desc_a))  # no annotations -> untagged
    index["manifests"].append({"mediaType": MT_OCI_INDEX,
                               "digest": nested_digest,
                               "size": len(nested_bytes)})
    layout.write_index(index)

    job = run_gc(client)
    assert job["status"] == "done", job
    assert job["result"]["deleted_files"] == 0
    kept = (set(digests_a) | set(digests_b)
            | {nested_digest, layer_a["digest"], layer_b["digest"]})
    for digest in kept:
        assert os.path.isfile(layout.blob_path(digest)), digest


def test_gc_ignores_non_digest_files(client, layout_path):
    layout = OciLayout(layout_path)
    blob_dir = os.path.join(layout_path, "blobs", "sha256")
    stray = ["partial.tmp-123-1", "nothex", "ABCDEF" * 2]
    for name in stray:
        with open(os.path.join(blob_dir, name), "wb") as fh:
            fh.write(b"not a digest file")
    os.mkdir(os.path.join(blob_dir, "d" * 64))  # directory, not a file
    orphan = layout.write_blob(b"real orphan")

    job = run_gc(client)
    assert job["status"] == "done", job
    assert job["result"]["deleted_files"] == 1
    assert not os.path.isfile(layout.blob_path(orphan))
    for name in stray:
        assert os.path.isfile(os.path.join(blob_dir, name))
    assert os.path.isdir(os.path.join(blob_dir, "d" * 64))


# ---------------------------------------------------------------------
# abort rules: nothing is deleted when references cannot be traced
# ---------------------------------------------------------------------

def _flip_byte(path, offset=100):
    with open(path, "r+b") as fh:
        fh.seek(offset)
        fh.write(bytes([fh.read(1)[0] ^ 0xFF]))


def test_gc_aborts_on_corrupt_manifest(client, layout_path):
    layout = OciLayout(layout_path)
    before = blob_files(layout_path)
    victim = layout.tags()["demo:1.1.0-amd64"]["digest"]
    _flip_byte(layout.blob_path(victim))
    orphan = layout.write_blob(b"orphan that must survive")

    job = run_gc(client)
    assert job["status"] == "failed"
    assert "校验失败" in job["message"]
    assert victim in job["message"]
    # 本轮一个文件也不删
    assert os.path.isfile(layout.blob_path(orphan))
    assert blob_files(layout_path) == before | {orphan.split(":", 1)[1]}


def test_gc_aborts_on_missing_blob(client, layout_path):
    layout = OciLayout(layout_path)
    ghost = "sha256:" + "ab" * 32
    index = layout.read_index()
    index["manifests"].append({"mediaType": MT_OCI_MANIFEST,
                               "digest": ghost, "size": 10})
    layout.write_index(index)
    orphan = layout.write_blob(b"orphan that must survive")

    job = run_gc(client)
    assert job["status"] == "failed"
    assert "校验失败" in job["message"] or "读取失败" in job["message"]
    assert os.path.isfile(layout.blob_path(orphan))


def test_gc_aborts_on_unknown_entry_type(client, layout_path):
    layout = OciLayout(layout_path)
    mystery = layout.write_blob(b"what am I")
    index = layout.read_index()
    index["manifests"].append({"mediaType": "application/vnd.unknown+json",
                               "digest": mystery, "size": 9})
    layout.write_index(index)
    orphan = layout.write_blob(b"orphan that must survive")

    job = run_gc(client)
    assert job["status"] == "failed"
    assert "无法辨认" in job["message"]
    assert os.path.isfile(layout.blob_path(orphan))
    assert os.path.isfile(layout.blob_path(mystery))


def test_gc_aborts_on_unknown_layer_type(client, layout_path):
    layout = OciLayout(layout_path)
    weird = {"mediaType": "application/vnd.oci.image.layer.v1.weird",
             "digest": layout.write_blob(b"weird layer"), "size": 11}
    manifest_desc, _ = write_image_blobs(layout, [weird])
    index = layout.read_index()
    index["manifests"].append(dict(manifest_desc))  # untagged but traced
    layout.write_index(index)
    orphan = layout.write_blob(b"orphan that must survive")

    job = run_gc(client)
    assert job["status"] == "failed"
    assert "无法辨认" in job["message"]
    assert os.path.isfile(layout.blob_path(orphan))
    assert os.path.isfile(layout.blob_path(weird["digest"]))


# ---------------------------------------------------------------------
# concurrency
# ---------------------------------------------------------------------

def test_gc_protects_in_flight_release_and_untagged_index(layout_path):
    """Release A stalls after writing its index blob but before moving the
    tag; meanwhile the candidate tags are retargeted so A's manifests drop
    out of index.json.  GC must keep A's manifests, their blobs and the
    written-but-untagged index until A ends."""
    entered_gate = threading.Event()
    release_gate = threading.Event()

    def tag_hook(job):
        if job.tag == "demo:latest":
            entered_gate.set()
            assert release_gate.wait(15)

    app = create_app(layout_path, chunk_size=1024, pre_tag_hook=tag_hook)
    client = app.test_client()
    layout = OciLayout(layout_path)
    digests = digest_by_tag(client)
    old = client.get("/api/tags/demo:latest").get_json()["descriptor"]["digest"]

    orphan = layout.write_blob(b"collectable orphan")
    resp = post_release(client, "demo:latest",
                        digests["demo:1.1.0-amd64"], digests["demo:1.1.0-arm64"],
                        old)
    assert resp.status_code == 202
    job_a_id = resp.get_json()["job"]["id"]
    assert entered_gate.wait(15), "release never reached the pre-tag gate"

    # 候选标签改指：1.1.0 的两个清单不再被 index.json 引用
    layout.update_tag("demo:1.1.0-amd64",
                      layout.find_descriptor(digests["demo:1.0.0-amd64"]),
                      expected_digest=digests["demo:1.1.0-amd64"])
    layout.update_tag("demo:1.1.0-arm64",
                      layout.find_descriptor(digests["demo:1.0.0-arm64"]),
                      expected_digest=digests["demo:1.1.0-arm64"])

    gc_job = run_gc(client)
    assert gc_job["status"] == "done", gc_job
    assert gc_job["result"]["deleted_files"] == 1  # only the true orphan
    assert not os.path.isfile(layout.blob_path(orphan))

    # 已受理发布用到的文件与已写出未挂标签的索引都还在
    manager = app.extensions["release_manager"]
    written_index = manager.get(job_a_id).written_index_digest
    assert written_index is not None
    layout.verify_blob(written_index)
    layout.verify_blob(digests["demo:1.1.0-amd64"])
    layout.verify_blob(digests["demo:1.1.0-arm64"])

    release_gate.set()
    job_a = wait_release(client, job_a_id)
    assert job_a["status"] == "done"
    detail = client.get("/api/tags/demo:latest").get_json()
    assert detail["descriptor"]["digest"] == job_a["result"]["index_digest"]
    layout.verify_blob(detail["descriptor"]["digest"],
                       detail["descriptor"]["size"])


def test_gc_scans_while_tags_stay_queryable_and_releases_proceed(layout_path):
    """GC stalls right after its first scan; during the stall the live tag
    is queryable and another release commits.  The release changes
    index.json, so GC re-scans once and still finishes correctly."""
    scanned = threading.Event()
    scan_gate = threading.Event()
    calls = {"n": 0}

    def hook(job):
        calls["n"] += 1
        if calls["n"] == 1:
            scanned.set()
            assert scan_gate.wait(15)

    app = create_app(layout_path, chunk_size=1024, gc_post_scan_hook=hook)
    client = app.test_client()
    layout = OciLayout(layout_path)
    orphan = layout.write_blob(b"orphan from before the scan")

    resp = client.post("/api/gc")
    assert resp.status_code == 202
    gc_id = resp.get_json()["job"]["id"]
    assert scanned.wait(15), "GC never reached the post-scan gate"

    # 扫描期间：现役标签可查
    assert client.get("/api/tags/demo:latest").status_code == 200
    # 其他发布照常完成
    digests = digest_by_tag(client)
    resp_b = post_release(client, "demo:next",
                          digests["demo:1.1.0-amd64"], digests["demo:1.1.0-arm64"],
                          "")
    assert resp_b.status_code == 202
    job_b = wait_release(client, resp_b.get_json()["job"]["id"])
    assert job_b["status"] == "done"

    scan_gate.set()
    gc_job = wait_gc(client, gc_id)
    assert gc_job["status"] == "done", gc_job
    assert gc_job["result"]["rescans"] == 1  # index.json changed mid-run
    assert gc_job["result"]["deleted_files"] == 1
    assert not os.path.isfile(layout.blob_path(orphan))
    # 发布结果完好：新标签的索引与两架构清单都在
    detail = client.get("/api/tags/demo:next").get_json()
    layout.verify_blob(detail["descriptor"]["digest"],
                       detail["descriptor"]["size"])
    for m in detail["index"]["manifests"]:
        layout.verify_blob(m["digest"], m["size"])


def test_gc_stale_when_index_keeps_changing(layout_path):
    """index.json changes after every scan attempt -> the run reports
    stale and deletes nothing."""
    layout = OciLayout(layout_path)

    def hook(job):
        index = layout.read_index()
        entry = dict(index["manifests"][0])
        annotations = dict(entry.get("annotations") or {})
        annotations["gc-test.example/scratch"] = str(time.time_ns())
        entry["annotations"] = annotations
        index["manifests"][0] = entry
        layout.write_index(index)

    app = create_app(layout_path, chunk_size=1024, gc_post_scan_hook=hook)
    client = app.test_client()
    orphan = layout.write_blob(b"never collected this round")

    job = run_gc(client)
    assert job["status"] == "stale"
    assert "重新回收" in job["message"]
    assert os.path.isfile(layout.blob_path(orphan))


def test_gc_rejects_concurrent_run(layout_path):
    scanned = threading.Event()
    scan_gate = threading.Event()

    def hook(job):
        scanned.set()
        assert scan_gate.wait(15)

    app = create_app(layout_path, chunk_size=1024, gc_post_scan_hook=hook)
    client = app.test_client()
    resp = client.post("/api/gc")
    assert resp.status_code == 202
    gc_id = resp.get_json()["job"]["id"]
    assert scanned.wait(15)
    resp2 = client.post("/api/gc")
    assert resp2.status_code == 409
    assert "已有回收任务" in resp2.get_json()["error"]
    scan_gate.set()
    assert wait_gc(client, gc_id)["status"] == "done"


# ---------------------------------------------------------------------
# deletion failures are reported, not fatal
# ---------------------------------------------------------------------

def test_gc_reports_delete_failures(layout_path, monkeypatch):
    app = create_app(layout_path, chunk_size=64)
    client = app.test_client()
    layout = OciLayout(layout_path)
    o1 = layout.write_blob(b"orphan one")
    o2 = layout.write_blob(b"orphan two")

    manager = app.extensions["gc_manager"]
    real_delete = manager._delete_file

    def flaky_delete(path):
        if path.endswith(o1.split(":", 1)[1]):
            raise OSError("模拟删除失败")
        return real_delete(path)

    monkeypatch.setattr(manager, "_delete_file", flaky_delete)
    job = run_gc(client)
    assert job["status"] == "done", job
    result = job["result"]
    assert result["deleted_files"] == 1
    assert result["deleted_bytes"] == len(b"orphan two")
    assert len(result["failures"]) == 1
    assert result["failures"][0]["digest"] == o1
    assert "模拟删除失败" in result["failures"][0]["error"]
    assert os.path.isfile(layout.blob_path(o1))
    assert not os.path.isfile(layout.blob_path(o2))
