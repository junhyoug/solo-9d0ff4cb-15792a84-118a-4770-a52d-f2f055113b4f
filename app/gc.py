"""Garbage collection of unreferenced blobs (offline volume cleanup).

A run traces every reference from ``index.json`` — tagged *and* untagged
entries — recursively keeping nested indexes, manifests, configs and
layers, and then deletes only digest files under ``blobs/sha256`` that
nothing references.

Safety rules:

* If any index/manifest cannot be read or fails digest/size verification,
  or a descriptor carries a media type we do not recognise, the whole run
  aborts and deletes nothing.
* The scan takes no locks, so live tags stay queryable and other releases
  keep committing while references are collected.
* Files used by accepted (in-flight) releases and index blobs written but
  not yet tagged are protected until the run ends (see
  :meth:`ReleaseManager.protected_digests`).
* The candidate file set is snapshotted *before* the scan, so blobs
  created afterwards are never victims.  Before deleting, ``index.json``
  is re-read; if it changed during the scan the references are collected
  once more, and if it keeps changing the run ends ``stale`` and deletes
  nothing — the operator is asked to re-run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import uuid

from .oci import (
    CONFIG_MEDIA_TYPES,
    DEFAULT_CHUNK_SIZE,
    INDEX_MEDIA_TYPES,
    LAYER_MEDIA_TYPES,
    MANIFEST_MEDIA_TYPES,
    OciError,
    OciLayout,
    validate_digest,
)

SCANNING = "scanning"
RECHECKING = "rechecking"
DELETING = "deleting"
DONE = "done"
FAILED = "failed"
STALE = "stale"
TERMINAL = {DONE, FAILED, STALE}

MAX_SCANS = 2  # initial scan + one re-scan after a reference change

_BLOB_NAME_RE = re.compile(r"^[0-9a-f]{64}$")


class GcAbort(OciError):
    """Reference tracing failed; the run must delete nothing."""


class GcBusyError(OciError):
    """A GC run is already in progress."""


class GcJob:
    def __init__(self):
        self.id = uuid.uuid4().hex[:12]
        self.status = SCANNING
        self.message = "扫描引用"
        self.created = time.time()
        self.finished = None
        self.progress = {
            "files_verified": 0,
            "bytes_verified": 0,
            "current": None,
            "delete_total": 0,
            "delete_done": 0,
        }
        self.result = None
        self.lock = threading.Lock()

    def to_dict(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "status": self.status,
                "message": self.message,
                "created": self.created,
                "finished": self.finished,
                "progress": dict(self.progress),
                "result": self.result,
            }


class GcManager:
    def __init__(self, layout: OciLayout, release_manager,
                 chunk_size: int = DEFAULT_CHUNK_SIZE, post_scan_hook=None):
        self.layout = layout
        self.releases = release_manager
        self.chunk_size = chunk_size
        # Test/demo hook invoked after every reference scan, before the
        # index.json fingerprint is re-checked.
        self.post_scan_hook = post_scan_hook
        self._jobs: dict[str, GcJob] = {}
        self._lock = threading.Lock()
        self._active_id = None

    # ------------------------------------------------------------------
    # job registry
    # ------------------------------------------------------------------

    def submit(self) -> GcJob:
        with self._lock:
            if self._active_id is not None:
                raise GcBusyError("已有回收任务在进行，请等待其完成")
            job = GcJob()
            self._jobs[job.id] = job
            self._active_id = job.id
        threading.Thread(target=self._run, args=(job,),
                         name=f"gc-{job.id}", daemon=True).start()
        return job

    def get(self, job_id: str):
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self):
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created,
                          reverse=True)

    # ------------------------------------------------------------------
    # pipeline
    # ------------------------------------------------------------------

    def _set(self, job: GcJob, status: str, message: str = None):
        with job.lock:
            job.status = status
            if message is not None:
                job.message = message
            if status in TERMINAL:
                job.finished = time.time()

    def _run(self, job: GcJob):
        try:
            self._execute(job)
        except GcAbort as exc:
            self._set(job, FAILED, f"回收中止，未删除任何文件: {exc}")
        except Exception as exc:  # a bug must never turn into deletions
            self._set(job, FAILED, f"内部错误，未删除任何文件: {exc!r}")
        finally:
            with self._lock:
                self._active_id = None

    def _execute(self, job: GcJob):
        # Candidate universe first: blobs created after this listing can
        # never become victims of this run.
        universe = self._list_blob_files()
        referenced = None
        scans = 0
        while True:
            self._set(job, SCANNING if scans == 0 else RECHECKING,
                      "扫描引用" if scans == 0 else "引用发生变化，重新核对")
            fingerprint, refs = self._scan(job)
            scans += 1
            if self.post_scan_hook:
                self.post_scan_hook(job)
            if self._index_fingerprint() == fingerprint:
                referenced = refs
                break
            if scans >= MAX_SCANS:
                self._set(job, STALE,
                          "index.json 在回收期间持续变化，未删除任何文件，"
                          "请稍后重新回收")
                return
        protected = self._protected_closure()
        keep = referenced | protected
        victims = sorted(d for d in universe if d not in keep)
        self._set(job, DELETING, f"删除 {len(victims)} 个无引用文件")
        with job.lock:
            job.progress.update(delete_total=len(victims), delete_done=0)
        deleted_files = 0
        deleted_bytes = 0
        failures = []
        for i, digest in enumerate(victims):
            try:
                deleted_bytes += self._delete_file(self.layout.blob_path(digest))
                deleted_files += 1
            except OSError as exc:
                failures.append({"digest": digest, "error": str(exc)})
            with job.lock:
                job.progress["delete_done"] = i + 1
        with job.lock:
            job.result = {
                "referenced": len(referenced),
                "protected": len(protected),
                "candidates": len(victims),
                "deleted_files": deleted_files,
                "deleted_bytes": deleted_bytes,
                "failures": failures,
                "rescans": scans - 1,
            }
        if failures:
            self._set(job, DONE,
                      f"回收完成：删除 {deleted_files} 个文件，"
                      f"释放 {deleted_bytes} 字节；{len(failures)} 项删除失败")
        else:
            self._set(job, DONE,
                      f"回收完成：删除 {deleted_files} 个文件，"
                      f"释放 {deleted_bytes} 字节")

    # ------------------------------------------------------------------
    # reference tracing
    # ------------------------------------------------------------------

    def _index_fingerprint(self) -> str:
        with open(os.path.join(self.layout.path, "index.json"), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    def _scan(self, job: GcJob):
        """Trace every reference from index.json.

        Returns ``(fingerprint, referenced_digests)``.  Raises
        :class:`GcAbort` on any unreadable/corrupt/unrecognised reference.
        """
        try:
            with open(os.path.join(self.layout.path, "index.json"), "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            raise GcAbort(f"index.json 读取失败: {exc}")
        fingerprint = hashlib.sha256(raw).hexdigest()
        try:
            index = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise GcAbort(f"index.json 解析失败: {exc}")
        entries = index.get("manifests")
        if not isinstance(entries, list):
            raise GcAbort("index.json 缺少 manifests 数组")
        referenced: set[str] = set()
        visited: set[str] = set()  # index/manifest digests already expanded
        for desc in entries:
            self._trace(desc, referenced, visited, job, "index.json")
        return fingerprint, referenced

    def _trace(self, desc, referenced, visited, job, context):
        if not isinstance(desc, dict):
            raise GcAbort(f"{context} 中存在无法辨认的引用: {desc!r}")
        digest = desc.get("digest")
        try:
            validate_digest(digest)
        except OciError:
            raise GcAbort(f"{context} 中存在无法辨认的引用: {desc!r}")
        media_type = desc.get("mediaType")
        if media_type in INDEX_MEDIA_TYPES:
            if digest in visited:
                return
            visited.add(digest)
            index = self._read_json(desc, "索引", job)
            referenced.add(digest)
            entries = index.get("manifests")
            if not isinstance(entries, list):
                raise GcAbort(f"索引 {digest} 缺少 manifests 数组")
            for entry in entries:
                self._trace(entry, referenced, visited, job, f"索引 {digest}")
            subject = index.get("subject")
            if subject is not None:
                self._trace(subject, referenced, visited, job, f"索引 {digest}")
        elif media_type in MANIFEST_MEDIA_TYPES:
            if digest in visited:
                return
            visited.add(digest)
            manifest = self._read_json(desc, "清单", job)
            referenced.add(digest)
            config = manifest.get("config")
            if not isinstance(config, dict):
                raise GcAbort(f"清单 {digest} 缺少 config 描述")
            self._trace_leaf(config, CONFIG_MEDIA_TYPES, "配置",
                             referenced, job)
            layers = manifest.get("layers")
            if not isinstance(layers, list):
                raise GcAbort(f"清单 {digest} 缺少 layers 数组")
            for layer in layers:
                self._trace_leaf(layer, LAYER_MEDIA_TYPES, "层",
                                 referenced, job)
            subject = manifest.get("subject")
            if subject is not None:
                self._trace(subject, referenced, visited, job, f"清单 {digest}")
        else:
            raise GcAbort(
                f"{context} 中存在无法辨认的引用类型 "
                f"{media_type!r}（{digest}），本轮不删除任何文件"
            )

    def _trace_leaf(self, desc, allowed_types, kind, referenced, job):
        if not isinstance(desc, dict):
            raise GcAbort(f"无法辨认的{kind}引用: {desc!r}")
        digest = desc.get("digest")
        try:
            validate_digest(digest)
        except OciError:
            raise GcAbort(f"无法辨认的{kind}引用: {desc!r}")
        media_type = desc.get("mediaType")
        if media_type not in allowed_types:
            raise GcAbort(
                f"无法辨认的{kind}类型 {media_type!r}（{digest}），"
                "本轮不删除任何文件"
            )
        self._verify(desc, kind, job)
        referenced.add(digest)

    def _verify(self, desc, kind, job):
        digest = desc["digest"]
        with job.lock:
            job.progress["current"] = digest
        try:
            size = self.layout.verify_blob(
                digest, desc.get("size"), chunk_size=self.chunk_size)
        except OciError as exc:
            raise GcAbort(f"{kind} {digest} 校验失败: {exc}")
        with job.lock:
            job.progress["files_verified"] += 1
            job.progress["bytes_verified"] += size

    def _read_json(self, desc, kind, job):
        self._verify(desc, kind, job)
        try:
            with open(self.layout.blob_path(desc["digest"]), "rb") as fh:
                data = fh.read()
        except OSError as exc:
            raise GcAbort(f"{kind} {desc['digest']} 读取失败: {exc}")
        try:
            return json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise GcAbort(f"{kind} {desc['digest']} 不是合法 JSON: {exc}")

    # ------------------------------------------------------------------
    # protection of in-flight releases
    # ------------------------------------------------------------------

    def _protected_closure(self) -> set:
        """Digests used by non-terminal release jobs (expanded to their
        config/layer closure) plus index blobs written but not yet tagged."""
        wanted = self.releases.protected_digests()
        protected = set(wanted["blobs"])
        for digest in wanted["manifests"]:
            protected.add(digest)
            try:
                manifest = self.layout.read_json_blob({"digest": digest})
            except (OciError, ValueError, KeyError) as exc:
                raise GcAbort(f"进行中的发布引用的清单 {digest} 无法读取: {exc}")
            config = manifest.get("config") or {}
            if config.get("digest"):
                protected.add(config["digest"])
            for layer in manifest.get("layers") or []:
                if layer.get("digest"):
                    protected.add(layer["digest"])
        return protected

    # ------------------------------------------------------------------
    # deletion
    # ------------------------------------------------------------------

    def _list_blob_files(self) -> set:
        """Digests of every regular digest-named file in blobs/sha256."""
        blob_dir = os.path.join(self.layout.path, "blobs", "sha256")
        try:
            names = os.listdir(blob_dir)
        except FileNotFoundError:
            return set()
        result = set()
        for name in names:
            if not _BLOB_NAME_RE.match(name):
                continue  # tmp files, foreign names: not digest files
            if os.path.isfile(os.path.join(blob_dir, name)):
                result.add("sha256:" + name)
        return result

    def _delete_file(self, path: str) -> int:
        """Unlink one blob file; returns its size.  Kept tiny so tests can
        inject failures."""
        size = os.path.getsize(path)
        os.unlink(path)
        return size
