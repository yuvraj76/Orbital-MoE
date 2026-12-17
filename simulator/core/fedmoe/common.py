from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import pathlib
import tempfile
from typing import Any, Iterable, Iterator, Mapping, Sequence

VERSION = "1.24.0"
RELEASE_ID = "v1_24_0_final_experiments"

LEGACY_POLICIES = ("provider_local_fifo", "federated_cooperative_fifo")
CASE_STUDY_POLICIES = (
    "provider_local_fifo",
    "federated_local_first_fifo",
    "federated_cooperative_fifo",
    "federated_random_feasible_fifo",
)
REVISION_POLICIES = CASE_STUDY_POLICIES + ("federated_quota_protected_fifo",)
DIAGNOSTIC_POLICY = "federated_quota_locality_guarded_fifo"
SUPPORTED_POLICIES = REVISION_POLICIES + (DIAGNOSTIC_POLICY, "federated_random_gateway_legacy_fifo")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: os.PathLike[str] | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def iter_gzip_csv_rows(path: os.PathLike[str] | str) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def read_gzip_csv_rows(path: os.PathLike[str] | str) -> list[dict[str, str]]:
    return list(iter_gzip_csv_rows(path))


def canonical_row_stream_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    # Hash the semantic row stream rather than gzip bytes. This remains
    # compression-metadata independent and order-sensitive.
    h = hashlib.sha256()
    for row in rows:
        h.update(canonical_json_bytes(dict(row)))
        h.update(b"\n")
    return h.hexdigest()


def gzip_csv_stream_sha256(path: os.PathLike[str] | str) -> str:
    return canonical_row_stream_sha256(iter_gzip_csv_rows(path))


def _csv_string(value: Any) -> str:
    return "" if value is None else str(value)


def csv_string_row(row: Mapping[str, Any], fieldnames: Sequence[str]) -> dict[str, str]:
    unexpected = set(row) - set(fieldnames)
    require(not unexpected, f"Unexpected CSV fields: {sorted(unexpected)}")
    return {name: _csv_string(row.get(name, "")) for name in fieldnames}


class IncrementalGzipCsvWriter:
    """Durable bounded-memory CSV-gzip writer with semantic hashing.

    Rows are serialized immediately. The running digest is computed from the
    exact string-valued row that a later ``csv.DictReader`` observes. ``close``
    atomically promotes the temporary stream to its final path.
    """

    def __init__(self, path: os.PathLike[str] | str, fieldnames: Sequence[str]):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = tuple(fieldnames)
        require(bool(self.fieldnames), f"CSV writer requires fieldnames: {self.path}")
        self.tmp_path = self.path.with_name(f".{self.path.name}.streaming.{os.getpid()}")
        require(not self.path.exists(), f"Refusing to overwrite stream: {self.path}")
        require(not self.tmp_path.exists(), f"Refusing to overwrite temporary stream: {self.tmp_path}")
        self._raw = open(self.tmp_path, "xb", buffering=0)
        self._gzip = gzip.GzipFile(filename="", mode="wb", fileobj=self._raw, mtime=0)
        self._text = io.TextIOWrapper(self._gzip, encoding="utf-8", newline="", write_through=True)
        self._writer = csv.DictWriter(self._text, fieldnames=list(self.fieldnames), extrasaction="raise")
        self._writer.writeheader()
        self._hash = hashlib.sha256()
        self.row_count = 0
        self.closed = False

    def write(self, row: Mapping[str, Any]) -> None:
        require(not self.closed, f"Writer already closed: {self.path}")
        normalized = csv_string_row(row, self.fieldnames)
        self._writer.writerow(normalized)
        self._hash.update(canonical_json_bytes(normalized))
        self._hash.update(b"\n")
        self.row_count += 1

    @property
    def semantic_sha256(self) -> str:
        return self._hash.hexdigest()

    @property
    def durable_bytes(self) -> int:
        try:
            return self.tmp_path.stat().st_size
        except FileNotFoundError:
            return self.path.stat().st_size if self.path.exists() else 0

    def checkpoint(self) -> None:
        require(not self.closed, f"Writer already closed: {self.path}")
        self._text.flush()
        self._gzip.flush()
        self._raw.flush()
        os.fsync(self._raw.fileno())

    def close(self) -> dict[str, Any]:
        if self.closed:
            return {"row_count": self.row_count, "semantic_sha256": self.semantic_sha256, "bytes": self.path.stat().st_size}
        self._text.flush()
        self._text.detach()
        self._gzip.close()
        self._raw.flush()
        os.fsync(self._raw.fileno())
        self._raw.close()
        os.replace(self.tmp_path, self.path)
        self.closed = True
        return {"row_count": self.row_count, "semantic_sha256": self.semantic_sha256, "bytes": self.path.stat().st_size}

    def abort_close(self) -> None:
        """Best-effort close that intentionally leaves the temporary evidence."""
        if self.closed:
            return
        try:
            self._text.flush()
            self._text.detach()
        except Exception:
            pass
        try:
            self._gzip.close()
        except Exception:
            pass
        try:
            self._raw.close()
        except Exception:
            pass
        self.closed = True





class CountOnlyRowSink:
    """O(1)-memory sink for compact production streams that are not retained.

    Compact production keeps only row counts for these streams. Exact row-level
    semantic hashing remains a full/audit-mode responsibility, where the rows
    are durably available for independent replay. This avoids spending CPU and
    memory canonicalizing evidence that production intentionally discards.
    """

    def __init__(self, fieldnames: Sequence[str]):
        self.fieldnames = tuple(fieldnames)
        require(bool(self.fieldnames), "Count-only sink requires fieldnames")
        self.row_count = 0
        self.closed = False

    def write(self, row: Mapping[str, Any]) -> None:
        require(not self.closed, "Count-only sink already closed")
        self.row_count += 1

    @property
    def semantic_sha256(self):
        return None

    @property
    def durable_bytes(self) -> int:
        return 0

    def checkpoint(self) -> None:
        require(not self.closed, "Count-only sink already closed")

    def close(self) -> dict[str, Any]:
        self.closed = True
        return {"row_count": self.row_count, "semantic_sha256": None, "bytes": 0}

    def abort_close(self) -> None:
        self.closed = True

class DigestOnlyRowSink:
    """Bounded-memory semantic row sink that persists no row payload.

    It preserves a deterministic semantic SHA-256 and row count for compact
    production evidence while avoiding disk writes for high-volume streams.
    """

    def __init__(self, fieldnames: Sequence[str]):
        self.fieldnames = tuple(fieldnames)
        require(bool(self.fieldnames), "Digest-only sink requires fieldnames")
        self._hash = hashlib.sha256()
        self.row_count = 0
        self.closed = False

    def write(self, row: Mapping[str, Any]) -> None:
        require(not self.closed, "Digest-only sink already closed")
        normalized = csv_string_row(row, self.fieldnames)
        payload = canonical_json_bytes(normalized) + b"\n"
        self.write_canonical_row_bytes(payload)

    def write_canonical_row_bytes(self, payload: bytes) -> None:
        """Commit one already-normalized canonical row without persisting it.

        This is used only by compact terminal-job reordering.  Storing canonical
        bytes instead of Python row dictionaries keeps out-of-order buffering
        substantially smaller while preserving the exact full-mode semantic
        stream commitment.
        """
        require(not self.closed, "Digest-only sink already closed")
        require(isinstance(payload, bytes) and payload.endswith(b"\n"),
                "Canonical row payload must be newline-terminated bytes")
        self._hash.update(payload)
        self.row_count += 1

    @property
    def semantic_sha256(self) -> str:
        return self._hash.hexdigest()

    @property
    def durable_bytes(self) -> int:
        return 0

    def checkpoint(self) -> None:
        require(not self.closed, "Digest-only sink already closed")

    def close(self) -> dict[str, Any]:
        self.closed = True
        return {"row_count": self.row_count, "semantic_sha256": self.semantic_sha256, "bytes": 0}

    def abort_close(self) -> None:
        self.closed = True

def atomic_write_text(path: os.PathLike[str] | str, text: str) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: os.PathLike[str] | str, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path: os.PathLike[str] | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def write_gzip_csv(path: os.PathLike[str] | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "wb") as raw_handle:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as gzip_handle:
                with io.TextIOWrapper(gzip_handle, encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
                    writer.writeheader()
                    writer.writerows(rows)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def read_csv(path: os.PathLike[str] | str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def ensure_empty_new_dir(path: os.PathLike[str] | str) -> pathlib.Path:
    path = pathlib.Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")
    path.mkdir(parents=True)
    return path


def stable_int_seed(*parts: Any) -> int:
    digest = hashlib.sha256(canonical_json_bytes(list(parts))).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def sorted_rel_files(root: os.PathLike[str] | str) -> list[pathlib.Path]:
    root = pathlib.Path(root)
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())


def file_inventory(root: os.PathLike[str] | str, exclude: Iterable[str] = ()) -> list[dict[str, Any]]:
    root = pathlib.Path(root)
    excluded = set(exclude)
    rows: list[dict[str, Any]] = []
    for rel in sorted_rel_files(root):
        if rel.as_posix() in excluded:
            continue
        path = root / rel
        rows.append({"path": rel.as_posix(), "size": path.stat().st_size, "sha256": sha256_file(path)})
    return rows
