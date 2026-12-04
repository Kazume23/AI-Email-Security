import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def identifier():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_directory(folder, identifier):
    folder = Path(folder).resolve()
    if (
        not isinstance(identifier, str)
        or not identifier
        or Path(identifier).name != identifier
        or any(separator in identifier for separator in ("/", "\\", ":"))
    ):
        raise ValueError("Invalid model bundle ID")
    directory = (folder / identifier).resolve()
    if directory.parent != folder:
        raise ValueError("Invalid model bundle path")
    return directory


def artifact_fingerprint(directory, filenames):
    directory = Path(directory).resolve()
    fingerprints = []
    for name in filenames:
        path = directory / name
        if path.resolve().parent != directory or not path.is_file():
            raise ValueError("Model files must belong to their bundle")
        stat = path.stat()
        fingerprints.append((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(fingerprints)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
