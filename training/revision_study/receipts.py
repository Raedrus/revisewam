"""Write-once local artifacts. Incomplete runs are never resumed in place."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        checksum = digest(tmp)
        os.link(tmp, path)  # Exclusive publication on the destination filesystem.
        return checksum
    finally:
        tmp.unlink()


def write(path, record):
    return publish(path, (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())


def verify(folder, index):
    for name, checksum in index.items():
        if digest(folder / name) != checksum:
            raise ValueError(f"Changed parent or receipt: {name}")
