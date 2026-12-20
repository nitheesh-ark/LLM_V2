"""Write beside the destination, then replace only after a successful close."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.close()
            tmp.replace(path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as f:
        f.write(json.dumps(obj, sort_keys=True, indent=2).encode())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def revision(repo):
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo).sha
