"""Locked public study metadata. Only the R objects are downloaded separately."""
import hashlib
import json
from pathlib import Path
import time

import requests

from audit.atlas import require
from phase3b.paths import RAW, OUT


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf8")


def verify(path, record):
    require(path.stat().st_size == record["bytes"] and
            hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
            f"Changed metadata. Inspect {path} before proceeding.")


def prepare(fetch=False):
    RAW.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rec in json.loads(Path("sources/phase3b.json").read_text()).items():
        path = RAW / name
        if not path.exists() and fetch:
            temp = path.with_suffix(path.suffix+".part")
            for attempt in range(3):
                try:
                    response = requests.get(rec["url"], timeout=(20, 120))
                    response.raise_for_status()
                    temp.write_bytes(response.content)
                    verify(temp, rec)
                    temp.replace(path)
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        require(path.is_file(), f"Missing {name}. Run python -m phase3b.run --fetch.")
        verify(path, rec)
