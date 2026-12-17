"""Acquire published research inputs. Run from the capstone root.

The committed lock is the trust anchor. Any changed bytes require explicit
review. Verify the full contents on every run, including offline runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
from urllib.parse import urlsplit

import requests

RAW = Path("data/raw")
LOCK = Path("sources/inputs.lock.json")
GROUPS = ("atlas", "wu", "ispy", "hatzis", "clinical")


def manifest(groups=GROUPS):
    items = {}
    for group in groups:
        if group not in GROUPS:
            raise ValueError(f"Unknown dataset {group}")
        for src in json.loads(Path(f"sources/{group}.json").read_text(encoding="utf-8-sig")):
            key = src["file"]
            path = PurePosixPath(key)
            if (len(path.parts) != 2 or path.parts[0] != group or key != path.as_posix()
                    or any(c in key for c in "\\:") or ".." in path.parts
                    or not (RAW / key).resolve().is_relative_to(RAW.resolve())):
                raise ValueError(f"Unsafe destination {key}")
            if key in items or urlsplit(src["url"]).scheme != "https":
                raise ValueError(f"Duplicate destination or untrusted scheme for {key}")
            items[key] = src
    return items


def fingerprint(path, src):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            sha.update(buf)
            md5.update(buf)
            size += len(buf)
    if not size or size != src.get("bytes", size) or md5.hexdigest() != src.get("md5", md5.hexdigest()):
        raise ValueError(f"Size or publisher MD5 mismatch for {path.name}")
    out = {"url": src["url"], "bytes": size, "sha256": sha.hexdigest()}
    if src.get("canonical_json"):
        out["json_sha256"] = hashlib.sha256(json.dumps(
            json.loads(path.read_bytes()), sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
    return out


def check(path, src, expected):
    info = fingerprint(path, src)
    if info != expected:
        if (src.get("canonical_json") and info["url"] == expected["url"]
                and info["json_sha256"] == expected["json_sha256"]):
            print(f"JSON formatting differs but canonical content matches: {path.name}")
        else:
            raise ValueError(f"Locked source mismatch for {path}. Keep it separate for review.")
    return info


def download(dst, src, expected):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(4):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset >= expected["bytes"]:
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(src["url"], stream=True, timeout=(30, 180), headers=headers) as res:
                res.raise_for_status()
                if urlsplit(res.url).scheme != "https":
                    raise ValueError("Unsafe redirect")
                if res.status_code == 206:
                    if not res.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Mismatched partial download")
                elif res.status_code == 200:
                    offset = 0
                else:
                    raise ValueError(f"Unexpected HTTP {res.status_code}")
                with tmp.open("ab" if offset else "wb") as f:
                    for buf in res.iter_content(chunk_size=1 << 20):
                        f.write(buf)
            info = check(tmp, src, expected)
            if dst.exists():
                raise FileExistsError(dst)
            os.replace(tmp, dst)
            return info
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (2**attempt))


def verify(groups=GROUPS, online=False):
    expected = json.loads(LOCK.read_text(encoding="utf8"))["files"]
    pairs = manifest(groups)
    if set(groups) == set(GROUPS) and set(expected) != set(pairs):
        raise ValueError("Incomplete source list")
    results = {}
    for key, src in pairs.items():
        dst = RAW / key
        if not dst.is_file():
            if not online:
                raise FileNotFoundError(f"{dst} absent. Run python -m audit.fetch")
            print("Retrieving", key, flush=True)
            results[key] = download(dst, src, expected[key])
        else:
            results[key] = check(dst, src, expected[key])
        print("Verified", key, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", metavar="GROUP", nargs="*", help=" ".join(GROUPS))
    parser.add_argument("--offline", action="store_true", help="Verify only")
    args = parser.parse_args()
    verify(args.groups or GROUPS, not args.offline)
