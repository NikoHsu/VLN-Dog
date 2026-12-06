#!/usr/bin/env python3
"""Restore the hospital's original MDL/texture tree from NVIDIA's public S3.

Run ``05_collect_hospital_asset_refs.py`` with Isaac Lab first; it writes the
reference manifest to ``/tmp/hospital_asset_refs.json``.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/home/k/vlm-dog/assets")
BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Environments/Hospital/"
CACHE_DIRS = (
    Path("/home/k/.cache/ov/client/https"),
    Path("/home/k/.cache/ov/cache/hub/hub-files"),
)


def collect_requirements():
    refs_path = Path("/tmp/hospital_asset_refs.json")
    if not refs_path.exists():
        raise SystemExit(
            "Missing /tmp/hospital_asset_refs.json; run 05_collect_hospital_asset_refs.py first"
        )
    payload = json.loads(refs_path.read_text())
    files = set(payload["materials"]) | set(payload["textures"])
    files.update(
        {
            "Materials/OmniUe4Base.mdl",
            "Materials/OmniUe4Function.mdl",
            "Materials/OmniUe4Translucent.mdl",
            "Materials/UV.mdl",
            "Materials/UV_63.mdl",
            "Materials/UV_65.mdl",
            "Materials/UV_71.mdl",
            "Materials/UV_78.mdl",
        }
    )
    for cache_dir in CACHE_DIRS:
        for mdl in cache_dir.rglob("*.mdl"):
            try:
                text = mdl.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            for module in re.findall(r"(?:import|using)\s+\.::([A-Za-z0-9_]+)", text):
                files.add(f"Materials/{module}.mdl")
            for texture in re.findall(
                r"[\"'](\./Textures/[^\"']+\.(?:png|jpe?g|dds|exr|hdr))[\"']",
                text,
                re.IGNORECASE,
            ):
                files.add("Materials/" + texture[2:])
    ignored_prefixes = (
        "Materials/Textures/Gold/",
        "Materials/Textures/Iron/",
    )
    return sorted(
        relative
        for relative in files
        if not relative.startswith(ignored_prefixes)
    )


def download(relative):
    destination = ROOT / relative
    if destination.exists() and destination.stat().st_size > 0:
        return "cached", destination.stat().st_size
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = BASE + urllib.parse.quote(relative, safe="/")
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "vlm-dog-asset-restore/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            if not data:
                raise RuntimeError("empty response")
            destination.write_bytes(data)
            return "downloaded", len(data)
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            error = exc
            time.sleep(1.0 + attempt)
    return f"failed: {error}", 0


def main():
    requirements = collect_requirements()
    print(f"[restore] {len(requirements)} files")
    failures = []
    total_bytes = 0
    completed = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download, relative): relative for relative in requirements}
        for future in as_completed(futures):
            relative = futures[future]
            status, size = future.result()
            completed += 1
            total_bytes += size
            print(f"[{completed:03d}/{len(requirements):03d}] {status:10s} {size/1024/1024:8.2f} MiB  {relative}", flush=True)
            if status.startswith("failed"):
                failures.append((relative, status))
    print(f"[restore] total={total_bytes/1024/1024:.1f} MiB failures={len(failures)}")
    for relative, status in failures:
        print(f"  {relative}: {status}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
