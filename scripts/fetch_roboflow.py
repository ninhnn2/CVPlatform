#!/usr/bin/env python3
"""Download a dataset from Roboflow (Universe or your own workspace) into storage/imports/.

    scripts/fetch_roboflow.py WORKSPACE/PROJECT[/VERSION] [--format yolov8] [--name NAME] [--info]

WORKSPACE/PROJECT is the tail of the dataset's page address, e.g. for
https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5 pass
"roboflow-universe-projects/hard-hats-fhbh5" (the whole address works too). Without a version
the newest one is taken. --info prints what the dataset contains and downloads nothing.

The API key is read from the environment variable ROBOFLOW_API_KEY or from the file .env next
to this project (a line ROBOFLOW_API_KEY=...). It is sent to api.roboflow.com only and is
never printed.

The result is a folder storage/imports/<name>/ in YOLO layout (train/ valid/ test/ with images/
and labels/, plus data.yaml), which Datasets -> "Import local directory" reads as it is.
Read the dataset's licence on its Roboflow page before using it in a product.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.roboflow.com"
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.is_file():
        for line in env.read_text().splitlines():
            if line.strip().startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        sys.exit("No API key: put ROBOFLOW_API_KEY=... in .env (Roboflow -> Settings -> API Keys).")
    return key


def call(path: str, key: str) -> tuple[int, dict]:
    """GET api.roboflow.com/<path>. Errors are reported without the address, which holds the key."""
    url = f"{API}/{path}?{urllib.parse.urlencode({'api_key': key})}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"}), timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        try:
            body = json.load(exc)
        except Exception:
            body = {}
        msg = body.get("error") if isinstance(body.get("error"), str) else (body.get("error") or {}).get("message") or body.get("message")
        sys.exit(f"Roboflow answered {exc.code} for {path}: {msg or exc.reason}")
    except urllib.error.URLError as exc:
        sys.exit(f"Cannot reach api.roboflow.com: {exc.reason}")


def parse_target(text: str) -> tuple[str, str, str | None]:
    text = re.sub(r"^https?://[^/]+/", "", text.strip()).strip("/")
    parts = [p for p in text.split("/") if p and p not in ("dataset", "model", "browse")]
    if len(parts) not in (2, 3) or not all(SLUG.match(p) for p in parts):
        sys.exit("Expected WORKSPACE/PROJECT or WORKSPACE/PROJECT/VERSION (letters, digits, '-' and '_').")
    if len(parts) == 3 and not parts[2].isdigit():
        sys.exit("VERSION is a number, e.g. 2.")
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


def describe(project: dict, versions: list[dict]) -> None:
    print(f"name      {project.get('name')}")
    print(f"type      {project.get('type')}")
    print(f"images    {project.get('images')}  (unannotated: {project.get('unannotated')})")
    print(f"licence   {project.get('license') or 'not stated - check the dataset page'}")
    classes = project.get("classes") or {}
    shown = ", ".join(f"{k} ({v})" for k, v in sorted(classes.items(), key=lambda kv: -kv[1])[:30])
    print(f"classes   {len(classes)}: {shown}{' ...' if len(classes) > 30 else ''}")
    if not versions:
        print("versions  none - the owner has not generated a version, so there is nothing to download")
    for v in versions:
        number = str(v.get("id", "")).rsplit("/", 1)[-1]
        print(f"version   {number}: {v.get('images')} images, splits {v.get('splits')}, formats {', '.join(v.get('exports') or []) or '-'}")


def download(url: str, dest: Path) -> None:
    host = urllib.parse.urlparse(url).hostname or ""
    if urllib.parse.urlparse(url).scheme != "https":
        sys.exit(f"Refusing a download link that is not https ({host}).")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"}), timeout=120) as r, dest.open("wb") as f:
        total, done, last = int(r.headers.get("Content-Length") or 0), 0, 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 2:
                last = time.time()
                print(f"  {done / 2**20:8.1f} MB" + (f" of {total / 2**20:.1f}" if total else ""), flush=True)
    print(f"  {done / 2**20:8.1f} MB downloaded from {host}")


def extract(archive: Path, out: Path) -> int:
    """Unzips into `out`, refusing entries that would land outside it or that are links."""
    n = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out.resolve()) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                sys.exit(f"Refusing archive entry {info.filename!r}.")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def summary(out: Path) -> None:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for split in ("train", "valid", "val", "test"):
        d = out / split
        if d.is_dir():
            images = sum(1 for p in d.rglob("*") if p.suffix.lower() in exts)
            labels = sum(1 for p in d.rglob("*.txt"))
            print(f"  {split:<6} {images} images, {labels} label files")
    yaml = out / "data.yaml"
    if yaml.is_file():
        names = [l for l in yaml.read_text().splitlines() if l.startswith(("names", "nc"))]
        print("  " + " | ".join(names)[:300])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="WORKSPACE/PROJECT[/VERSION] or the dataset's page address")
    ap.add_argument("--format", default="yolov8", help="export format (default yolov8: YOLO txt labels + data.yaml)")
    ap.add_argument("--name", help="folder name under storage/imports/ (default: the project slug)")
    ap.add_argument("--info", action="store_true", help="show classes, sizes, versions and licence; download nothing")
    args = ap.parse_args()

    workspace, project_slug, version = parse_target(args.target)
    key = api_key()
    _, meta = call(f"{workspace}/{project_slug}", key)
    project, versions = meta.get("project") or {}, meta.get("versions") or []
    describe(project, versions)
    if args.info:
        return
    if not versions:
        sys.exit(1)
    numbers = sorted(int(str(v["id"]).rsplit("/", 1)[-1]) for v in versions)
    version = version or str(numbers[-1])
    if int(version) not in numbers:
        sys.exit(f"Version {version} does not exist; available: {numbers}")

    name = args.name or project_slug
    if not SLUG.match(name):
        sys.exit("--name may contain letters, digits, '-' and '_' only.")
    out = ROOT / "storage" / "imports" / name
    if out.exists():
        sys.exit(f"{out.relative_to(ROOT)} already exists; choose another --name (nothing is overwritten).")

    print(f"requesting version {version} as {args.format} ...")
    for _ in range(120):
        status, body = call(f"{workspace}/{project_slug}/{version}/{args.format}", key)
        link = (body.get("export") or {}).get("link")
        if link:
            break
        print(f"  Roboflow is preparing the export ({body.get('progress', status)}) ...", flush=True)
        time.sleep(5)
    else:
        sys.exit("The export was not ready after 10 minutes; run the command again later.")

    tmp = out.with_name(out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    archive = tmp / "download.zip"
    try:
        download(link, archive)
        files = extract(archive, tmp)
        archive.unlink()
        (tmp / "SOURCE.txt").write_text(
            f"Roboflow: {workspace}/{project_slug} version {version}, format {args.format}\n"
            f"Page: https://universe.roboflow.com/{workspace}/{project_slug}\n"
            f"Licence stated by the owner: {project.get('license') or 'not stated'}\n"
            f"Fetched: {time.strftime('%Y-%m-%d')}\n")
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"{files} files in {out.relative_to(ROOT)}")
    summary(out)
    print("Next: Datasets -> Import local directory ->", out)


if __name__ == "__main__":
    main()
