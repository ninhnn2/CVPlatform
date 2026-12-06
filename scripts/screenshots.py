"""Opens every page of a running platform in headless Chromium, saves screenshots and
reports browser console errors / failed requests. Needs `pip install playwright` and
`playwright install chromium`.

    python scripts/screenshots.py --out storage/screens
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def get(api: str, path: str):
    with urllib.request.urlopen(api + path) as r:
        return json.loads(r.read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--out", default="storage/screens")
    p.add_argument("--only", default="")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = get(a.api, "/api/training/jobs")
    datasets = get(a.api, "/api/datasets")
    job = next((j for j in jobs if j["status"] == "completed"), jobs[0] if jobs else None)
    pages = {"dashboard": "/", "datasets": "/datasets", "models": "/models", "model-detail": "/models/resnet18",
             "train": "/train", "monitor": "/monitor", "experiments": "/experiments", "registry": "/registry",
             "settings": "/settings"}
    if datasets:
        pages["dataset-detail"] = f"/datasets/{datasets[0]['id']}"
    if job:
        pages["job"] = f"/jobs/{job['id']}"
        pages["evaluation"] = f"/evaluation?job={job['id']}"
    if len(jobs) >= 2:
        pages["compare"] = "/compare?ids=" + ",".join(j["experiment_id"] for j in jobs[:3])
    problems = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, path in pages.items():
            if a.only and name not in a.only.split(","):
                continue
            page = browser.new_page(viewport={"width": 1500, "height": 950})
            page.on("console", lambda m, n=name: problems.append(f"{n}: console {m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e, n=name: problems.append(f"{n}: page error: {e}"))
            page.on("response", lambda r, n=name: problems.append(f"{n}: HTTP {r.status} {r.url}") if r.status >= 400 else None)
            page.goto(a.api + path)
            page.wait_for_timeout(3500)
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)
            page.close()
            print("saved", out / f"{name}.png")
        browser.close()
    print("problems:" if problems else "no console errors or failed requests")
    for line in problems:
        print(" ", line)


if __name__ == "__main__":
    main()
