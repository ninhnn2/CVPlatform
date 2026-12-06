"""Browser test of the main workflow against a running platform (headless Chromium):
fill the New Experiment form, start, watch it finish live, register, export to ONNX.

    python scripts/ui_flow.py --dataset cifar10-mini
"""
from __future__ import annotations

import argparse
import re

from playwright.sync_api import expect, sync_playwright


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="storage/screens")
    a = p.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{a.api}/train?model=simple_cnn")

        page.get_by_role("button", name="Start training").click()          # nothing filled in yet
        expect(page.get_by_text("Experiment name is required")).to_be_visible()

        page.get_by_label("Experiment name").fill("ui flow test")
        page.get_by_label("Dataset", exact=True).click()
        page.get_by_role("option", name=re.compile(a.dataset)).click()
        page.get_by_label("Epochs").fill("5")
        page.get_by_label("Image size (px)").fill("8")                      # below the allowed minimum
        page.get_by_role("button", name="Validate").click()
        expect(page.get_by_text(re.compile("image_size: Input should be greater than or equal to 16"))).to_be_visible()
        page.get_by_label("Image size (px)").fill("32")
        page.get_by_label("Mixed precision").click()
        page.get_by_role("option", name="FP16").click()
        page.get_by_role("button", name="Validate").click()
        expect(page.get_by_text("Configuration is valid.")).to_be_visible()
        page.screenshot(path=f"{a.out}/flow-1-form.png", full_page=True)

        page.get_by_role("button", name="Start training").click()
        page.wait_for_url(re.compile(r"/jobs/"))
        expect(page.get_by_text(re.compile(r"epoch 1\s+train_loss"))).to_be_visible(timeout=60_000)   # live log line
        page.screenshot(path=f"{a.out}/flow-2-running.png", full_page=True)
        expect(page.get_by_text("status → completed")).to_be_visible(timeout=120_000)
        expect(page.get_by_text("100% · live")).to_be_visible()
        page.screenshot(path=f"{a.out}/flow-3-finished.png", full_page=True)

        page.get_by_role("button", name="Register model").click()
        page.get_by_label("Model name").fill("ui-flow-model")
        page.get_by_role("button", name="Register", exact=True).click()
        page.wait_for_url(re.compile(r"/registry"))
        page.get_by_role("cell", name="ui-flow-model").first.click()
        page.get_by_role("button", name="Export", exact=True).click()
        page.get_by_role("dialog").get_by_role("button", name="Export", exact=True).click()
        expect(page.get_by_text(re.compile(r"passed · max \|Δ\|.*onnxruntime"))).to_be_visible(timeout=60_000)
        page.screenshot(path=f"{a.out}/flow-4-registry.png", full_page=True)
        browser.close()
    if errors:
        raise SystemExit("page errors: " + "; ".join(errors))
    print("UI flow passed: form validation -> start -> live monitor -> register -> ONNX export")


if __name__ == "__main__":
    main()
