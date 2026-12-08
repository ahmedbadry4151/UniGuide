"""Optional browser smoke test for the chat UI.

Run with:
    RUN_UI_TESTS=1 pytest tests/test_ui_browser.py

It starts a real uvicorn server on a free port with a temporary SQLite database,
then checks: send -> reload restores the conversation -> repeat question is
served from the cache -> theme toggle persists -> no console/page errors.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_UI_TESTS") != "1",
    reason="set RUN_UI_TESTS=1 to run the browser smoke test",
)


@pytest.fixture()
def live_server(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = {**os.environ, "HISTORY_DB_PATH": str(tmp_path / "history.db")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=BASE_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(1)
        else:
            pytest.fail("server did not become ready")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_chat_ui_smoke(live_server) -> None:
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
        except Exception:
            try:
                browser = playwright.chromium.launch(headless=True)
            except Exception as exc:  # no browser installed
                pytest.skip(f"no Chromium/Edge available for Playwright: {exc}")

        page = browser.new_page(viewport={"width": 1360, "height": 900}, locale="ar-EG")
        page.on(
            "console",
            lambda msg: console_errors.append(f"{msg.type}: {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        page.goto(live_server, wait_until="networkidle")
        assert page.locator("#welcome").is_visible()

        page.click('.mode-btn[data-mode="noai"]')
        question = "كيف يقدم الطالب المصري في كلية الهندسة جامعة جنوب الوادي الحكومية؟"
        page.fill("#question", question)
        page.press("#question", "Enter")
        page.wait_for_selector(".message.assistant .markdown", timeout=60_000)

        # Reopening the app must restore the last conversation, not wipe it.
        page.reload(wait_until="networkidle")
        page.wait_for_selector(".message.user", timeout=20_000)
        assert question in page.locator(".message.user").first.inner_text()

        # Repeating the question must be served from the persistent cache.
        before = page.locator(".message.assistant .markdown").count()
        page.fill("#question", question)
        page.press("#question", "Enter")
        page.wait_for_function(
            f"() => document.querySelectorAll('.message.assistant .markdown').length > {before}",
            timeout=60_000,
        )
        chips = page.locator(".message.assistant").last.locator(".chip").all_inner_texts()
        assert any("من الكاش" in chip for chip in chips), chips

        # Theme toggle persists in localStorage.
        before_theme = page.evaluate("document.documentElement.dataset.theme")
        page.click("#theme-toggle")
        after_theme = page.evaluate("document.documentElement.dataset.theme")
        assert after_theme != before_theme
        assert page.evaluate("localStorage.getItem('svu-theme')") == after_theme

        browser.close()

    assert not console_errors, console_errors
    assert not page_errors, page_errors
