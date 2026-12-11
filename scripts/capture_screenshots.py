"""Automated live screenshot capture of all EventSphere AI Streamlit views via Chrome DevTools Protocol."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS_DIR = ROOT / "screenshots"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

# Views to capture for the Project Report (covers all 13 tabs + Live Simulator)
CAPTURE_TARGETS = [
    ("01_dashboard.png", "?role=Event+Director&tab=Dashboard", "Dashboard KPIs, Trend Charts & GenAI Narrative"),
    ("02_events.png", "?role=Event+Director&tab=Events", "Events Portfolio, Filters & Multi-Day Creation"),
    ("03_sessions.png", "?role=Event+Director&tab=Sessions", "Multi-Day Sessions Hierarchy & Live Capacity Tracker"),
    ("04_speakers.png", "?role=Event+Director&tab=Speakers", "Speakers Directory & GenAI Speaker Bio Studio"),
    ("05_registrations.png", "?role=Event+Director&tab=Registrations", "Ticketing Checkout, QR Issuance & SHAP Risk"),
    ("06_checkin.png", "?role=Organizer&tab=Check-In", "Check-In Kiosk, QR Scan, Walk-In & Badge Print"),
    ("07_recommendations.png", "?role=Attendee&tab=Recommendations", "Hybrid Content + SVD Session Recommendations"),
    ("08_networking.png", "?role=Attendee&tab=Networking", "Diversity-Boosted Networking & GenAI Intro Composer"),
    ("09_feedback.png", "?role=Organizer&tab=Feedback", "Attendee Feedback Ratings & GenAI Theme Summarizer"),
    ("10_sponsors.png", "?role=Sponsor&tab=Sponsors", "Sponsor Tier Revenue & Engagement View"),
    ("11_analytics.png", "?role=Event+Director&tab=Analytics", "What-If ROI Simulator, SHAP & ROC Benchmarks"),
    ("12_reports.png", "?role=Event+Director&tab=Reports", "GenAI Reports Studio & Analytics PDF Export"),
    ("13_admin.png", "?role=Admin&tab=Admin", "Admin RBAC Matrix, Discounts, Retrain & Audit Logs"),
    ("14_live_simulator.png", "?role=Event+Director&sim=1", "End-to-End Real-Time Lifecycle Simulator"),
]


async def cdp_capture_all(base_url: str, ws_url: str) -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
        msg_id = 1

        async def send_cdp(method: str, params: dict | None = None):
            nonlocal msg_id
            cid = msg_id
            msg_id += 1
            await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
            while True:
                raw = await ws.recv()
                data = json.loads(raw)
                if data.get("id") == cid:
                    return data.get("result", {})

        await send_cdp("Page.enable")
        await send_cdp("Runtime.enable")
        await send_cdp("Emulation.setDeviceMetricsOverride", {
            "width": 1440,
            "height": 1020,
            "deviceScaleFactor": 1.5,
            "mobile": False,
        })

        for fname, query, desc in CAPTURE_TARGETS:
            url = f"{base_url}/{query}"
            print(f"Capturing {fname} ({url})...")
            await send_cdp("Page.navigate", {"url": url})

            # Wait for Streamlit content to hydrate & finish rendering charts
            await asyncio.sleep(2.0)
            for _ in range(45):
                res = await send_cdp("Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const nav = document.querySelector('.es-navbar');
                        const running = document.querySelector('[data-testid="stStatusWidget"]');
                        const txt = document.body ? document.body.innerText : '';
                        return Boolean(nav && txt.includes('EventSphere AI') && txt.length > 400 && !running);
                    })()
                    """,
                    "returnByValue": True,
                })
                if res.get("result", {}).get("value") is True:
                    break
                await asyncio.sleep(0.8)
            await asyncio.sleep(1.5)

            shot = await send_cdp("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
            img_bytes = base64.b64decode(shot["data"])
            (SCREENSHOTS_DIR / fname).write_bytes(img_bytes)
            print(f"  Saved {fname} ({len(img_bytes) // 1024} KB)")


def main() -> None:
    browser_exe = CHROME_PATH if CHROME_PATH.exists() else EDGE_PATH
    if not browser_exe.exists():
        raise FileNotFoundError("Neither Chrome nor Edge executable was found.")

    port = 8519
    cdp_port = 9229
    py_exe = str(ROOT / ".venv" / "Scripts" / "python.exe")

    print("Starting Streamlit server...")
    st_proc = subprocess.Popen(
        [py_exe, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait for Streamlit readiness
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(40):
        try:
            with urllib.request.urlopen(base_url, timeout=2) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.6)

    import tempfile
    user_data_dir = Path(tempfile.mkdtemp(prefix="es_chrome_"))
    print(f"Launching headless browser ({browser_exe.name})...")
    br_proc = subprocess.Popen(
        [
            str(browser_exe),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--remote-allow-origins=*",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data_dir}",
            "--no-first-run",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        ws_url = ""
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                    page_tab = next((t for t in tabs if t.get("type") == "page"), None)
                    if page_tab:
                        ws_url = page_tab["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.5)
        if not ws_url:
            raise RuntimeError("Failed to connect to browser CDP endpoint.")

        asyncio.run(cdp_capture_all(base_url, ws_url))
    finally:
        br_proc.terminate()
        st_proc.terminate()
        try:
            br_proc.wait(timeout=5)
        except Exception:
            br_proc.kill()
        try:
            st_proc.wait(timeout=5)
        except Exception:
            st_proc.kill()
        print("Finished capturing all live UI screenshots.")


if __name__ == "__main__":
    main()

