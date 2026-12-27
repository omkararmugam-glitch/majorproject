"""Capture the running Streamlit UI through a local headless Chromium session."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

import websocket

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "Frontend-Screenshots"
OUT.mkdir(exist_ok=True)
browser = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
profile = Path(tempfile.mkdtemp(prefix="gridmind-capture-"))
error_log = (OUT / "browser.log").open("w")
process = subprocess.Popen([str(browser), "--headless=new", "--disable-gpu", "--no-first-run",
    "--no-default-browser-check", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
    stdout=subprocess.DEVNULL, stderr=error_log, creationflags=subprocess.CREATE_NO_WINDOW)
try:
    for _ in range(250):
        if (profile / "DevToolsActivePort").exists():
            break
        if process.poll() is not None:
            raise RuntimeError(f"Browser exited: {process.returncode}; see browser.log")
        time.sleep(.1)
    port = (profile / "DevToolsActivePort").read_text().splitlines()[0]
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as response:
        target = next(t for t in json.load(response) if t["type"] == "page")
    ws = websocket.create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=30)
    sequence = 0
    def call(method, params=None):
        global sequence
        sequence += 1
        ws.send(json.dumps(dict(id=sequence, method=method, params=params or {})))
        while True:
            result = json.loads(ws.recv())
            if result.get("id") == sequence:
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result.get("result", {})
    def evaluate(expression):
        return call("Runtime.evaluate", dict(expression=expression, returnByValue=True)).get("result", {}).get("value")
    call("Page.enable")
    call("Runtime.enable")
    call("Emulation.setDeviceMetricsOverride", dict(width=1600, height=1100, deviceScaleFactor=1, mobile=False))
    sid = "03_colorado_forecast_pvdaq_4_ec4601d1"
    records = []
    for page, name, marker in [("data", "01_Data_Hub", "Registered dataset"),
                               ("sites", "02_My_Sites", "Next 24 hours"),
                               ("forecast", "03_Forecast", "Forecast"),
                               ("copilot", "04_AI_Copilot", "Ask GridMind")]:
        call("Page.navigate", {"url": f"http://127.0.0.1:8501/{page}?site={sid}"})
        time.sleep(2)
        for _ in range(60):
            text = evaluate("document.body.innerText") or ""
            if marker in text and "SELECTED SITE" in text and len(text) > 500:
                break
            time.sleep(.4)
        time.sleep(2)
        if page == "copilot":
            call("Emulation.setDeviceMetricsOverride", dict(width=1600, height=1900, deviceScaleFactor=1, mobile=False))
            evaluate("document.querySelector('textarea[placeholder*=\"Ask about solar\"]')?.focus()")
            call("Input.insertText", {"text": "How does the Colorado model compare with PVWatts and previous-day prediction?"})
            time.sleep(.4)
            evaluate("document.querySelector('[data-testid=stChatInputSubmitButton]')?.click()")
            for _ in range(90):
                text = evaluate("document.body.innerText") or ""
                if "7.456" in text and "Explanation" in text:
                    break
                time.sleep(.5)
        text = evaluate("document.body.innerText") or ""
        (OUT / f"{name}.txt").write_text(text, encoding="utf8")
        shot = call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        (OUT / f"{name}.png").write_bytes(base64.b64decode(shot["data"]))
        records.append(dict(page=page, file=f"{name}.png", characters=len(text)))
        print(page, "captured", len(text), flush=True)
    (OUT / "captures.json").write_text(json.dumps(records, indent=2))
    ws.close()
finally:
    process.terminate()
    process.wait(timeout=10)
    error_log.close()
