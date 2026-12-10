"""Screenshots of public Neurosynth pages for the Synthesizer video.

    python3 reports/synthesizer_video/capture_sites.py

Drives headless Chrome over the DevTools protocol (needs google-chrome and websocket-client).
Each page renders at 1440x900 CSS pixels and is captured at 2x. Only public pages, nothing signed
in. Writes assets/site_*.png.
"""
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

OUT = Path(__file__).resolve().parent / "assets"
PORT = 9341
W, H, SCALE = 1440, 900, 2
PAGES = {
    # name: (url, text that must be on the page, seconds to settle)
    "site_compose_home": ("https://compose.neurosynth.org/", "coordinates", 2),
    "site_neurosynth_term": ("https://neurosynth.org/analyses/terms/emotion%20regulation/", "emotion regulation", 8),
}


class Tab:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr):
        return self.call("Runtime.evaluate", expression=expr, returnByValue=True,
                         awaitPromise=True).get("result", {}).get("value")

    def wait_for(self, expr, timeout=40):
        end = time.time() + timeout
        while time.time() < end:
            if self.js(expr):
                return True
            time.sleep(0.5)
        raise TimeoutError(expr)


def main(names):
    OUT.mkdir(exist_ok=True)
    profile = tempfile.mkdtemp(prefix="site-capture-")
    chrome = subprocess.Popen(["google-chrome", "--headless=new", f"--remote-debugging-port={PORT}",
                               f"--user-data-dir={profile}", "--no-first-run", "--hide-scrollbars",
                               "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                               f"--window-size={W},{H}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json").read())
                break
            except OSError:
                time.sleep(0.25)
        tab = Tab(next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"])
        tab.call("Page.enable")
        tab.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=SCALE, mobile=False)
        for name in names or PAGES:
            url, needle, settle = PAGES[name]
            tab.call("Page.navigate", url=url)
            tab.wait_for(f"document.body && document.body.innerText.toLowerCase().includes({json.dumps(needle)})")
            time.sleep(settle)
            data = tab.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)["data"]
            (OUT / f"{name}.png").write_bytes(base64.b64decode(data))
            print("wrote", f"{name}.png", "|", (tab.js("document.body.innerText") or "")[:400].replace("\n", " / "))
    finally:
        chrome.terminate()
        chrome.wait()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
