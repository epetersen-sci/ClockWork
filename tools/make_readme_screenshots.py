"""Take the README screenshots of the app, using the example data.

Run from the repository root, in the clockwork environment:

    python tools/make_readme_screenshots.py

It starts ``clockwork gui`` on a spare port (or uses ``--url`` for an app that is
already running), drives it in headless Chrome, and saves PNGs to
``docs/images/``. Chrome comes from kaleido's ``plotly_get_chrome`` or the
system install, the same one figure export uses. Paths on screen show
``SHOWN_ROOT`` in place of this checkout's location.
"""

import argparse
import asyncio
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from choreographer import Browser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
EXAMPLE = ROOT / "example_data"
WIDTH, HEIGHT = 1440, 900
#: What the screenshots show in place of this checkout's path.
SHOWN_ROOT = "C:/Users/me/Downloads/ClockWork-main".replace("/", "\\")

RUNNING = "!!document.querySelector('[data-testid=\"stStatusWidget\"]')"


class App:
    def __init__(self, tab):
        self.tab = tab

    async def js(self, expr):
        r = await self.tab.send_command(
            "Runtime.evaluate",
            params={"expression": expr, "awaitPromise": True, "returnByValue": True},
        )
        res = r.get("result", {})
        if "exceptionDetails" in res:
            raise RuntimeError(json.dumps(res["exceptionDetails"])[:500])
        return res.get("result", {}).get("value")

    async def viewport(self, height=HEIGHT):
        await self.tab.send_command(
            "Emulation.setDeviceMetricsOverride",
            params={"width": WIDTH, "height": height, "deviceScaleFactor": 1, "mobile": False},
        )

    async def wait_text(self, text, timeout=180):
        """Wait until ``text`` is on the page and Streamlit has stopped running."""
        t0 = time.time()
        q = json.dumps(text)
        while time.time() - t0 < timeout:
            found = await self.js(f"document.body.innerText.includes({q})")
            if found and not await self.js(RUNNING):
                await asyncio.sleep(1.0)
                return
            await asyncio.sleep(0.5)
        raise TimeoutError(f"never saw {text!r}")

    async def idle(self, settle=1.5, timeout=900):
        """Wait for the current rerun to finish."""
        t0 = time.time()
        await asyncio.sleep(0.8)
        while time.time() - t0 < timeout:
            if not await self.js(RUNNING):
                await asyncio.sleep(settle)
                return
            await asyncio.sleep(0.5)
        raise TimeoutError("app kept running")

    async def click(self, text, selector="button"):
        q = json.dumps(text)
        ok = await self.js(
            f"""(() => {{ const el = [...document.querySelectorAll({json.dumps(selector)})]
                .find(el => el.innerText.trim() === {q} && el.offsetParent !== null);
            if (!el) return false; el.scrollIntoView({{block: 'center'}}); el.click(); return true; }})()"""
        )
        if not ok:
            raise RuntimeError(f"no {selector} with text {text!r}")
        await self.idle()

    async def type_into(self, label, value):
        """Type into the text input whose label starts with ``label``, then Enter."""
        q = json.dumps(label)
        ok = await self.js(
            f"""(() => {{ const w = [...document.querySelectorAll('[data-testid="stTextInput"]')]
                .find(w => w.innerText.trim().startsWith({q}));
            if (!w) return false; const i = w.querySelector('input');
            i.focus(); i.select(); return true; }})()"""
        )
        if not ok:
            raise RuntimeError(f"no text input labelled {label!r}")
        await self.tab.send_command("Input.insertText", params={"text": value})
        for kind in ("keyDown", "keyUp"):
            await self.tab.send_command(
                "Input.dispatchKeyEvent",
                params={"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
            )
        await self.idle()

    async def set_checkbox(self, label, on):
        q = json.dumps(label)
        changed = await self.js(
            f"""(() => {{ const w = [...document.querySelectorAll('[data-testid="stCheckbox"]')]
                .find(w => w.innerText.trim() === {q});
            if (!w) return null; const i = w.querySelector('input');
            if (i.checked === {json.dumps(on)}) return false; i.click(); return true; }})()"""
        )
        if changed is None:
            raise RuntimeError(f"no checkbox {label!r}")
        if changed:
            await self.idle()

    async def page(self, title):
        """Open a page from the sidebar by its title."""
        # A link's text is "<icon name>\n\n<title>", so match on the last line.
        q = json.dumps(title)
        ok = await self.js(
            f"""(() => {{ const a = [...document.querySelectorAll('[data-testid="stSidebarNavLink"]')]
                .find(a => a.innerText.trim().split('\\n').pop().trim() === {q});
            if (!a) return false; a.click(); return true; }})()"""
        )
        if not ok:
            raise RuntimeError(f"no sidebar page {title!r}")
        await self.idle(settle=2.5)

    async def tidy(self):
        """Blur the focused field and show SHOWN_ROOT instead of this checkout's path."""
        real, shown = json.dumps(str(ROOT)), json.dumps(SHOWN_ROOT)
        # Blurring a text field makes Streamlit re-render it, so let that finish
        # before swapping the path, or the real one comes back.
        await self.js("document.activeElement && document.activeElement.blur()")
        await self.idle(settle=1.0)
        await self.js(
            f"""(() => {{ for (const i of document.querySelectorAll('input')) i.value = i.value.split({real}).join({shown});
            const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            while (walk.nextNode()) {{ const n = walk.currentNode;
                if (n.nodeValue.includes({real})) n.nodeValue = n.nodeValue.split({real}).join({shown}); }}
            }})()"""
        )
        await asyncio.sleep(0.5)

    async def shot(self, name, until):
        """Screenshot from the top of the page down to the element whose text
        starts with ``until``."""
        await self.js(
            "document.querySelectorAll('[data-testid=\"stMain\"], section.main')"
            ".forEach(e => e.scrollTo(0, 0)); window.scrollTo(0, 0)"
        )
        await asyncio.sleep(0.5)
        bottom = await self.js(
            f"""(() => {{ const el = [...document.querySelectorAll('button,p,label,h2,h3,[role=tab]')]
                .filter(el => el.innerText.trim().startsWith({json.dumps(until)}) && el.offsetParent !== null)
                .pop();
            return el ? el.getBoundingClientRect().bottom : null; }})()"""
        )
        if bottom is None:
            raise RuntimeError(f"nothing starting {until!r}")
        height = int(bottom) + 24
        await self.viewport(max(height, HEIGHT))
        await asyncio.sleep(1.5)
        await self.tidy()
        r = await self.tab.send_command(
            "Page.captureScreenshot",
            params={
                "format": "png",
                "clip": {"x": 0, "y": 0, "width": WIDTH, "height": height, "scale": 1},
            },
        )
        await self.viewport()
        path = OUT / f"{name}.png"
        path.write_bytes(base64.b64decode(r["result"]["data"]))
        print("wrote", path.relative_to(ROOT))


async def run(url):
    async with Browser(headless=True) as browser:
        tab = await browser.create_tab(url)
        app = App(tab)
        await app.viewport()
        await app.wait_text("Import", timeout=120)

        # Import: the form, the fly count and the grouping choice
        await app.page("Import")
        await app.type_into("Metadata file path", str(EXAMPLE / "metadata.xlsx"))
        await app.type_into("Data directory", str(EXAMPLE))
        await app.click("Load & Validate Data")
        await app.wait_text("Create Dataset")
        await app.shot("gui_import", until="Create Dataset")
        await app.click("Create Dataset")

        # Curate & split
        await app.page("Curate & split")
        await app.click("Run Curation")
        await app.click("Apply LD/DD Split")

        # Period & rhythmicity, Lomb-Scargle only
        await app.page("Period & rhythmicity")
        for method in ("CWT", "Autocorrelation", "MESA"):
            await app.set_checkbox(method, False)
        await app.set_checkbox("Lomb-Scargle", True)
        await app.click("Run analysis")
        await app.shot("gui_period", until="Run analysis")

        # Sleep, so the export page has more than activity and period to offer
        await app.page("Activity & Sleep")
        await app.click("Sleep", selector='[role="tab"]')
        await app.click("Detect sleep")

        # Export data
        await app.page("Save & export")
        await app.click("Export data", selector='[role="tab"]')
        await app.shot("gui_export", until="Export data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="an app that is already running, e.g. http://localhost:8501")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    proc = None
    url = args.url
    if url is None:
        port = 8599
        exe = Path(sys.executable).parent / (
            "Scripts/clockwork.exe" if sys.platform == "win32" else "clockwork"
        )
        proc = subprocess.Popen(
            [str(exe), "gui", "--server.port", str(port), "--server.headless", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        url = f"http://localhost:{port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except OSError:
                time.sleep(1)
    try:
        asyncio.run(run(url))
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
