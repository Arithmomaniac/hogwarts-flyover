"""Temporary check: stills of the page as it is and of the page rebuilt with the fix, from the same cameras."""
import asyncio, concurrent.futures, os, shutil, subprocess, sys, time
from pathlib import Path
from playwright.async_api import async_playwright
root, out = Path.cwd(), Path("stills"); parts = out / "parts"; parts.mkdir(parents=True)
run = lambda *a: subprocess.run([sys.executable, "-X", "utf8", *map(str, a)], cwd=root, check=True, stdout=subprocess.DEVNULL)
families = ["village", "castle", "trees", "grounds", "transport", "willow", "greenhouses"]
with concurrent.futures.ThreadPoolExecutor(4) as pool: list(pool.map(lambda f: run("src/build_meshes.py", "--family", f, "--part", parts / f"{f}.json"), families))
shutil.copyfile("hogwarts-flyover.html", out / "before.html")
run("src/build_meshes.py", "--parts", parts, out / "meshes.js"); run("src/assemble.py", out / "after.html", "--meshes", out / "meshes.js")
shutil.rmtree(parts); print("pages", (out / "before.html").stat().st_size, (out / "after.html").stat().st_size, flush=True)
wall, house = (354.3, 292.8, 49.3), (-385.0, 304.8, -1424.0)
at = lambda c, dx, dy, dz: ((c[0] + dx, c[1] + dy, c[2] + dz), c)
VIEWS = {"wall-east": at(wall, 6.1, 1.6, 2.3), "wall-west": at(wall, -6.1, 1.6, -2.3), "wall-far": at(wall, 22, 6, 9),
         "house-south": at(house, -6.3, 3.0, -9.0), "house-north": at(house, 6.3, 5.0, 9.0), "house-far": at(house, -20, 9, -29)}
async def main():
    async with async_playwright() as pw:
        for page_name in ("before", "after"):
            browser = await pw.chromium.launch(channel="msedge", headless=True, args=["--ignore-gpu-blocklist"])
            page = await browser.new_page(viewport={"width": 1280, "height": 720})
            for name, (eye, to) in VIEWS.items():
                began = time.time(); point = lambda p: ",".join(f"{v:.2f}" for v in p)
                await page.goto((out / f"{page_name}.html").resolve().as_uri() + f"?t=60&pause=1&hud=0&scale=1&tod=15&eye={point(eye)}&at={point(to)}")
                await page.wait_for_function("window.__hog && (__hog.error || (__hog.ready && __hog.frames >= 48))", timeout=900000, polling=500)
                if e := await page.evaluate("__hog.error || null"): raise RuntimeError(e[:2000])
                data = await page.evaluate("document.getElementById('c').toDataURL('image/png')")
                import base64; (out / f"{name}-{page_name}.png").write_bytes(base64.b64decode(data.split(",")[1]))
                print(page_name, name, f"{time.time() - began:.0f} s", await page.evaluate("document.getElementById('gpu-info').textContent"), flush=True)
            await browser.close()
asyncio.run(main())
(out / "before.html").unlink(); (out / "after.html").unlink()
