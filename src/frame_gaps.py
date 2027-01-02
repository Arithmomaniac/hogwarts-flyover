"""The flyover's frame gaps as it plays, with what explains a long one: a Chrome trace and the machine's load.

record() plays a stretch of the page while the browser keeps a rolling trace and this process samples every process's
CPU time. When the longest gap between two frames passes LONG_MS, or the caller's own limit, it saves both, so a freeze
that may not come again can still be traced to its cause: NAME.trace.json.gz opens in ui.perfetto.dev or edge://tracing,
and NAME.load.json holds the cores each process kept busy round the gap.
"""
import asyncio
import base64
import contextlib
import datetime
import json
import re
import subprocess
import time
from typing import NamedTuple

import mesh_probe

LONG_MS = 500                      # a gap traced
LATE_MS = 25                       # a gap at which a display of 60 frames a second has missed a refresh
CATEGORIES = ("toplevel", "devtools.timeline", "gpu", "gpu.angle")
SAMPLE_S = 0.5
# Windows' events as it enters and leaves Modern Standby (Kernel-Power) and as it starts (Kernel-General): one that lost
# its power in standby never says that it left
STANDBY, AWAKE, STARTED = "506", "507", "12"
# every animation frame's time since the page began, the internal scale the page last reported (%), and `shown`, the
# index of the frame that took the loading screen away: the page's own callback runs after this one, so that is the
# frame before the first to find it gone
LOGGER = """(() => {
  const log = window.__gaps = { at: [], scale: [], shown: -1 }, next = window.requestAnimationFrame.bind(window);
  next(function frame(now) {
    if (log.shown < 0 && window.__hog && __hog.ready) log.shown = log.at.length - 1;
    const stats = document.getElementById("frame-stats"), scale = stats && stats.textContent.match(/at (\\d+)% resolution/);
    log.at.push(now); log.scale.push(scale ? +scale[1] : null);
    next(frame);
  });
})()"""


class Play(NamedTuple):
    """A stretch of play: each gap's end (epoch s) and length (ms), the scales the page reported, the busy cores of other
    and of induced processes over those gaps (mesh_probe.loads), and the files saved for the longest."""
    gaps: list
    scales: list
    load: tuple
    saved: list

    def summary(self):
        ms = sorted(g for _, g in self.gaps)
        return {"frames": len(ms), "fps": round(1000 * len(ms) / sum(ms), 1), "medianMs": round(ms[len(ms) // 2], 1),
                "p95Ms": round(ms[int(0.95 * len(ms))], 1), "longestMs": round(ms[-1], 1),
                "late": round(sum(g > LATE_MS for g in ms) / len(ms), 4),
                "scale": [min(self.scales), round(sum(self.scales) / len(self.scales)), max(self.scales)] if self.scales else None,
                "otherCores": round(self.load[0], 2), "inducedCores": round(self.load[1], 2),
                "saved": [str(path) for path in self.saved]}


async def frames_from(page, first):
    """(gaps, scales) of the page's frames from the LOGGER's index `first` on, as Play holds them."""
    origin, at, scale = await page.evaluate(
        "i => [performance.timeOrigin, __gaps.at.slice(i), __gaps.scale.slice(i + 1)]", first)
    return [((origin + b) / 1000, b - a) for a, b in zip(at, at[1:])], [s for s in scale if s is not None]


async def start_trace(browser):
    session = await browser.new_browser_cdp_session()
    await session.send("Tracing.start", {"transferMode": "ReturnAsStream", "streamCompression": "gzip", "traceConfig": {
        "recordMode": "recordContinuously", "includedCategories": list(CATEGORIES), "excludedCategories": ["*"]}})
    return session


async def stop_trace(session, path=None):
    """End the trace, and write it to `path` if there is one."""
    done = asyncio.get_running_loop().create_future()
    session.on("Tracing.tracingComplete", lambda event: done.done() or done.set_result(event["stream"]))
    await session.send("Tracing.end")
    stream = await asyncio.wait_for(done, 120)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            while True:
                part = await session.send("IO.read", {"handle": stream})
                f.write(base64.b64decode(part["data"]) if part.get("base64Encoded") else part["data"].encode("utf-8"))
                if part["eof"]:
                    break
    await session.send("IO.close", {"handle": stream})
    await session.detach()


def sample():
    return time.time(), mesh_probe.cpu_seconds(), mesh_probe.process_times()


async def sampling(samples):
    while True:
        await asyncio.sleep(SAMPLE_S)
        samples.append(sample())


def load_round(samples, start, end):
    """The machine's load between the last sample before `start` and the first after `end` (epoch s): the other and
    induced processes' busy cores (mesh_probe.loads), and the busiest processes'."""
    before = max((s for s in samples if s[0] <= start), key=lambda s: s[0], default=samples[0])
    after = min((s for s in samples if s[0] >= end), key=lambda s: s[0], default=samples[-1])
    seconds = max(after[0] - before[0], 1e-9)
    busy = [{"pid": pid, "name": name, "cores": round((cpu - before[2][pid][3]) / seconds, 2)}
            for pid, (_, created, name, cpu) in after[2].items() if pid and pid in before[2] and before[2][pid][1] == created]
    other, induced = mesh_probe.loads(before[1], after[1])
    return {"from": before[0], "to": after[0], "otherCores": round(other, 2), "inducedCores": round(induced, 2),
            "processes": sorted(busy, key=lambda p: -p["cores"])[:15]}


def standby(start, end):
    """Whether Windows was in Modern Standby, with the screen off, all the way from `start` to `end` (epoch s), by its
    own log. False when the log doesn't say."""
    query = (f"*[System[(Provider[@Name='Microsoft-Windows-Kernel-Power'] and (EventID={STANDBY} or EventID={AWAKE})) or "
             f"(Provider[@Name='Microsoft-Windows-Kernel-General'] and EventID={STARTED})]]")
    log = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/rd:true", "/c:20", "/f:xml"], capture_output=True, text=True).stdout
    for event, when in re.findall(r"<EventID>(\d+)</EventID>.*?SystemTime='([^']{26})", log):        # the latest first
        at = datetime.datetime.fromisoformat(when + "+00:00").timestamp()
        if at <= end and event != STANDBY:
            return False
        if at <= start:
            return True
    return False


async def record(browser, play, folder, name, long_ms=LONG_MS):
    """The Play of `play()`, a coroutine function returning (gaps, scales) as frames_from() does. A gap over `long_ms`
    saves the trace and the load round the longest to `folder`."""
    session, samples = await start_trace(browser), [sample()]
    sampler = asyncio.create_task(sampling(samples))
    saved = []
    try:
        gaps, scales = await play()
        await asyncio.sleep(2 * SAMPLE_S)            # a sample from after the last gap
        end, longest = max(gaps, key=lambda g: g[1])
        if longest > long_ms:
            saved = [folder / f"{name}.trace.json.gz", folder / f"{name}.load.json"]
    finally:
        sampler.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sampler
        await stop_trace(session, saved[0] if saved else None)
    if saved:
        saved[1].write_text(json.dumps({"gapMs": round(longest, 1), "gapEnd": end,
                                        **load_round(samples, end - longest / 1000, end)}, indent=1), encoding="utf-8")
    over_all = load_round(samples, gaps[0][0] - gaps[0][1] / 1000, gaps[-1][0])     # not the page load before a cold start's
    return Play(gaps, scales, (over_all["otherCores"], over_all["inducedCores"]), saved)
