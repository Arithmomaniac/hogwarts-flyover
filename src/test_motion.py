"""The tour in motion: frame gaps after a cold start and over four stretches of the tour, at default quality (issue #21).

The rendering tests judge paused stills and the probe compares frame times, so neither sees the page stutter or freeze as
a visitor would. These tests play it, alone on the machine (tools.testrun's motion suite holds the quiet lock), and fail
on late frames. A gap over frame_gaps.LONG_MS, or over LONG_MS in a cold start, saves a trace and the load round it beside
the measurements, in a folder of the run's own, build/logs/motion-PAGEHASH-STARTED/.

Other processes' load can only add gaps, so a stretch within its limits passes however busy the machine was. One beyond
them while other processes kept more cores busy than the probe allows (mesh_probe's caps) is played again, and is
blocked, not failed, once it has been so ATTEMPTS times. So is a cold start with a long gap while Windows was in Modern
Standby, its screen off: with a trace running, Windows then held the browser's call to show a frame for about half a
second in 6 of 26 starts on NVIDIA in January 2027, and in none of 48 with the screen on. Every attempt is recorded, and
a test that needed more than one says so in the suite's result and in `doit tested`, whatever its outcome.

On AMD, the weaker chip, this is the loading and frame-time half of the spot check before publishing (REBUILD.md), with
limits of its own: it holds half the resolution there and misses the odd refresh.
"""
import json
from pathlib import Path
import sys
import time
from typing import NamedTuple
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT))

import frame_gaps  # noqa: E402
import mesh_probe  # noqa: E402
from pagetest import GPU, PAGE, START_TIMEOUT_MS, EdgeTestCase, SharedEdge, check_adapter  # noqa: E402
from tools import locks  # noqa: E402
from tools.paths import LOGS, page_tag, write_atomic  # noqa: E402

SECONDS, LEAD_S = 40, 2             # a stretch's length, and the tour played before it, which a jump there upsets
# From five quiet runs with the changes these tests came with and four of the page before them, on NVIDIA in December
# 2026 (other processes mostly kept 0.7 to 2.0 cores busy; frames came 16.7 or 17.6 ms apart). After: 95th percentiles
# of 16.8 to 18.5 ms and one late frame (frame_gaps.LATE_MS), of 27 ms, where every other gap was under 20. Before: 95th
# percentiles of 33.5 to 35.9 ms, 6 to 42% of the frames late, and a cold start that froze for 3.3 to 3.4 s
LONG_MS, COLD_SECONDS = 100, 5


class Limits(NamedTuple):
    p95_ms: float               # a stretch's 95th-percentile gap
    late: float                 # the share of its frames over frame_gaps.LATE_MS
    load_s: float               # a first visit's loading screen


# AMD's come from five runs of the published page over four hours on 1 January 2027, other processes mostly keeping 2 to 4
# cores busy. In four, no frame of these stretches came late and the 95th percentiles were 16.8 to 18.4 ms; in the other,
# the busiest, up to 8% came late, with one of 33 ms. First visits took 8.6 to 10 s. The page before the adaptive
# resolution had 82 to 92% late on AMD, and the page before its shading program was split took 21 s or more to load.
# NVIDIA's loading is not judged
LIMITS = Limits(40, 0.1, 15) if GPU == "amd" else Limits(25, 0.02, float("inf"))
ATTEMPTS = 3
CAPS = (mesh_probe.MAX_OTHER_CORES, mesh_probe.MAX_INDUCED_CORES)


class MotionTests(EdgeTestCase):
    edge = SharedEdge()             # its own: a cold start needs a browser that has compiled nothing
    page, loaded, load_s = None, False, None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not locks.holds_quiet():
            raise unittest.SkipTest("blocked: these tests time frames, so they need the machine to themselves: run them "
                                    "as `python -X utf8 -m tools.testrun motion --gpu nvidia`")
        cls.folder = LOGS / f"motion-{page_tag()}-{time.strftime('%Y%m%dT%H%M%S')}"

    @classmethod
    def tearDownClass(cls):
        cls.edge.close()

    async def open_cold(self):
        """The page in a fresh browser with a new profile, its frames logged from the start; not yet loaded."""
        cls = type(self)
        cls.loaded = False
        await self.edge.stop()
        browser = await self.edge.launched()
        context = await browser.new_context(viewport=mesh_probe.VIEWPORT, offline=True)
        await context.add_init_script(frame_gaps.LOGGER)
        cls.page = await context.new_page()
        return browser

    async def load(self):
        await self.page.goto(PAGE.as_uri())
        await self.page.wait_for_function("window.__hog && (__hog.error || __gaps.shown >= 0)", timeout=START_TIMEOUT_MS)
        self.assertIsNone(await self.page.evaluate("__hog.error || null"))
        type(self).adapter = await check_adapter(self.page)
        type(self).load_s = round(await self.page.evaluate("__gaps.at[__gaps.shown]") / 1000, 1)
        type(self).loaded = True

    async def measured(self, name, play, faults, cold=False):
        """Assert that the stretch `name`, played by `play(label)` (a frame_gaps.Play), has no `faults(summary)`. One
        with faults that the machine may have caused is played again: with other processes over CAPS, or a `cold` start
        that loaded in time but in standby."""
        attempts, excused = [], []
        for attempt in range(1, ATTEMPTS + 1):
            began = time.time()
            result = await play(f"{name}-{attempt}")
            summary = {**result.summary(), "loadS": self.load_s}
            found, excuse = faults(summary), None
            if found and mesh_probe.over(result.load, CAPS):
                excuse = (f"while other processes kept {result.load[0]:.1f} and {result.load[1]:.1f} cores busy "
                          f"(caps of {CAPS[0]:g} and {CAPS[1]:g})")
            elif found and cold and self.load_s <= LIMITS.load_s and frame_gaps.standby(began, time.time()):
                excuse = "in standby, with the screen off"
            attempts.append({**summary, "faults": found, "excuse": excuse, "gapsMs": [round(ms, 1) for _, ms in result.gaps]})
            write_atomic(self.folder / f"{name}.json", json.dumps(attempts).encode("utf-8"))
            if excused and not excuse:
                self.note = f"{'failed' if found else 'passed'} on attempt {attempt} of {ATTEMPTS}, after {'; then '.join(excused)}"
            if not found:
                return
            if not excuse:
                self.fail(f"{'; '.join(found)}: {summary}")
            excused.append(f"{'; '.join(found)}, {excuse}")
        self.note = f"passed on none of {ATTEMPTS} attempts: {'; then '.join(excused)}"
        self.skipTest(f"blocked: {name} {self.note}")

    async def test_a_cold_start_does_not_freeze_once_the_page_shows(self):
        async def play(label):
            browser = await self.open_cold()

            async def first_seconds():
                await self.load()
                await self.page.wait_for_function("ms => __gaps.at.at(-1) - __gaps.at[__gaps.shown] >= ms",
                                                  arg=1000 * COLD_SECONDS, timeout=60000)
                return await frame_gaps.frames_from(self.page, await self.page.evaluate("__gaps.shown"))
            return await frame_gaps.record(browser, first_seconds, self.folder, label, LONG_MS)

        await self.measured("cold-start", play, lambda s: [text for wrong, text in (
            (s["longestMs"] > LONG_MS, f"a gap of {s['longestMs']} ms, over {LONG_MS}, in the first {COLD_SECONDS} s"),
            (s["loadS"] > LIMITS.load_s, f"loaded in {s['loadS']} s, over {LIMITS.load_s}")) if wrong], cold=True)

    async def smooth(self, name, start):
        """Play SECONDS of the tour from `start`."""
        if not self.loaded:
            await self.open_cold()
            await self.load()

        async def play(label):
            async def stretch():
                await self.page.evaluate("t => { __hog.set(t); __hog.pause(false); }", start - LEAD_S)
                await self.page.wait_for_timeout(1000 * LEAD_S)
                first = await self.page.evaluate("__gaps.at.length")
                await self.page.wait_for_timeout(1000 * SECONDS)
                return await frame_gaps.frames_from(self.page, first)
            result = await frame_gaps.record(self.edge.browser, stretch, self.folder, label)
            shown = await self.page.locator("#status").text_content()       # a page that has stopped still has frames
            self.assertGreater(int(shown.split("flyover ")[1].split(" /")[0]), start + 0.8 * SECONDS, shown)
            return result

        def faults(s):
            return [text for wrong, text in (
                (s["p95Ms"] > LIMITS.p95_ms, f"95th percentile gap {s['p95Ms']} ms, over {LIMITS.p95_ms}"),
                (s["late"] > LIMITS.late, f"{s['late']:.1%} of the frames late, over {LIMITS.late:.0%}"),
                (s["longestMs"] > LONG_MS, f"a gap of {s['longestMs']} ms, over {LONG_MS}")) if wrong]
        await self.measured(name, play, faults)

    async def test_the_tour_is_smooth_past_the_castle_and_the_lake(self):
        await self.smooth("castle-lake", 27)

    async def test_the_tour_is_smooth_from_the_willow_to_the_forest(self):
        await self.smooth("willow-forest", 147)

    async def test_the_tour_is_smooth_over_the_hop_to_the_castle(self):
        await self.smooth("castle-hop", 205)

    async def test_the_tour_is_smooth_over_hogsmeade(self):
        await self.smooth("hogsmeade", 354)


if __name__ == "__main__":
    unittest.main()
