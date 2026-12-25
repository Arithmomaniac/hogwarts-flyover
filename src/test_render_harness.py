"""The render suite's classes share one Edge per test process, each class in its own browser context and page, so only
the process's first class waits for Edge to compile the page's programs. A class whose setup or teardown fails takes the
browser with it, so the next class starts a fresh one rather than inherit what broke. And the motion suite's record of a
long frame gap, on a blank page."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import frame_gaps  # noqa: E402
import pagetest  # noqa: E402


def blank(edge=None):
    """A PageTestCase class whose page is blank, not the flyover, on `edge` (by default the browser the suite shares)."""
    class Blank(pagetest.PageTestCase):
        @classmethod
        async def _open(cls):
            cls.page = await cls.context.new_page()
    if edge:
        Blank.edge = edge
    return Blank


class SharedBrowserTests(unittest.TestCase):
    def private_edge(self):
        edge = pagetest.SharedEdge()
        self.addCleanup(edge.close)
        return edge

    def test_classes_share_one_browser_each_in_its_own_context(self):
        first, second = blank(), blank()
        for cls in (first, second):
            cls.setUpClass()
            self.addCleanup(cls.tearDownClass)
        browser = first.context.browser
        self.assertIs(second.context.browser, browser)
        self.assertIsNot(second.context, first.context)
        first.tearDownClass()
        self.assertNotIn(first.context, browser.contexts)
        self.assertEqual(second.loop.run_until_complete(second.page.evaluate("6 * 7")), 42)
        second.tearDownClass()
        self.assertTrue(browser.is_connected())         # still running for the next class

    def test_a_browser_that_has_gone_is_launched_again(self):
        edge = self.private_edge()
        loop = edge.event_loop()
        gone = loop.run_until_complete(edge.launched())
        loop.run_until_complete(gone.close())
        browser = loop.run_until_complete(edge.launched())
        self.assertIsNot(browser, gone)
        self.assertTrue(browser.is_connected())

    def test_a_class_that_fails_to_start_takes_the_browser_with_it(self):
        class Failing(pagetest.PageTestCase):
            @classmethod
            async def _open(cls):
                raise RuntimeError("the page failed to start")
        Failing.edge = self.private_edge()
        with self.assertRaises(RuntimeError):
            Failing.setUpClass()
        self.assertFalse(Failing.context.browser.is_connected())

    def test_a_class_whose_context_fails_to_close_takes_the_browser_with_it(self):
        stuck = blank(self.private_edge())
        stuck.setUpClass()
        browser = stuck.context.browser
        stuck.context = mock.Mock(close=mock.AsyncMock(side_effect=RuntimeError("the context did not close")))
        with self.assertRaises(RuntimeError):
            stuck.tearDownClass()
        self.assertFalse(browser.is_connected())


class FrameGapTests(unittest.TestCase):
    """frame_gaps on a blank page whose own code blocks it."""

    def recorded(self, stall_ms):
        """The Play of a page that ran on for half a second either side of a stall."""
        edge = pagetest.SharedEdge()
        self.addCleanup(edge.close)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        async def run():
            browser = await edge.launched()
            page = await browser.new_page()
            await page.goto("about:blank")
            await page.evaluate(frame_gaps.LOGGER)

            async def play():
                await page.wait_for_timeout(500)
                await page.evaluate("""ms => { setTimeout(function stall() {
                    for (const end = performance.now() + ms; performance.now() < end;); }); }""", stall_ms)
                await page.wait_for_timeout(stall_ms + 500)
                return await frame_gaps.frames_from(page, 0)
            return await frame_gaps.record(browser, play, Path(folder.name), "stall")
        return edge.event_loop().run_until_complete(run())

    def test_a_long_gap_saves_a_trace_that_covers_it_and_the_load_round_it(self):
        play = self.recorded(frame_gaps.LONG_MS + 200)
        self.assertGreater(play.summary()["longestMs"], frame_gaps.LONG_MS + 100)
        trace, load = play.saved
        with gzip.open(trace, "rt", encoding="utf-8") as f:
            events = json.load(f)["traceEvents"]
        stalls = [e["dur"] / 1000 for e in events if e["name"] == "FunctionCall" and e["args"]["data"]["functionName"] == "stall"]
        self.assertEqual(len(stalls), 1)
        self.assertGreater(stalls[0], frame_gaps.LONG_MS)
        found = json.loads(load.read_text(encoding="utf-8"))
        self.assertAlmostEqual(found["gapMs"], play.summary()["longestMs"], places=1)
        self.assertLessEqual(found["from"], found["gapEnd"] - found["gapMs"] / 1000)
        self.assertGreaterEqual(found["to"], found["gapEnd"])
        self.assertIn("msedge.exe", {p["name"] for p in found["processes"]})      # the page that stalled kept a core busy

    def test_a_smooth_page_saves_nothing(self):
        self.assertEqual(self.recorded(frame_gaps.LONG_MS // 4).saved, [])
