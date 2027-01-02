"""When the motion suite plays a stretch again: the rule in src/test_motion.py for a cold start with a long gap, the trace
it keeps, and the replay's way into the suite's result. The browser is faked; what the machine was doing is given."""
import asyncio
import datetime
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tools import testrun
from tools.paths import ROOT

sys.path.insert(0, str(ROOT / "src"))

import frame_gaps  # noqa: E402
import test_motion  # noqa: E402

COLD = "test_a_cold_start_does_not_freeze_once_the_page_shows"
CLEAN = (17.0, True, 0.5)
LONG = float(test_motion.LONG_MS + 360)


class ColdStartRuleTests(unittest.TestCase):
    def ran(self, *attempts, load_s=9.0):
        """The record and verdict of the cold-start test, as the runner keeps them, when its attempts had these (longest
        gap in ms, in standby, other processes' cores); and the attempts it wrote down."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        left, now = list(attempts), []

        async def record(browser, play, where, name, long_ms=frame_gaps.LONG_MS):
            self.assertEqual(long_ms, test_motion.LONG_MS)       # every cold start over its limit keeps its trace
            now[:] = left.pop(0)
            return frame_gaps.Play([(0.0, 17.0), (0.0, now[0])], [50], (now[2], 0.0), [])

        case = test_motion.MotionTests(COLD)
        with mock.patch.multiple(test_motion.MotionTests, open_cold=mock.AsyncMock(), load_s=load_s), \
                mock.patch.multiple(frame_gaps, record=record, standby=lambda start, end: now[1]), \
                mock.patch.multiple(test_motion, LOGS=Path(folder.name), LIMITS=test_motion.Limits(40, 0.1, 15)), \
                mock.patch.object(test_motion.locks, "holds_quiet", lambda: True):
            result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=testrun.Recorder).run(unittest.TestSuite([case]))
        final, _, verdict = testrun.gate([case.id()], result.records, result.fixtures, set())
        kept = json.loads(next(Path(folder.name).rglob("cold-start.json")).read_text(encoding="utf-8"))
        self.assertEqual(len(kept), len(attempts) - len(left))
        return final[case.id()], verdict, kept

    def test_a_long_gap_with_the_screen_on_fails_at_once(self):
        record, verdict, kept = self.ran((LONG, False, 0.5), CLEAN)
        self.assertEqual((verdict, len(kept), kept[0]["excuse"]), ("fail", 1, None))
        self.assertNotIn("note", record)

    def test_long_gaps_in_standby_are_played_again_then_blocked(self):
        record, verdict, kept = self.ran(*[(LONG, True, 0.5)] * test_motion.ATTEMPTS, CLEAN)
        self.assertEqual((verdict, len(kept)), ("blocked", test_motion.ATTEMPTS))
        for attempt in kept:
            self.assertIn("standby", attempt["excuse"])
            self.assertEqual(attempt["longestMs"], LONG)
        self.assertEqual(record["note"].count("standby"), test_motion.ATTEMPTS)

    def test_a_pass_that_needed_a_replay_says_so(self):
        for excuse, first in (("standby", (LONG, True, 0.5)), ("other processes", (LONG, False, 9.0))):
            with self.subTest(excuse):
                record, verdict, kept = self.ran(first, CLEAN)
                self.assertEqual((verdict, len(kept)), ("pass", 2))
                for words in (f"passed on attempt 2 of {test_motion.ATTEMPTS}", f"{LONG} ms", excuse):
                    self.assertIn(words, record["note"])
        self.assertNotIn("note", self.ran(CLEAN)[0])

    def test_standby_excuses_neither_a_later_failure_with_the_screen_on_nor_a_slow_load(self):
        record, verdict, kept = self.ran((LONG, True, 0.5), (LONG, False, 0.5), CLEAN)
        self.assertEqual((verdict, len(kept)), ("fail", 2))
        self.assertIn(f"failed on attempt 2 of {test_motion.ATTEMPTS}", record["note"])
        self.assertEqual(self.ran((LONG, True, 0.5), CLEAN, load_s=15.1)[1], "fail")

    def test_standby_excuses_no_other_stretch(self):
        case, play = test_motion.MotionTests(COLD), frame_gaps.Play([(0.0, LONG)], [50], (0.5, 0.0), [])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(frame_gaps, "standby", lambda start, end: True):
            case.folder = Path(folder)
            with self.assertRaises(AssertionError):
                asyncio.run(case.measured("castle-lake", mock.AsyncMock(return_value=play), lambda s: ["a gap"]))


class StandbyTests(unittest.TestCase):
    def test_only_a_stretch_spent_wholly_in_standby_counts(self):
        at = lambda second: datetime.datetime(2027, 1, 1, 7, 0, second, tzinfo=datetime.timezone.utc).timestamp()
        events = [(frame_gaps.STARTED, 57), (frame_gaps.STANDBY, 53), (frame_gaps.AWAKE, 50), (frame_gaps.STANDBY, 20),
                  (frame_gaps.AWAKE, 10)]           # the latest first, as asked for; it lost its power in the last standby
        log = "".join(f"<Event><System><EventID>{event}</EventID><TimeCreated SystemTime='2027-01-01T07:00:{second}.1234567Z'/></System></Event>\n"
                      for event, second in events)
        with mock.patch.object(frame_gaps.subprocess, "run", lambda *args, **kwargs: mock.Mock(stdout=log)):
            for start, end, dark in ((25, 45, True), (12, 18, False), (15, 30, False), (30, 52, False), (51, 52, False), (1, 5, False), (54, 56, True), (54, 59, False), (58, 59, False)):
                with self.subTest(start=start, end=end):
                    self.assertEqual(frame_gaps.standby(at(start), at(end)), dark)
        with mock.patch.object(frame_gaps.subprocess, "run", lambda *args, **kwargs: mock.Mock(stdout="")):
            self.assertFalse(frame_gaps.standby(at(25), at(45)))


class TraceLimitTests(unittest.TestCase):
    def test_a_gap_over_the_callers_own_limit_keeps_its_trace(self):
        async def play():
            return [(0.0, 17.0), (0.0, LONG)], [50]

        async def stop(session, path=None):
            if path:
                path.write_bytes(b"trace")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(frame_gaps, "SAMPLE_S", 0.01), \
                mock.patch.multiple(frame_gaps, start_trace=mock.AsyncMock(), stop_trace=stop):
            kept = lambda *limit: [p.name for p in asyncio.run(frame_gaps.record(None, play, Path(folder), "cold", *limit)).saved]
            self.assertEqual(kept(), [])
            self.assertEqual(kept(test_motion.LONG_MS), ["cold.trace.json.gz", "cold.load.json"])


if __name__ == "__main__":
    unittest.main()
