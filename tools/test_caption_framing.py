"""Tests for the caption framing check (tools/caption_framing.py) and the path it takes from the page (tools/tour_path.mjs):
it must fail a subject that is moved out of the frame, hidden behind a wall or trees, or too far off, and pass it otherwise.

    .venv\\Scripts\\python.exe -X utf8 -m unittest tools.test_caption_framing
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import assets_testing as world  # noqa: E402

from tools import canon_parts as P  # noqa: E402
from tools import canon_sight as S  # noqa: E402
from tools import caption_framing as F  # noqa: E402
from tools import locks  # noqa: E402
from tools.test_canon_parts import Flat, quad, wall  # noqa: E402
from tools.test_stages import state  # noqa: E402

FOV = math.radians(50.0)
HOUSE_M = 10.0
# the captions that template_c.html's CAPTION_S holds back
WAITING = ("The Lake", "Gryffindor Tower", "Whomping Willow", "Grawp's clearing", "Winged-boar gates", "Hogsmeade")


def house(east=100.0, north=0.0, size=HOUSE_M):
    """A cube on the ground, its near side `east` metres off."""
    (x0, x1), (z0, z1), y = (east, east + size), (north - size / 2, north + size / 2), size
    return np.concatenate(
        [
            quad((x0, 0, z0), (x0, 0, z1), (x0, y, z1), (x0, y, z0)),
            quad((x1, 0, z1), (x1, 0, z0), (x1, y, z0), (x1, y, z1)),
            quad((x0, 0, z1), (x1, 0, z1), (x1, y, z1), (x0, y, z1)),
            quad((x1, 0, z0), (x0, 0, z0), (x0, y, z0), (x1, y, z0)),
            quad((x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0)),
        ]
    )


def crowns(*trees):
    """Crowns at (east, north), each 12 m high and 4 m round."""
    n = len(trees)
    at, full = np.array(trees, float).reshape(-1, 2), lambda v: np.full(n, v, float)
    grove = F.Crowns(S.Rounds(at, full(4.0), full(-0.5), full(12.0)), full(12.0), np.zeros(n, bool))
    return lambda *_, **__: grove


def look(solids=(), turn=0.0, eye=(0.0, 5.0, 0.0), grove=crowns(), subject=None, **kw):
    """The house seen from `eye`, `turn` degrees left of it, with `solids` standing about."""
    scene = Flat([house(), *solids])
    subject = subject or F.Subject("house", F.of_tris(house()), S.Solid(house()), assets=("s0",))
    a = math.radians(90.0 - turn)
    with mock.patch.object(F, "crowns", grove):
        return F.see(scene, subject, F.View(np.array(eye), np.array([math.sin(a), 0.0, math.cos(a)]), FOV), **kw)


class MomentTests(unittest.TestCase):
    def fault(self, seen, estimate="best", limits=F.OBJECT):
        return F.faults(limits, seen[estimate])

    def test_an_open_view_shows_all_of_it_at_its_true_size(self):
        seen = look()["best"]
        front = HOUSE_M**2 / ((2 * math.tan(FOV / 2) * 100.0) ** 2 * F.WIDTH / F.HEIGHT)
        self.assertEqual((seen.on, seen.hidden), (1.0, 0.0))
        self.assertAlmostEqual(seen.size / front, 1.0, delta=0.05)
        self.assertAlmostEqual(seen.x, 0.5, delta=0.01)
        self.assertEqual(F.faults(F.OBJECT, seen), "")

    def test_a_subject_turned_out_of_the_frame_fails(self):
        half = math.degrees(math.atan(math.tan(FOV / 2) * F.WIDTH / F.HEIGHT))
        self.assertEqual(self.fault(look(turn=60.0)), "out of frame")
        self.assertEqual(self.fault(look(turn=180.0)), "out of frame")
        self.assertAlmostEqual(look(turn=half)["best"].on, 0.5, delta=0.08)
        self.assertEqual(self.fault(look(turn=half - 4.0)), "at the edge")
        # the house stands left of a camera turned right of it
        self.assertLess(look(turn=-20.0)["best"].x, 0.5)

    def test_a_subject_behind_a_wall_fails(self):
        self.assertEqual(look([wall(50.0, -20.0, 20.0, 0.0, 30.0)])["best"].hidden, 1.0)
        self.assertEqual(self.fault(look([wall(50.0, -20.0, 20.0, 0.0, 30.0)])), "hidden")
        self.assertEqual(self.fault(look(extra=[S.Solid(wall(50.0, -20.0, 20.0, 0.0, 30.0))])), "hidden")
        self.assertAlmostEqual(look([wall(50.0, 0.0, 20.0, 0.0, 30.0)])["best"].hidden, 0.5, delta=0.05)
        self.assertEqual(self.fault(look([wall(150.0, -20.0, 20.0, 0.0, 30.0)])), "")  # behind it

    def test_a_subject_behind_a_ridge_fails(self):
        scene = Flat([house()], ground=lambda x, z: np.where(np.abs(x - 50.0) < 5.0, 20.0, 0.0))
        subject = F.Subject("house", F.of_tris(house()), S.Solid(house()), assets=("s0",))
        with mock.patch.object(F, "crowns", crowns()):
            seen = F.see(scene, subject, F.View(np.array([0.0, 5.0, 0.0]), np.array([1.0, 0.0, 0.0]), FOV))
        self.assertEqual(self.fault(seen), "hidden")

    def test_trees_hide_it_through_their_middles_and_leave_it_unsure_at_their_edges(self):
        seen = look(grove=crowns(*[(50.0, n) for n in np.arange(-8.0, 9.0, 2.0)]))
        self.assertEqual((seen["clear"].hidden, seen["hidden"].hidden), (0.0, 1.0))
        self.assertGreater(seen["best"].hidden, 0.5)
        beside = look(grove=crowns((50.0, 6.0)))  # its round is 2 m from the line to the middle, its core 3.2 m
        self.assertGreater(beside["hidden"].hidden, 0.05)
        self.assertEqual(beside["best"].hidden, 0.0)

    def test_a_subject_too_far_off_fails(self):
        self.assertEqual(self.fault(look(eye=(-100.0, 5.0, 0.0))), "too small")

    def test_the_captions_box_hides_what_is_behind_it(self):
        self.assertEqual(self.fault(look(box=(0, 0, F.WIDTH, F.HEIGHT))), "hidden")
        self.assertEqual(look(box=(0, 0, 100, 100))["best"].hidden, 0.0)

    def test_a_part_is_hidden_by_the_rest_of_its_building_but_not_by_its_own_relief(self):
        part = F.Subject("tower", F.of_tris(house()), S.Solid(house()), part="s1")
        for ahead, hidden in ((0.3, 0.0), (3.0, 1.0)):
            seen = look([wall(100.0 - ahead, -20.0, 20.0, 0.0, 30.0)], subject=part._replace(assets=("s0",)))
            self.assertAlmostEqual(seen["best"].hidden, hidden, delta=0.02)

    def test_what_stands_under_the_rest_of_the_buildings_roofs_is_no_part_of_the_outline(self):
        """A tower whose lower half is inside a lower range: the range's roof covers it, so only its free half counts. A
        wall before that half, under the open sky, leaves it part of the outline, and hides it."""
        flat = lambda y: quad((95.0, y, -9.0), (95.0, y, 9.0), (115.0, y, 9.0), (115.0, y, -9.0))  # noqa: E731
        front = wall(95.0, -9.0, 9.0, 0.0, 5.0)
        for rest, hidden in ((np.concatenate([front, flat(5.0)]), 0.0), (front, 0.5)):
            tower = F.Subject("tower", F.of_tris(house()), S.Solid(house()), part="s1", rest=S.Solid(rest))
            seen = look([rest], subject=tower._replace(assets=("s0",)))
            self.assertAlmostEqual(seen["best"].hidden, hidden, delta=0.06)

    def test_what_stands_below_the_ground_is_no_part_of_the_outline(self):
        sunk = house() - np.array([0.0, 5.0, 0.0])
        seen = look(subject=F.Subject("house", F.of_tris(sunk), S.Solid(sunk), assets=("s0",)))["best"]
        self.assertAlmostEqual(seen.hidden, 0.0, delta=0.01)

    def test_a_place_fills_the_frame_it_lies_in(self):
        """A field under a camera that looks down at it at 45 degrees fills its frame."""
        flat = np.zeros_like
        plan = np.stack(np.meshgrid(np.arange(-400.0, 400.0, 2.0), np.arange(-400.0, 400.0, 2.0)), -1).reshape(-1, 2)
        field = F.Subject("field", F.of_ground(lambda x, z: flat(x), plan, 2.0))
        with mock.patch.object(F, "crowns", crowns()):
            seen = F.see(Flat(), field, F.View(np.array([0.0, 50.0, 0.0]), np.array([1.0, -1.0, 0.0]), FOV))["best"]
        self.assertAlmostEqual(seen.size, 1.0, delta=0.12)
        self.assertEqual(seen.hidden, 0.0)


class CaptionTests(unittest.TestCase):
    GOOD = F.Seen(1.0, 0.0, 0.05, 0.5, 0.5)
    GONE = F.Seen(0.0, 1.0, 0.0, math.nan, math.nan)

    def verdict(self, pattern):
        return F.judge(F.OBJECT, [self.GOOD if c == "+" else self.GONE for c in pattern])

    def test_a_caption_needs_most_of_its_time_and_no_long_gap(self):
        self.assertTrue(self.verdict("+" * 40).passes)
        self.assertTrue(self.verdict("-" * 10 + "+" * 40).passes)
        self.assertFalse(self.verdict("-" * 11 + "+" * 40).passes)  # 5.5 s
        self.assertTrue(self.verdict("--+++" * 10).passes)
        self.assertFalse(self.verdict("-+" * 20).passes)
        self.assertEqual(self.verdict("-" * 11 + "+" * 40).faults, {"out of frame": 5.5})

    def test_a_better_time_must_suit_every_part(self):
        a, b = ([self.GOOD if c == "+" else self.GONE for c in s] for s in ("----++++++++++++++++", "++++++++++++++++++--"))
        self.assertEqual(F.better_time(F.OBJECT, [a, b], 6.0), (4, 17))
        self.assertIsNone(F.better_time(F.OBJECT, [a, b], 8.0))

    def test_a_report_has_null_for_the_middle_of_what_is_out_of_view(self):
        self.assertEqual(json.loads(json.dumps(F.plain(self.GONE), allow_nan=False)), [0.0, 1.0, 0.0, None, None])

    def test_a_subject_is_prepared_as_heavy_work(self):
        held = []

        def subjects(*_):
            held.append(len(locks.heavy_work()))
            return []
        with state(), mock.patch.object(F, "subjects", subjects):
            F.check(None, F.tour(), ["The Lake"])
        self.assertEqual(held, [1])

    def test_a_large_subject_may_run_off_the_frame(self):
        self.assertEqual(F.faults(F.OBJECT, F.Seen(0.3, 0.0, 0.12, 0.5, 0.5)), "")
        self.assertEqual(F.faults(F.OBJECT, F.Seen(0.3, 0.0, 0.08, 0.5, 0.5)), "out of frame")


class PathTests(unittest.TestCase):
    TEMPLATE = ROOT / "src" / "template_c.html"

    def other(self, old, new):
        """The tour of a page that differs from this one."""
        text = self.TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "template_c.html"
            path.write_text(text.replace(old, new), encoding="utf-8")
            return F.tour(path)

    def test_the_captions_show_about_their_stops(self):
        flight = F.tour()
        shown = [s.caption for s in F.showings(flight)]
        named = [w for _, w in flight.stops if w]
        self.assertEqual(sorted(set(shown)), sorted(set(named)))
        self.assertEqual(len(shown), len(set(shown)))
        for t, w in flight.stops:
            self.assertEqual(flight.caption[flight.at(t + 0.2)], w)
        poi = {p["name"] for p in world.data()["meta"]["extras"]["poi"]}
        self.assertEqual({s.caption for s in F.showings(flight) if not s.appears}, set(named) - poi)
        opening = next(s for s in F.showings(flight) if s.caption == "Hogwarts Castle")
        self.assertLess(opening.start, flight.total)  # it is up before the lap ends, and after the next begins
        self.assertGreater(opening.end, flight.total)

    def test_a_caption_keeps_its_time_about_its_stop_when_the_ship_and_the_tomb_show(self):
        """The stops between the ship and the tomb all come later then, by the same stretch, and so must their captions. The
        legs beside the two change, and with them the captions that show there."""
        about = []
        for later in (False, True):
            flight = F.tour(later=later)
            stop = {w: t for t, w in flight.stops}
            about.append({s.caption: (s.start - stop[s.caption], s.end - stop[s.caption]) for s in F.showings(flight)})
        usual, with_later = about
        beside = {"Hogwarts Castle", "The Lake", "Gryffindor Tower", "Hogsmeade High Street", "Shrieking Shack"}
        for caption in usual.keys() - beside:
            with self.subTest(caption=caption):
                np.testing.assert_allclose(with_later[caption], usual[caption], atol=2 * F.TRACK_S)

    def test_the_path_is_the_named_pages_own(self):
        here, moved = F.tour(), self.other("[1100, -1500, 300, 0, 0, 40,", "[1200, -1500, 300, 0, 0, 40,")
        self.assertAlmostEqual(here.eye[0][0], 1100.0, delta=1.0)
        self.assertAlmostEqual(moved.eye[0][0], 1200.0, delta=1.0)
        later = self.other("j / SUB < 0.55 ? k", "j / SUB < 0.75 ? k")
        end = lambda flight: next(s.end for s in F.showings(flight) if s.caption == "The Lake")  # noqa: E731
        self.assertGreater(end(later), end(here) + 2.0)

    def test_a_page_it_cannot_read_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "function pathAt"):
            self.other("function pathAt(t)", "function pathOf(t)")


class SceneTests(unittest.TestCase):
    """The real scene and tour."""

    def test_every_captions_surface_fills_its_bounds(self):
        for caption in P.CAPTIONS:
            with self.subTest(caption=caption):
                lo, hi = P.bounds(world, caption)
                for asset in F.WITH.get(caption, ()):
                    corners = world.payload_part(asset)[0].reshape(-1, 3)
                    lo, hi = np.minimum(lo, corners.min(axis=0)), np.maximum(hi, corners.max(axis=0))
                corners = []
                for s in F.subjects(world, caption):
                    f = s.faces
                    corners += [f.corner, f.corner + f.e1, f.corner + f.e2]
                pts = np.concatenate(corners)
                slack = 2 * F.HILLSIDE_M if caption == "Sirius's cave" else 9.0  # the Forest's squares are 8 m across
                for k in (0, 2):
                    self.assertAlmostEqual(pts[:, k].min(), lo[k], delta=slack)
                    self.assertAlmostEqual(pts[:, k].max(), hi[k], delta=slack)

    def test_a_stations_train_is_part_of_it_as_its_caption_says(self):
        [station] = F.subjects(world, "Hogsmeade station")
        self.assertEqual(station.assets, ("station", "train"))
        self.assertIn("Express", F.tour().notes["Hogsmeade station"])

    def moment(self, caption, turn=0.0, extra=()):
        flight = F.tour()
        t = next(t for t, w in flight.stops if w == caption)
        k = flight.at(t)
        f, a = flight.ahead[k], math.radians(turn)
        ahead = np.array([f[0] * math.cos(a) - f[2] * math.sin(a), f[1], f[0] * math.sin(a) + f[2] * math.cos(a)])
        [subject] = F.subjects(world, caption)
        eye = flight.eye[k]
        screens = [S.Solid(self.screen(eye, subject, off)) for off in extra]
        seen = F.see(world, subject, F.View(eye, ahead, flight.fov), extra=screens)["best"]
        return F.faults(F.LIMITS.get(caption, F.OBJECT), seen)

    def screen(self, eye, subject, off):
        """A wall 200 m wide and high, a share `off` of the way from the eye to a subject, square to it."""
        mid = np.median(subject.faces.middle, axis=0)
        way = (mid - eye) / np.linalg.norm(mid - eye)
        side = np.array([way[2], 0.0, -way[0]]) / math.hypot(way[0], way[2])
        up, at = np.cross(way, side), eye + off * (mid - eye)
        return quad(*(at + 100.0 * (u * side + v * up) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))))

    def test_the_captions_that_wait_come_and_go_while_their_places_can_be_seen(self):
        """A place out of sight for longer than BAD_RUN_S fails its caption, so by then after it comes, and from then until
        it goes, the place must show. The whole check judges two moments a second, which takes too long for a test."""
        flight = F.tour()
        for show in F.showings(flight):
            if show.caption not in WAITING:
                continue
            [subject] = F.subjects(world, show.caption)
            for t in (show.start + F.BAD_RUN_S, show.end - F.BAD_RUN_S):
                with self.subTest(caption=show.caption, t=round(t, 1)):
                    k = flight.at(t)
                    seen = F.see(world, subject, F.View(flight.eye[k], flight.ahead[k], flight.fov))["best"]
                    self.assertEqual(F.faults(F.LIMITS.get(show.caption, F.OBJECT), seen), "")

    def test_a_tour_stop_fails_when_its_subject_leaves_the_frame_or_a_wall_hides_it(self):
        for caption in ("Hagrid's hut", "The Lake"):
            with self.subTest(caption=caption):
                self.assertEqual(self.moment(caption), "")
                self.assertEqual(self.moment(caption, turn=150.0), "out of frame")
                self.assertEqual(self.moment(caption, extra=[0.3]), "hidden")


if __name__ == "__main__":
    unittest.main()
