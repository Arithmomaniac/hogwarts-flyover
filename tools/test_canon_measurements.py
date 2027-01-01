"""The measurement procedures' shared steps, on small made-up layouts whose right answers are known, and the record of when
each condition was fixed.

    python -X utf8 -m unittest tools.test_canon_measurements
"""
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tools import canon  # noqa: E402
from tools import canon_evidence as E  # noqa: E402
from tools import canon_ground as G  # noqa: E402
from tools import canon_measure_drive as drive  # noqa: E402
from tools import canon_measure_forest as forest  # noqa: E402
from tools import canon_measure_grounds as grounds  # noqa: E402
from tools import canon_measure_village as village  # noqa: E402
from tools import canon_measurements as M  # noqa: E402
from tools.paths import page_tag  # noqa: E402

import mesh_source  # noqa: E402


def layer(n=100):
    """An open local layer of n x n 2 m texels, rows north to south and columns west to east, its south-west corner at 0."""
    grid = mesh_source.Grid({"nx": n, "ny": n, "aff": [[1 / (2.0 * n), 0.0, 0.0], [0.0, -1 / (2.0 * n), 1.0]]})
    ii, jj = np.mgrid[0:n, 0:n]
    east, north = grid.to_world(ii, jj)
    empty = np.zeros((n, n), bool)
    return {"grid": grid, "E": east, "N": north, "ground": np.zeros((n, n)), "water": np.full((n, n), -2.0),
            "surface": np.ones((n, n), int), "trees": np.zeros((n, n)), "road": np.zeros((n, n)), "blocked": empty.copy(),
            "building": empty.copy()}


def draw(f, *lines, width=3.0):
    """The texels within half a width of any of the polylines."""
    import shapely
    ink = shapely.union_all([shapely.LineString(p) for p in lines]).buffer(width)
    return shapely.contains_xy(ink, f["E"], f["N"])


class WayTests(unittest.TestCase):
    def test_a_way_is_as_long_as_a_straight_walk_not_as_its_texel_path(self):
        f = layer()
        a, b = np.array([21.0, 21.0]), np.array([181.0, 85.0])
        found = G.way(f, a, b, np.ones((100, 100), bool))
        self.assertAlmostEqual(G.length(found.line), math.dist(a, b), delta=1.0)
        self.assertGreater(G.length(found.path), 1.05 * math.dist(a, b))

    def test_a_way_goes_round_what_it_may_not_cross_and_says_how_far_short_it_stops(self):
        f = layer()
        passable = np.ones((100, 100), bool)
        passable[20:, 50] = False                                 # a wall across all but the northern 40 m
        a, b = np.array([61.0, 21.0]), np.array([141.0, 21.0])
        found = G.way(f, a, b, passable)
        round_it = 2 * math.dist(a, (101.0, 161.0))
        self.assertAlmostEqual(G.length(found.line), round_it, delta=0.02 * round_it)
        passable[:, 50] = False
        self.assertAlmostEqual(G.way(f, a, b, passable).gap, 42.0, delta=0.1)

    def test_a_costly_shortcut_is_not_taken_when_the_line_is_pulled_straight(self):
        f = layer()
        street = draw(f, [(20, 20), (20, 150), (150, 150)])
        found = G.way(f, (20.0, 20.0), (150.0, 150.0), np.ones((100, 100), bool), np.where(street, 1.0, 20.0))
        self.assertGreater(G.length(found.line), 240.0)           # by the street; straight across is 184 m

    def test_a_grade_bars_a_step_too_steep_for_it(self):
        f = layer()
        f["ground"] = np.where(f["E"] > 100.0, 5.0, 0.0)
        starts, _ = G.nearest_texel(f, ~f["blocked"], (50.0, 50.0))
        beyond = np.ravel_multi_index(G.texels(f, np.array([150.0, 50.0])), f["E"].shape)
        self.assertTrue(np.isfinite(G.search(f, starts, ~f["blocked"], grade=3.0)[0][beyond]))
        self.assertFalse(np.isfinite(G.search(f, starts, ~f["blocked"], grade=1.0)[0][beyond]))

    def test_right_turns_are_positive_and_left_ones_negative(self):
        north_then_east = np.array([[0.0, 0.0], [0.0, 50.0], [50.0, 50.0]])
        north_then_west = north_then_east * [-1.0, 1.0]
        self.assertAlmostEqual(G.turns(north_then_east)[0].max(), 90.0, delta=1.0)
        self.assertAlmostEqual(G.turns(north_then_west)[0].max(), 0.0, delta=1.0)
        self.assertAlmostEqual(float(G.turns(north_then_east)[1][np.argmax(G.turns(north_then_east)[0])]), 50.0, delta=1.0)


class StreetTests(unittest.TestCase):
    def test_the_street_is_measured_down_from_its_castle_end_whichever_way_it_was_traced(self):
        import shapely
        traced = [(0.0, 0.0), (100.0, 0.0)]
        for line in (traced, traced[::-1]):
            street = G.HighStreet(shapely.LineString(line), castle=(-500.0, 200.0))
            self.assertAlmostEqual(street.down((30.0, 8.0)), 30.0)
            self.assertAlmostEqual(street.side((30.0, 8.0)), 8.0)         # going east, north is on the left
            self.assertAlmostEqual(street.side((30.0, -5.0)), -5.0)

    def test_two_people_see_each_other_unless_a_house_or_a_rise_stands_between(self):
        import shapely
        flat = lambda x, z: np.zeros(len(x))
        rise = lambda x, z: 4.0 * (np.abs(x - 10.0) < 2.0)
        a, b = np.array([0.0, 0.0]), np.array([20.0, 0.0])
        self.assertTrue(village.clear_view(a, b, [shapely.box(5, 3, 15, 9)], flat))
        self.assertFalse(village.clear_view(a, b, [shapely.box(5, -3, 15, 9)], flat))
        self.assertFalse(village.clear_view(a, b, [], rise))

    def test_the_closest_places_are_between_the_near_walls(self):
        import shapely
        a, b = (village.standing_places(shapely.box(x, 0, x + 10, 10), 0.5) for x in (0.0, 40.0))
        closest, pairs = village.close_pairs(a, b, 20.0)
        self.assertAlmostEqual(closest, 29.0, delta=0.5)
        self.assertEqual(len(pairs), 0)
        self.assertGreater(len(village.close_pairs(a, b, 30.0)[1]), 0)

    def test_a_walk_doubles_back_only_where_the_way_on_uses_the_same_street(self):
        shop, on = (0.0, 5.0), np.array([[0.0, 5.0], [0.0, 0.0], [200.0, 0.0]])
        from_above = np.array([[-100.0, 0.0], [0.0, 0.0], [0.0, 5.0]])
        from_below = np.array([[90.0, 60.0], [90.0, 0.0], [0.0, 0.0], [0.0, 5.0]])
        self.assertEqual(village.retraced(from_above, on, away_from=shop), 0.0)
        self.assertAlmostEqual(village.retraced(from_below, on, away_from=shop), 90.0 - village.NEAR_FRONT_M + 12.0, delta=8.0)

    def test_an_overshoot_is_slight_only_from_far_enough_away_and_an_overshoot_only_if_the_shop_lies_beyond(self):
        import shapely
        shop = shapely.box(130.0, -5.0, 140.0, 5.0)                       # its wall 130 m from the aim, so 100 m to near it
        starts = [(-150.0, 0.0), (-199.0, 0.0), (-201.0, 0.0), (400.0, 0.0)]
        least, jump, slight, beyond = village.overshoots(starts, (0.0, 0.0), shop)
        self.assertAlmostEqual(least, 100.0)
        self.assertEqual(slight.tolist(), [False, False, True, True])
        self.assertEqual(beyond.tolist(), [False, False, True, False])    # from 400 m the shop comes before the aim
        self.assertEqual(village.overshoots([(1.0, 0.0)], (0.0, 0.0), shapely.box(20, 0, 30, 9))[0], 0.0)


class SideStreetTests(unittest.TestCase):
    """A street running east from its mouth at (10, 50), its end and the turnings off it."""

    def street(self, *lines):
        f = layer()
        mask = draw(f, *lines, width=2.0)
        dist = G.search(f, G.nearest_texel(f, mask, (10.0, 50.0))[0], mask)[0].reshape(mask.shape)
        pieces = G.shells(f, dist)
        return pieces, lambda x, y: min(range(len(pieces)), key=lambda k: math.dist(pieces[k].at, (x, y)))

    def ends_at(self, *lines):
        pieces, piece = self.street(*lines)
        return pieces[village.street_beyond(pieces, piece(60.0, 50.0))[-1]].at

    def test_a_street_ends_where_it_stops_or_no_way_carries_straight_on(self):
        main = [(10.0, 50.0), (120.0, 50.0)]
        np.testing.assert_allclose(self.ends_at(main), [120.0, 50.0], atol=4.0)
        across = [(120.0, 10.0), (120.0, 90.0)]
        np.testing.assert_allclose(self.ends_at(main, across), [120.0, 50.0], atol=5.0)
        on_past_a_side_street = self.ends_at([(10.0, 50.0), (180.0, 50.0)], [(120.0, 50.0), (120.0, 120.0)])
        np.testing.assert_allclose(on_past_a_side_street, [180.0, 50.0], atol=4.0)
        round_a_bend = self.ends_at([(10.0, 50.0), (120.0, 50.0), (120.0, 120.0)])
        np.testing.assert_allclose(round_a_bend, [120.0, 120.0], atol=4.0)
        past_a_yard = self.ends_at(main, [(90.0, 50.0), (90.0, 66.0)])
        np.testing.assert_allclose(past_a_yard, [120.0, 50.0], atol=4.0)

    def test_turning_off_at_a_junction_is_not_following_the_street_and_a_bend_or_a_side_street_is(self):
        off = [(100.0, 50.0), (100.0, 120.0)]
        for lines, at, count in (([[(10.0, 50.0), (180.0, 50.0)], off], (100.0, 110.0), 1),
                                 ([[(10.0, 50.0), (180.0, 50.0)], off], (170.0, 50.0), 0),
                                 ([[(10.0, 50.0), (100.0, 50.0), (100.0, 120.0)]], (100.0, 110.0), 0)):
            pieces, piece = self.street(*lines)
            self.assertEqual(village.turnings(pieces, piece(*at)), count, (at, count))

    def test_a_front_looks_onto_a_street_only_straight_ahead_of_it(self):
        street = np.column_stack([np.arange(0.0, 40.0, 2.0), np.zeros(20)])
        wall = lambda x0, x1, y: np.array([[x0, y], [x1, y]])
        south, east = np.array([0.0, -1.0]), np.array([1.0, 0.0])
        self.assertTrue(village.looks_onto(wall(7.0, 13.0, 5.0), south, street, 1.5))
        self.assertTrue(village.looks_onto(wall(36.0, 60.0, 5.0), south, street, 1.5))        # only one end of it is on the street
        self.assertFalse(village.looks_onto(wall(7.0, 13.0, 5.0), -south, street, 1.5))
        self.assertFalse(village.looks_onto(wall(7.0, 13.0, 12.0), south, street, 1.5))
        self.assertFalse(village.looks_onto(np.array([[45.0, 2.0], [45.0, 8.0]]), east, street, 1.5))

    def test_the_streets_direction_is_its_last_stretchs_and_runs_from_its_mouth(self):
        bend = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 30.0]])
        np.testing.assert_allclose(village.street_axis(bend, 20.0), [0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(village.street_axis(bend[::-1], 40.0), [-1.0, 0.0], atol=1e-6)

    def test_a_front_wholly_beyond_the_inn_is_told_apart_from_one_that_overlaps_it_on_either_side(self):
        inn = ("hogs-head", "hogs-head/1", np.array([[40.0, 3.0], [50.0, 3.0]]), None)
        house = lambda name, x0, x1, y=3.0: ("village-house", name, np.array([[x1, y], [x0, y]]), None)
        fronts = [inn, house("before", 20.0, 38.0), house("level", 41.0, 50.0, -3.0), house("overlaps", 45.0, 54.0, -3.0),
                  house("beyond", 50.0, 58.0), house("far", 70.0, 78.0, -3.0)]
        beyond, past = village.past_inn(fronts, np.array([1.0, 0.0]))
        self.assertEqual(beyond, ["beyond", "far"])
        self.assertEqual(past, {"before": -12.0, "level": 0.0, "overlaps": 4.0})


class DriveTests(unittest.TestCase):
    """Roads drawn as build_final.py draws the page's: a 0.72 m map mask blurred by 0.7 pixels, raised by a quarter and
    read on 2 m texels, at any slant."""

    def drawn(self, *shapes, slant=0.0, n=160):
        import shapely
        from scipy import ndimage as ndi
        f = layer(n)
        ink = shapely.union_all(shapes)
        c, s = math.cos(slant), math.sin(slant)
        k = (np.arange(int(3 * n / 0.72)) * 0.72) - n / 2
        x, y = np.meshgrid(k, k)
        mid = n * np.ones(2)
        world = np.stack([c * (x - mid[0]) - s * (y - mid[1]), s * (x - mid[0]) + c * (y - mid[1])], -1) + mid
        soft = np.clip(ndi.gaussian_filter(shapely.contains_xy(ink, world[..., 0], world[..., 1]).astype(np.float32), 0.7) * 1.25, 0, 1)
        e, w = f["E"] - mid[0], f["N"] - mid[1]
        at = [(-s * e + c * w + mid[1] + n / 2) / 0.72, (c * e + s * w + mid[0] + n / 2) / 0.72]
        f["road"] = np.round(255 * ndi.map_coordinates(soft, at, order=1)) / 255
        return f

    def read(self, line, width=7.2, *more, slant=0.0, grass=None):
        import shapely
        f = self.drawn(shapely.LineString(line).buffer(width / 2), *more, slant=slant)
        rough = G.resampled(np.asarray(line, float), 2.0)
        found, wide = drive.tested_line(f, rough + np.random.default_rng(1).uniform(-1, 1, rough.shape), grass)
        keep = slice(12, -12)                               # a made-up road ends square; the drive runs on
        return found[keep], wide[keep]

    @staticmethod
    def bend(radius, turn, legs=50.0, start=(60.0, 160.0)):
        t = np.radians(np.linspace(0.0, turn, 80))
        arc = np.column_stack([radius * np.sin(t), radius * (1 - np.cos(t))])
        ahead = np.array([math.cos(t[-1]), math.sin(t[-1])])
        return np.vstack([[-legs, 0.0], arc, arc[-1] + legs * ahead]) + start + [legs, 0.0]

    def test_width_radius_and_turn_read_within_the_published_uncertainty(self):
        policy = {c["metric"]: c for c in E.MEASUREMENTS[E.SWEEPING_DRIVE_MEASUREMENT]["conditions"]}
        for slant in (0.0, 0.3, 0.7):
            for radius, turn in ((16.0, 90.0), (30.0, 60.0)):
                line, width = self.read(self.bend(radius, turn), slant=slant)
                self.assertAlmostEqual(width.min(), 7.2, delta=policy["narrowest_width"]["uncertainty"])
                self.assertAlmostEqual(drive.sustained_turn(drive.headings(line))[0], turn, delta=policy["largest_turn"]["uncertainty"])
                if radius == 16.0:
                    self.assertAlmostEqual(drive.bend_radii(line).min(), radius, delta=policy["tightest_radius"]["uncertainty"])

    def test_a_corner_or_a_kink_cannot_pass_as_a_broad_curve(self):
        limit = next(c for c in E.MEASUREMENTS[E.SWEEPING_DRIVE_MEASUREMENT]["conditions"] if c["metric"] == "tightest_radius")
        for turn in (45.0, 90.0):
            d = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn))])
            line, _ = self.read(np.array([[60.0, 140.0], [120.0, 140.0], np.array([120.0, 140.0]) + 60.0 * d]), slant=0.4)
            self.assertLess(drive.bend_radii(line).min(), limit["minimum_m"] + limit["uncertainty"])
        straight, _ = self.read([[60.0, 140.0], [180.0, 150.0]])
        self.assertLess(drive.sustained_turn(drive.headings(straight))[0], 5.0)

    def test_a_narrow_place_is_found_and_a_side_path_does_not_bend_the_drive(self):
        import shapely
        line = [[60.0, 140.0], [200.0, 140.0]]
        pinch = shapely.box(120.0, 141.4, 132.0, 150.0)
        f = self.drawn(shapely.LineString(line).buffer(3.6).difference(pinch))
        found, width = drive.tested_line(f, G.resampled(np.array(line), 2.0), None)
        k = int(np.argmin(width[12:-12])) + 12
        self.assertAlmostEqual(width[k], 5.0, delta=1.0)
        self.assertTrue(118.0 < found[k, 0] < 134.0)
        side = shapely.LineString([[130.0, 140.0], [138.0, 190.0]]).buffer(1.8)
        found, width = self.read(line, 7.2, side)
        self.assertGreater(drive.bend_radii(found).min(), 60.0)
        self.assertGreater(width.min(), 6.4)

    def test_a_turn_goes_on_past_the_grids_wobble_but_not_past_a_turn_back(self):
        up = np.concatenate([np.linspace(0, 30, 30), np.linspace(30, 27, 5), np.linspace(27, 60, 30)])
        self.assertAlmostEqual(drive.sustained_turn(up)[0], 60.0)
        back = np.concatenate([np.linspace(0, 30, 30), np.linspace(30, 20, 5), np.linspace(20, 55, 30)])
        self.assertAlmostEqual(drive.sustained_turn(back)[0], 35.0)
        self.assertAlmostEqual(drive.sustained_turn(-back)[0], 35.0)

    def test_the_tested_line_stops_a_width_short_of_the_loops_grass(self):
        import shapely
        loop = shapely.Point(200.0, 140.0).buffer(24.0).difference(shapely.Point(200.0, 140.0).buffer(16.0))
        drive_in = shapely.LineString([[60.0, 140.0], [178.0, 140.0]]).buffer(3.6)
        f = self.drawn(drive_in, loop)
        grass, area = drive.island(f, np.array([215.0, 140.0]))
        self.assertAlmostEqual(area, math.pi * 16.0 ** 2, delta=60.0)
        line, _ = drive.tested_line(f, G.resampled(np.array([[62.0, 140.0], [178.0, 140.0]]), 2.0), grass)
        self.assertAlmostEqual(line[-1, 0], 200.0 - 16.0 - 7.2, delta=3.0)
        self.assertIsNone(drive.island(self.drawn(drive_in), np.array([200.0, 140.0])))
        field = shapely.box(10.0, 170.0, 150.0, 300.0)
        fenced = self.drawn(drive_in, loop, field.buffer(3.0).difference(field))
        np.testing.assert_allclose(drive.island(fenced, np.array([140.0, 165.0]))[0].mean(axis=0), [200.0, 140.0], atol=2.0)


class ForestTests(unittest.TestCase):
    def pieces(self, *lines):
        f = layer()
        mask = draw(f, *lines)
        start, _ = G.nearest_texel(f, mask, lines[0][0])
        return G.shells(f, G.search(f, start, mask)[0].reshape(mask.shape))

    def test_a_path_that_divides_has_one_fork_and_a_stub_or_a_bend_has_none(self):
        stem = [(100, 10), (100, 90)]
        left, right = [(100, 90), (50, 150)], [(100, 90), (150, 150)]
        [(k, arms)] = G.forks(self.pieces(stem, left, right))
        self.assertEqual(len(arms), 2)
        self.assertAlmostEqual(self.pieces(stem, left, right)[k].d, 80.0, delta=8.0)
        self.assertEqual(G.forks(self.pieces(stem, right)), [])
        self.assertEqual(G.forks(self.pieces(stem, right, [(100, 90), (84, 98)])), [])

    def test_a_path_and_a_burn_that_cut_the_forest_leave_it_one_forest(self):
        f = layer()
        burn = draw(f, [(0, 170), (200, 170)], width=11.0) | draw(f, [(20, 0), (20, 170)], width=3.0)
        wood = (f["N"] > 60.0) & ~draw(f, [(110, 0), (110, 200)]) | (np.hypot(f["E"] - 70.0, f["N"] - 20.0) < 12.0)
        wood &= ~burn
        f["water"] = np.where(burn, 0.3, -2.0)
        f["surface"] = np.where(wood, G.FOREST_FLOOR, 1)
        f["trees"] = wood.astype(float)
        f["road"] = draw(f, [(110, 0), (110, 195)], width=2.5).astype(float)
        world = mock.Mock()
        world.data.return_value = {"meta": {"lake": -50.0}}
        with mock.patch.object(G, "_local", return_value=f), mock.patch.object(G, "hut_front", return_value=np.array([100.0, 40.0])):
            body, depth = G.forest(world)
            path = G.forest_path(world)
        at = lambda e, n: G.texels(f, np.array([e, n]))
        self.assertTrue(body[at(40, 120)] and body[at(110, 120)] and body[at(190, 120)] and body[at(110, 170)])
        self.assertFalse(body[at(20, 25)])                        # along the burn where it has left the Forest
        self.assertFalse(body[at(70, 20)])                        # a copse of its own
        self.assertAlmostEqual(depth[at(110, 100)], 40.0, delta=3.0)
        np.testing.assert_allclose(path.entry, [110.0, 62.0], atol=4.0)
        self.assertAlmostEqual(max(p.d for p in path.pieces), 133.0, delta=6.0)
        self.assertAlmostEqual(path.whole, 133.0, delta=2 * G.SHELL_M)       # not the 60 m of it outside the Forest

    def test_a_path_carries_on_over_a_short_break_at_its_end_but_not_a_long_one_nor_to_a_track_beside_it(self):
        f = layer()
        track = draw(f, [(20, 100), (80, 100)], [(92, 100), (150, 100)], [(175, 100), (195, 100)], [(20, 112), (60, 112)], width=1.5)
        entry, _ = G.nearest_texel(f, track, (20.0, 100.0))
        joined = G.carried_on(f, track, entry)
        reached = f["E"][joined]
        self.assertAlmostEqual(reached.max(), 150.0, delta=3.0)
        self.assertEqual(int((joined & (f["N"] > 108.0)).sum()), 0)
        self.assertAlmostEqual(max(p.d for p in G.shells(f, G.search(f, entry, joined)[0].reshape(joined.shape))), 130.0, delta=5.0)

    def test_a_path_the_page_carries_past_the_local_layer_runs_on_from_its_ink_or_not_at_all(self):
        f = layer()
        track = draw(f, [(100, 10), (100, 90)], width=2.5)
        dist = np.where(track, 0.0, np.inf)
        world = mock.Mock()
        with mock.patch.object(G, "_local", return_value=f):
            world.data.return_value = {"meta": {"forest_path": [[100.0, 60.0], [100.0, 90.0], [100.0, 300.0]]}}
            on = G.carried_past(world, dist)
            world.data.return_value = {"meta": {"forest_path": [[160.0, 60.0], [160.0, 300.0]]}}
            apart = G.carried_past(world, dist)
            world.data.return_value = {"meta": {}}
            none = G.carried_past(world, dist)
        np.testing.assert_allclose(on[[0, -1]], [[100.0, 93.0], [100.0, 300.0]], atol=2.5)
        self.assertEqual((len(apart), len(none)), (0, 0))

    def test_every_branch_counts_towards_the_whole_path(self):
        stem, right, left = [(100, 10), (100, 90)], [(100, 90), (180, 90)], [(100, 90), (20, 90)]
        alone, both = (G.SHELL_M * len(self.pieces(stem, *more)) for more in ([right], [right, left]))
        self.assertAlmostEqual(alone, 160.0, delta=16.0)
        self.assertAlmostEqual(both, 240.0, delta=24.0)

    def test_a_fall_counts_only_over_a_long_enough_and_wooded_stretch(self):
        z = np.concatenate([np.linspace(50.0, 20.0, 41), np.full(20, 20.0)])      # 30 m down over 400 m
        wooded = np.ones(len(z), bool)
        fall, stretch = forest.greatest_fall(z, wooded)
        self.assertAlmostEqual(fall, 30.0)
        self.assertGreaterEqual(stretch, 300.0)
        self.assertEqual(forest.greatest_fall(z[::-1], wooded)[0], 0.0)
        wooded[::20] = False
        self.assertEqual(forest.greatest_fall(z, wooded), (0.0, 0.0))
        cliff = np.where(np.arange(61) < 5, 50.0, 20.0)
        self.assertAlmostEqual(forest.greatest_fall(cliff, np.ones(61, bool))[0], 30.0)

    def test_trees_stand_beside_a_walk_by_their_crowns_and_a_clump_by_its_crowns_touching(self):
        line = np.column_stack([np.arange(0.0, 101.0), np.zeros(101)])
        at = np.array([[20.0, 4.5], [27.0, 6.0], [34.0, 8.0], [60.0, 5.5], [90.0, 30.0], [96.0, 30.0]])
        trees = G.Trees(at, np.full(6, 12.0), np.full(6, 4.0))
        near, k = forest.beside(line, trees)
        self.assertEqual(near.tolist(), [True, False, False, False, False, False])
        self.assertEqual(int(k[0]), 20)
        self.assertEqual(forest.largest_clump(trees, near).tolist(), [0, 1, 2])
        self.assertEqual(len(forest.largest_clump(trees, np.zeros(6, bool))), 0)

    def test_a_clump_joined_to_the_forest_is_not_a_clump_of_its_own(self):
        line = np.column_stack([np.arange(0.0, 101.0), np.zeros(101)])
        at = np.array([[20.0, 4.5], [27.0, 6.0], [34.0, 8.0], [80.0, 4.5], [86.0, 6.0]])
        trees = G.Trees(at, np.full(5, 12.0), np.full(5, 4.0))
        near, _ = forest.beside(line, trees)
        self.assertEqual(forest.largest_clump(trees, near).tolist(), [0, 1, 2])
        self.assertEqual(forest.largest_clump(trees, near, np.array([0, 0, 1, 0, 0], bool)).tolist(), [3, 4])
        self.assertEqual(len(forest.largest_clump(trees, near, np.ones(5, bool))), 0)

    def test_a_tree_borders_the_way_when_nothing_stands_between_and_it_is_passed_before_the_end(self):
        line = np.column_stack([np.arange(0.0, 51.0), np.zeros(51)])
        at = np.array([[10.0, 6.0], [10.0, 16.0], [20.0, -11.0], [30.0, 13.0], [40.0, 7.0], [55.0, 2.0], [-6.0, 1.0]])
        trees = G.Trees(at, np.full(7, 12.0), np.full(7, 4.0))
        kept, gap, left = forest.bordering(line, trees)
        self.assertEqual(kept.tolist(), [0, 2, 4])          # not the one behind the first, one too far off, nor one past an end
        np.testing.assert_allclose(gap, [2.0, 7.0, 3.0])
        self.assertEqual(left.tolist(), [True, False, True])
        wall = lambda pts: np.abs(pts[:, 1] - 2.0) < 0.6
        self.assertEqual(forest.bordering(line, trees, wall)[0].tolist(), [2])

    def test_a_bulge_is_distinct_from_half_a_circle_up_and_only_outward_and_only_before_the_end(self):
        import shapely
        field = shapely.box(0.0, -200.0, 400.0, 0.0)
        ring = lambda x, rx, ry: shapely.affinity.scale(shapely.Point(x, 0.0).buffer(1.0, 64), rx, ry)

        def most(wood, end=300.0):
            walk = G.resampled(np.array(wood.buffer(4.0).exterior.coords), 1.0)
            walk = walk[(walk[:, 1] > -1.0) & (walk[:, 0] > 100.0) & (walk[:, 0] < end)]
            walk = np.roll(walk, -1 - int(np.argmax(np.hypot(*np.diff(walk, axis=0).T))), axis=0)        # from one end on
            found = forest.bulges(wood, walk if walk[0, 0] < walk[-1, 0] else walk[::-1])
            return found[0] if found else None

        half = most(field.union(ring(200.0, 25.0, 25.0)))
        self.assertAlmostEqual(half.against_half_circle, 1.0, delta=0.08)
        self.assertAlmostEqual(half.neck, 50.0, delta=4.0)
        self.assertLess(most(field.union(ring(200.0, 25.0, 8.0))).against_half_circle, 0.5)
        self.assertGreater(most(field.union(ring(200.0, 15.0, 15.0)).union(ring(200.0, 15.0, 30.0))).against_half_circle, 1.5)
        self.assertIsNone(most(field.difference(ring(200.0, 25.0, 12.0))))
        self.assertTrue(65.0 < half.before_end < 90.0)
        self.assertLess(most(field.union(ring(200.0, 25.0, 25.0)), 215.0).neck, 45.0)     # it stops before going all round

    def test_a_masks_outline_is_its_texels(self):
        f = layer(40)
        shape = forest.outlined(f, draw(f, [(20.0, 20.0), (20.0, 60.0)], width=6.0), (0.0, 0.0), (80.0, 80.0))
        self.assertAlmostEqual(shape.area, 4.0 * draw(f, [(20.0, 20.0), (20.0, 60.0)], width=6.0).sum())
        self.assertAlmostEqual(forest.outlined(f, np.ones((40, 40), bool), (10.0, 10.0), (30.0, 30.0)).area, 400.0)

    def test_the_trees_are_the_ones_the_site_tests_stand(self):
        import assets_testing as world
        import mesh_footprint
        import test_site
        lo, hi = np.array([-560.0, -420.0]), np.array([-380.0, -240.0])
        ours = G.standing_trees(world, lo, hi)
        theirs = test_site.SightLines(mesh_source, world.data(), lo, hi, mesh_footprint.decoded(world.levelled()["footprint"])).trees
        inside = ~np.isnan(theirs["H"]) & (theirs["ctr"] >= lo).all(axis=1) & (theirs["ctr"] <= hi).all(axis=1)
        self.assertGreater(inside.sum(), 50)
        order = lambda at: np.lexsort(at.T)
        a, b = order(ours.at), order(theirs["ctr"][inside])
        np.testing.assert_allclose(ours.at[a], theirs["ctr"][inside][b])
        np.testing.assert_allclose(ours.height[a], theirs["H"][inside][b])
        np.testing.assert_allclose(ours.crown[a], theirs["r"][inside][b])


    def test_the_forests_trees_beyond_the_detailed_map_are_the_ones_the_site_tests_stand(self):
        import assets_testing as world
        import test_site
        lo, hi = np.array([-900.0, 1500.0]), np.array([-700.0, 1700.0])
        site = test_site.PackedSiteTests("far_trees")
        site.setUpClass()
        at, _, stands, _, height = site.far_trees(lo, hi)
        stands &= (at >= lo).all(axis=1) & (at <= hi).all(axis=1)
        ours = G.standing_trees(world, lo, hi)
        self.assertGreater(stands.sum(), 100)
        a, b = np.lexsort(ours.at.T), np.lexsort(at[stands].T)
        np.testing.assert_allclose(ours.at[a], at[stands][b])
        np.testing.assert_allclose(ours.height[a], height[stands][b], rtol=1e-6)
        with self.assertRaises(ValueError):
            G.standing_trees(world, np.array([-900.0, 2400.0]), np.array([-700.0, 2600.0]))


class CarTests(unittest.TestCase):
    """The way a car can drive from (0, 0) to (0, 120), 40 m either side of the straight line."""

    def drive(self, trees=(), height=lambda x, z: 0.0 * x, water=lambda x, z: -1.0 + 0.0 * x, closed=lambda x, z: x > 1e9):
        at = np.array(trees, float).reshape(-1, 2)
        wood = G.Trees(at, np.full(len(at), 10.0), np.full(len(at), 3.0))                 # trunks 0.37 m in radius
        return forest.car_way(lambda x, z: (height(x, z), water(x, z)), closed, wood, (0.0, 0.0), (0.0, 120.0), half=40.0)

    def test_open_ground_is_driven_straight(self):
        found = self.drive()
        self.assertAlmostEqual(G.length(found.line), 120.0, delta=0.5)
        self.assertLess(found.turn, 1.0)

    def test_a_row_of_trees_is_passed_only_by_a_gap_wide_enough_for_the_car(self):
        row = lambda gap: [(x, 60.0) for x in np.concatenate([np.arange(-44.0, 10.1, 2.0), np.arange(10.0 + gap, 46.0, 2.0)])]
        self.assertIsNone(self.drive(row(2.9)))                                            # 2.2 m between the trunks
        found = self.drive(row(4.0))
        at = found.line[np.argmin(np.abs(found.line[:, 1] - 60.0))]
        self.assertTrue(10.0 < G.resampled(found.line, 0.5)[np.argmin(np.abs(G.resampled(found.line, 0.5)[:, 1] - 60.0)), 0] < 14.0, at)
        self.assertGreaterEqual(found.trunk, forest.CAR_CLEAR_M)
        self.assertGreater(G.length(found.line), 121.0)

    def test_no_bank_stops_the_car_but_it_takes_the_easiest_way_up_there_is(self):
        bank = lambda slope: lambda x, z: np.clip(z - 50.0, 0.0, 10.0) * slope
        gentle = self.drive(height=bank(0.25))
        self.assertAlmostEqual(gentle.climb, 25.0, delta=1.0)
        self.assertEqual(gentle.steep, 0.0)
        sheer = self.drive(height=bank(1.2))
        self.assertAlmostEqual(sheer.climb, 120.0, delta=3.0)
        self.assertAlmostEqual(sheer.steep, 10.0, delta=2.5)
        slanted = self.drive(height=bank(0.4))                                             # too steep head on, not aslant
        self.assertLess(slanted.steep, 5.0)                                                # of the bank's 10 m
        self.assertAlmostEqual(slanted.tilt, 40.0, delta=1.0)
        ramp = lambda x, z: 9.0 * np.where(x > 20.0, np.clip((z - 30.0) / 50.0, 0.0, 1.0), np.clip((z - 50.0) / 10.0, 0.0, 1.0))
        round_by_the_ramp = self.drive(height=ramp)
        self.assertGreater(round_by_the_ramp.line[:, 0].max(), 20.0)
        self.assertLess(round_by_the_ramp.steep, 2.0)                                      # but for the ramp's own edge

    def test_the_car_needs_room_on_a_steep_side_as_much_as_in_the_wood(self):
        side = lambda x, z: np.clip(z - 50.0, 0.0, 20.0) * 0.8
        row = lambda gap: [(x, 60.0) for x in np.concatenate([np.arange(-44.0, 10.1, 2.0), np.arange(10.0 + gap, 46.0, 2.0)])]
        self.assertIsNone(self.drive(row(2.9), height=side))
        found = self.drive(row(4.0), height=side)
        self.assertGreaterEqual(found.trunk, forest.CAR_CLEAR_M)
        self.assertGreater(found.steep, 15.0)

    def test_deep_water_and_walls_are_gone_round_and_shallow_water_through(self):
        burn = lambda depth: lambda x, z: np.where((np.abs(z - 60.0) < 3.0) & (x < 20.0), depth, -1.0)
        self.assertAlmostEqual(G.length(self.drive(water=burn(0.18)).line), 120.0, delta=0.5)
        self.assertGreater(self.drive(water=burn(0.6)).line[:, 0].max(), 19.0)
        self.assertIsNone(self.drive(closed=lambda x, z: np.abs(z - 60.0) < 2.0))

    def test_a_gap_the_car_cannot_steer_through_is_no_way_and_another_one_is_taken(self):
        chicane = lambda left: [(x, 50.0) for x in np.arange(left, 5.1, 1.5)] + [(x, 53.6) for x in np.arange(-6.0, 46.0, 1.5)]
        self.assertIsNone(self.drive(chicane(-44.0)))
        found = self.drive(chicane(-18.0))                                                 # or round its far end
        self.assertLess(found.line[:, 0].min(), -18.0)
        self.assertLessEqual(found.turn, 58.0)
        self.assertGreaterEqual(found.trunk, forest.CAR_CLEAR_M)

    def test_the_gentlest_side_is_taken_even_if_it_is_longer_and_steep_itself(self):
        side = lambda x, z: 12.0 * np.where(x > 20.0, np.clip((z - 40.0) / 17.0, 0.0, 1.0), np.clip((z - 50.0) / 8.0, 0.0, 1.0))
        found = self.drive(height=side)                                                        # 71% beyond x = 20, 150% before it
        self.assertGreater(found.line[:, 0].max(), 20.0)
        self.assertLess(found.climb, 75.0)

    def test_a_hollow_is_left_by_its_easiest_side(self):
        def height(x, z):                                          # 12 m deep, its sides at 80%, but 40% to the east
            off_east = np.degrees(np.abs(np.arctan2(z, x)))
            return 12.0 * np.clip((np.hypot(x, z) - 15.0) / np.interp(off_east, [40.0, 80.0], [30.0, 15.0]), 0.0, 1.0)
        found = self.drive(height=height)
        self.assertGreater(found.line[:, 0].max(), 12.0)
        self.assertLess(found.tilt, 50.0)                                                  # not up the 80% it began beside
        self.assertLessEqual(found.turn, 58.0)

    def test_a_climb_is_measured_along_the_line_and_not_across_its_bends(self):
        bend = np.array([[0.0, 0.0], [20.25, 0.0], [20.25, 20.0]])
        along = lambda x, z: np.where(z > 0.0, 20.25 + z, x) * 0.2                          # 20% all along the line
        facts = forest.car_facts(bend, lambda x, z: (along(x, z), 0.0 * x), G.Trees(np.zeros((0, 2)), np.zeros(0), np.zeros(0)))
        self.assertAlmostEqual(facts.climb, 20.0, delta=0.5)


class GroundsTests(unittest.TestCase):
    def test_crossing_a_path_is_not_following_it(self):
        path = np.column_stack([np.arange(0.0, 60.0, 2.0), np.zeros(30)])
        width = np.full(30, 6.0)
        on = np.zeros(30, bool)
        on[10:13] = True                                          # square across
        self.assertEqual(grounds.followed(path, on, width, 2.0), (0.0, 6.0))
        on[10:20] = True                                          # 20 m of a 6 m path
        self.assertEqual(grounds.followed(path, on, width, 2.0), (8.0, 20.0))

    START, END = np.array([12.0, 100.0]), np.array([188.0, 100.0])

    def lawn(self, *cuts, wide=5):
        """A lawn 5 squares (10 m) wide or `wide` across the middle of a layer, less some (columns, rows) of squares."""
        f = layer()
        mid = int(np.argmin(np.abs(f["N"][:, 0] - 100.0)))
        lawn = np.zeros((100, 100), bool)
        lawn[mid - wide // 2:mid - wide // 2 + wide, 7:93] = True
        for cols, rows in cuts:
            lawn[mid - wide // 2 + np.asarray(rows)[:, None], np.asarray(cols)] = False
        return f, lawn

    def lawn_way(self, *cuts, wide=5):
        return grounds.lawn_way(*self.lawn(*cuts, wide=wide), self.START, self.END)

    def reaches(self, found):
        return found is not None and max(math.dist(self.START, found.squares[0]), math.dist(self.END, found.squares[1])) < 6.0

    def test_a_lawn_three_squares_wide_is_wide_enough_and_two_are_a_narrowing_all_along(self):
        for wide, narrow in ((5, 0.0), (3, 0.0), (2, 170.0)):
            found = self.lawn_way(wide=wide)
            self.assertTrue(self.reaches(found))
            self.assertAlmostEqual(sum(m for _, m in found.narrow), narrow, delta=5.0)
            self.assertGreaterEqual(found.narrowest, 2.0 * wide if wide < 4 else 6.0)

    def test_a_narrowing_is_as_long_as_its_squares_and_a_longer_one_is_told(self):
        for squares in (1, 2, 3, 6):
            found = self.lawn_way((range(40, 40 + squares), (0, 1, 2)))             # two of the five left
            self.assertTrue(self.reaches(found))
            self.assertAlmostEqual(found.narrowest, 4.0, delta=0.1)
            [(_, long)] = found.narrow
            self.assertAlmostEqual(long, 2.0 * squares, delta=0.1)
        two = self.lawn_way((range(30, 32), (0, 1, 2)), (range(60, 61), (2, 3, 4)))
        self.assertEqual([round(m) for _, m in two.narrow], [4, 2])
        close = self.lawn_way((range(30, 32), (0, 1, 2)), (range(32, 34), (2, 3, 4)))     # one after the other, on either side
        self.assertEqual(len(close.narrow), 1)

    def test_a_path_a_thread_or_a_corner_breaks_the_lawn_and_a_connection_beside_a_path_does_not(self):
        self.assertFalse(self.reaches(self.lawn_way((range(50, 51), range(5)))))                    # a path right across
        self.assertFalse(self.reaches(self.lawn_way((range(50, 51), range(4)))))                    # one square left
        self.assertTrue(self.reaches(self.lawn_way((range(50, 51), range(3)))))                     # two left: 4 m for 2 m
        f, lawn = self.lawn((range(50, 93), (0, 1, 2, 3, 4)))
        mid = int(np.argmin(np.abs(f["N"][:, 0] - 100.0)))
        lawn[mid + 3:mid + 8, 50:93] = True                                                      # meets it only at a corner
        self.assertFalse(self.reaches(grounds.lawn_way(f, lawn, self.START, self.END)))
        self.assertIsNone(grounds.lawn_way(f, np.zeros_like(lawn), self.START, self.END))

    def test_another_way_round_is_found_when_the_first_narrows_for_too_long(self):
        f, lawn = self.lawn((range(40, 45), (0, 1, 2)))                                         # 10 m of 4 m lawn on the short way
        mid = int(np.argmin(np.abs(f["N"][:, 0] - 100.0)))
        for rows, cols in ((slice(mid - 20, mid + 1), slice(20, 24)), (slice(mid - 20, mid + 1), slice(60, 64)),
                           (slice(mid - 20, mid - 16), slice(20, 64))):
            lawn[rows, cols] = True                                                              # and a longer way, wide all along
        self.assertEqual(grounds.lawn_way(f, lawn, self.START, self.END).narrow, [])

    def test_a_narrow_place_round_a_bend_counts_all_of_it(self):
        f = layer()
        lawn = np.zeros((100, 100), bool)
        lawn[40:50, 10:40] = lawn[60:70, 50:90] = True              # two broad lawns
        lawn[44:46, 40:46] = lawn[44:66, 44:46] = lawn[64:66, 46:50] = True       # joined by 4 m of lawn: 12 m, 40 m down, 8 m
        at = lambda i, j: (f["E"][i, j], f["N"][i, j])
        found = grounds.lawn_way(f, lawn, at(45, 12), at(65, 88))
        [(_, long)] = found.narrow
        self.assertAlmostEqual(long, 10.0 + 40.0 + 10.0, delta=5.0)
        self.assertAlmostEqual(found.narrowest, 4.0, delta=0.1)

    def test_a_slanting_lawn_is_as_wide_as_it_is_straight_across(self):
        f = layer()
        for width, narrow in ((9.0, False), (5.0, True)):
            found = grounds.lawn_way(f, draw(f, [(30.0, 30.0), (170.0, 150.0)], width=width / 2), (30.0, 30.0), (170.0, 150.0), 2.0)
            self.assertEqual(sum(m for _, m in found.narrow) > 20.0, narrow, (width, found.narrow))

    def test_the_paving_must_meet_the_lawn_at_an_edge_with_nothing_else_between(self):
        f, lawn = self.lawn()
        paving = np.zeros_like(lawn)
        i, j = np.argwhere(lawn)[0]
        square = (f["E"][i, j], f["N"][i, j])
        paving[i - 1, j - 1] = True
        self.assertFalse(grounds.touches(f, square, paving))
        paving[i, j - 1] = True
        self.assertTrue(grounds.touches(f, square, paving))
        foot = (f["E"][i, j - 3], f["N"][i, j - 3])
        self.assertEqual(grounds.other_ground(f, foot, square, paving | lawn), 2)

    def test_climbs_add_up_and_the_biggest_runs_from_a_low_to_a_later_high(self):
        self.assertEqual(grounds.climbs(np.array([5.0, 3.0, 4.0, 3.5, 6.0, 0.0])), (3.5, 3.0))

    def test_a_bed_fits_only_beside_the_way_between_the_doors(self):
        along, across = grounds.bed_fits(9.67, 5.40, (4.07, 5.59))
        self.assertAlmostEqual(along, 2.05)
        self.assertAlmostEqual(across, 1.94)
        self.assertLess(grounds.bed_fits(6.0, 5.40, (2.0, 3.5))[1], 0.0)
        self.assertLess(grounds.bed_fits(9.67, 3.0, (4.07, 5.59))[0], 0.0)

    def test_window_glass_split_by_its_bars_is_one_opening(self):
        self.assertEqual(grounds.spans([(3.0, 4.0), (0.0, 1.0), (0.5, 2.0)]), [[0.0, 2.0], [3.0, 4.0]])

    def test_pupils_at_a_window_keep_their_heads_and_bodies_clear_of_the_wall_and_each_other(self):
        deep, none, lean = grounds.REVEAL_M[-1], 0.0, grounds.LEAN_M
        self.assertEqual([len(grounds.placed(1.22, p, deep, none)) for p in (0.40, 0.45)], [3, 2])    # whole bodies in it
        self.assertEqual([len(grounds.placed(1.22, p, deep, lean)) for p in (0.40, 0.45)], [3, 3])    # behind the wall
        self.assertEqual(len(grounds.placed(1.22, 0.45, deep + 0.05, lean)), 2)                       # too deep to lean past
        self.assertEqual(len(grounds.placed(0.98, 0.45, deep, lean)), 2)                              # heads meet the edges
        self.assertEqual(grounds.placed(0.10, 0.40, none, lean), [])
        at = grounds.placed(1.22, 0.45, deep, lean)
        self.assertGreaterEqual(min(np.diff(at)), 0.45 - 1e-3)
        self.assertGreaterEqual(at[0], grounds.HEAD_M[0] / 2 - 1e-3)

    @staticmethod
    def wall(x, z0, z1, y0=-1.0, y1=5.0):
        a, b, c, d = [x, y0, z0], [x, y0, z1], [x, y1, z1], [x, y1, z0]
        return np.array([[a, b, c], [a, c, d]], float)

    def test_a_branch_reaches_a_knot_only_past_open_air_and_open_ground(self):
        from assets_testing import segment_hits
        knot, outward = np.array([0.0, 0.4, 0.0]), np.array([1.0, 0.0, 0.0])
        flat = lambda x, z: np.zeros(len(x))
        far = self.wall(50.0, -1.0, 1.0)
        clear, tried = grounds.clear_stances(far, knot, outward, flat, segment_hits)
        self.assertEqual(clear, tried)
        self.assertEqual(grounds.clear_stances(self.wall(0.2, -9.0, 9.0), knot, outward, flat, segment_hits)[0], 0)
        partly, _ = grounds.clear_stances(self.wall(0.2, 0.0, 9.0), knot, outward, flat, segment_hits)
        self.assertTrue(0 < partly < tried)
        overhead = self.wall(0.2, -9.0, 9.0, 2.2, 5.0)
        self.assertEqual(grounds.clear_stances(overhead, knot, outward, flat, segment_hits)[0], tried)
        behind = self.wall(3.2, -9.0, 9.0)                        # nothing before the hand, but no room for the body
        self.assertLess(grounds.clear_stances(behind, knot, outward, flat, segment_hits)[0], tried)
        bank = lambda x, z: 2.0 * ((np.hypot(x, z) > 0.8) & (np.hypot(x, z) < 1.6))
        self.assertEqual(grounds.clear_stances(far, knot, outward, bank, segment_hits)[0], 0)

    def test_a_towers_top_is_the_highest_point_within_its_own_radius(self):
        points = np.array([[0.0, 30.0, 0.0], [2.0, 35.0, 0.0], [6.0, 90.0, 0.0], [20.0, 40.0, 0.0]])
        self.assertEqual(grounds.tower_tops(points, [(0, 0, 3), (20, 0, 3), (50, 0, 3)]), [35.0, 40.0, None])

    def test_the_rest_of_the_castle_is_everything_well_outside_the_named_towers(self):
        points = np.array([[0.0, 60.0, 0.0], [4.0, 58.0, 0.0], [30.0, 45.0, 0.0], [31.0, 44.0, 0.0]])
        self.assertEqual(grounds.highest_apart(points, [(0, 0, 3)], 2.0)[1], 45.0)
        self.assertEqual(grounds.highest_apart(points, [(0, 0, 1)], 2.0)[1], 58.0)

    def test_separate_things_are_told_apart_in_plan(self):
        pts = np.concatenate([np.random.default_rng(0).uniform(0, 1, (400, 2)) + [x, 0] for x in (0.0, 5.0)])
        self.assertEqual(len(np.unique(G.clusters(pts))), 2)
        self.assertEqual(len(set(G.clusters(pts)[:400])), 1)


class LakeAndSkylineTests(unittest.TestCase):
    s = np.arange(0.0, 40.0, 0.5)

    def ways(self, *profiles, stony=None):
        depth = np.array([np.interp(self.s, *p) for p in profiles])
        return grounds.ways_in(self.s, depth, np.ones(depth.shape, bool) if stony is None else stony)

    def test_a_gentle_bed_is_waded_and_a_ledge_a_bar_or_a_pond_is_not(self):
        beach = ([0, 1, 21], [0, 0, 2.0])                         # 10%: knee at 5.5 m, waist at 11 m
        ledge = ([0, 1, 1.5, 30], [0, 0, 2.0, 3.0])
        bar = ([0, 1, 7, 12, 30], [0, 0, 0.6, 0.1, 3.0])
        pond = ([0, 1, 21, 40], [0, 0, 1.2, 1.2])
        wade, shelf = self.ways(beach, ledge, bar, pond)
        self.assertAlmostEqual(wade[0], 10.0, delta=0.6)
        self.assertAlmostEqual(shelf[0], 5.5, delta=0.1)
        self.assertEqual(np.isnan(wade).tolist(), [False, True, True, True])

    def test_a_shelf_must_be_stony_all_the_way_from_knee_to_waist(self):
        stony = np.ones((1, len(self.s)), bool)
        stony[0, 16] = False                                      # 8 m out, between knee and waist
        wade, shelf = self.ways(([0, 1, 21], [0, 0, 2.0]), stony=stony)
        self.assertTrue(np.isfinite(wade[0]) and np.isnan(shelf[0]))

    def test_a_swim_out_deepens_all_the_way_from_the_bank(self):
        profiles = [([0, 1, 31], [0, 0, 4.0]),                                 # shelving: 3 m deep 22.5 m out
                    ([0, 1, 10, 14, 31], [0, 0, 1.5, 1.0, 4.0]),               # over a bar
                    ([0, 1, 31], [0, 0, 2.8]),                                 # never deep enough
                    ([0, 12, 31], [0, 0, 4.0]),                                # no bank here: the water starts 12 m off
                    ([0, 1, 10, 10.5, 12, 12.5, 31], [0, 0, 1.5, 0, 0, 1.5, 4.0])]     # a dry spit between
        out = grounds.swims_out(self.s, np.array([np.interp(self.s, *p) for p in profiles]))
        self.assertAlmostEqual(out[0], 22.5, delta=0.6)
        self.assertEqual(np.isnan(out).tolist(), [False, True, True, True, True])

    def test_every_part_of_a_hull_is_sampled_and_a_dip_on_the_way_in_is_told(self):
        tri = np.array([[[0.0, 0.0, 0.0], [6.0, -3.0, 0.0], [0.0, 0.0, 4.0]]])
        pts = grounds.surface_points(tri)
        self.assertEqual(pts[:, 1].min(), -3.0)
        nearest = np.sort(np.linalg.norm(pts[:, None] - pts[None], axis=2), axis=1)[:, 1]
        self.assertLessEqual(nearest.max(), grounds.HULL_STEP_M)
        self.assertEqual(grounds.deepens_again(np.array([6.0, 5.0, 3.0, 3.6, 1.0, 0.0])), 0.6000000000000001)
        self.assertEqual(grounds.deepens_again(np.array([6.0, 5.0, 0.0])), 0.0)

    def test_shore_depths_run_square_out_from_the_bank(self):
        f = layer()
        f["water"] = np.where(f["E"] > 100.0, 0.1 * (f["E"] - 100.0), -1.0)
        f["ground"] = -f["water"]
        world = mock.Mock()
        world.data.return_value = {"meta": {"lake": 0.0}}
        with mock.patch.object(G, "_local", return_value=f):
            places, s, depth, _ = G.shore_depths(world)
        middle = np.abs(places[:, 1] - 100.0) < 40.0
        self.assertTrue(middle.any())
        at_20 = depth[middle][:, int(np.argmin(np.abs(s - 20.0)))]
        np.testing.assert_allclose(at_20, 1.9, atol=0.15)

    def test_a_ridge_hides_what_lies_beyond_it_on_its_own_bearings_only(self):
        ridge = lambda x, z: np.where((np.abs(z - 3000.0) < 100.0) & (np.abs(x) < 1000.0), 150.0, 0.0)
        up = G.skyline(ridge, (0.0, 50.0, 0.0), [0.0, 90.0, 180.0], np.arange(2000.0, 9000.0, 50.0))
        self.assertAlmostEqual(up[0], math.degrees(math.atan2(100.0, 2900.0)), delta=0.05)
        self.assertTrue((up[1:] < 0.0).all())


    def test_the_bearings_ahead_go_the_short_way_round(self):
        self.assertEqual(grounds.bearings_between(20.0, 23.5).tolist(), [20, 21, 22, 23, 24])
        self.assertEqual(grounds.bearings_between(1.0, 358.0).tolist(), [358, 359, 0, 1])


class ConditionTests(unittest.TestCase):
    """The record that each condition was fixed before anything was measured against it."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "conditions.json")
        self.policies = {"a-v1": {"row": "a", "conditions": [{"metric": "x", "maximum_m": 5.0}], "uncertainty_m": 1.0,
                                  "coverage": E.SUFFICIENT}}
        patch = mock.patch.object(E, "MEASUREMENTS", self.policies)
        patch.start()
        self.addCleanup(patch.stop)

    def test_nothing_is_measured_against_a_condition_that_was_not_fixed(self):
        with self.assertRaises(ValueError):
            M.require_fixed("a-v1", self.path)
        M.fix_conditions(path=self.path)
        M.require_fixed("a-v1", self.path)
        self.policies["a-v1"]["conditions"][0]["maximum_m"] = 6.0
        with self.assertRaises(ValueError):
            M.require_fixed("a-v1", self.path)

    def test_a_changed_condition_needs_a_reason_and_keeps_the_earlier_one(self):
        first = copy.deepcopy(M.fix_conditions(path=self.path)["procedures"]["a-v1"])
        self.assertEqual(M.fix_conditions(path=self.path)["procedures"]["a-v1"], first)
        self.policies["a-v1"]["conditions"][0]["maximum_m"] = 6.0
        with self.assertRaises(ValueError):
            M.fix_conditions(path=self.path)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["procedures"]["a-v1"], first)
        entry = M.fix_conditions([("a-v1", "the ruling changed")], self.path)["procedures"]["a-v1"]
        self.assertEqual(entry["earlier"], [dict(first, replaced_because="the ruling changed")])

    def test_every_published_condition_is_on_record_and_says_where_its_numbers_come_from(self):
        mock.patch.stopall()
        known = json.loads(M.CONDITIONS.read_text(encoding="utf-8"))["procedures"]
        self.assertEqual(set(known), set(E.MEASUREMENTS))
        for procedure, policy in E.MEASUREMENTS.items():
            with self.subTest(procedure):
                self.assertEqual(known[procedure]["condition_key"], E.condition_key(policy))
                self.assertTrue(policy.get("basis") or known[procedure].get("note"))
                for c in policy["conditions"]:
                    in_metres = c.keys() & {"minimum_m", "maximum_m"}
                    self.assertEqual(bool(in_metres), c["metric"] not in policy.get("units", {}))
                    self.assertTrue(in_metres or "uncertainty" in c)

    def test_every_policy_has_its_procedure(self):
        mock.patch.stopall()
        self.assertEqual(set(M.PROCEDURES), set(E.MEASUREMENTS))

    def test_a_procedures_details_cannot_overwrite_the_record(self):
        mock.patch.stopall()
        with mock.patch.dict(M.PROCEDURES, {E.GOALS_MEASUREMENT: lambda world: ({}, {"row": "another"})}), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "overwrite the record's own row"):
            M.measure([E.GOALS_MEASUREMENT])

    def test_numpys_numbers_are_recorded_as_plain_ones(self):
        got = M.plain({"a": np.float32(0.5), "b": [np.int64(3), np.bool_(True)], "c": (1.5, None)})
        self.assertEqual(got, {"a": 0.5, "b": [3, True], "c": [1.5, None]})
        self.assertEqual([type(v) for v in (got["a"], *got["b"])], [float, int, bool])

    def test_a_run_on_the_page_gives_current_records_and_refuses_an_unknown_procedure(self):
        mock.patch.stopall()
        wanted = (E.GOALS_MEASUREMENT, E.FOREST_FORK_MEASUREMENT, E.INN_ROUTE_MEASUREMENT)
        with contextlib.redirect_stdout(io.StringIO()):
            records = M.measure(wanted)["rows"]
            with self.assertRaises(ValueError):
                M.measure(["no-such-v1"])
            shared = M.measure(wanted, jobs=2)["rows"]
        self.assertEqual({k: v["observed"] for k, v in shared.items()}, {k: v["observed"] for k, v in records.items()})
        self.assertEqual(list(shared), list(records))
        rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
        self.assertEqual({r["procedure"] for r in records.values()}, set(wanted))
        for rid, record in records.items():
            stored = json.loads(json.dumps(record))           # as measurements.json and the scorecard keep it
            state = E.measurement_state(rows[rid], stored, page_tag(), E.measurement_inputs(ROOT))
            self.assertNotEqual(state["reason"], E.STALE)


if __name__ == "__main__":
    unittest.main()
