"""Tests for the named parts of the scene (tools/canon_parts.py), the lines of sight between them (canon_sight.py) and the
measurements that use both.

    .venv\\Scripts\\python.exe -X utf8 -m unittest tools.test_canon_parts
"""

import copy
import datetime
import json
import math
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import assets_testing as world  # noqa: E402

from tools import canon  # noqa: E402
from tools import canon_evidence as E  # noqa: E402
from tools import canon_ground as G  # noqa: E402
from tools import canon_measure_parts as parts  # noqa: E402
from tools import canon_measure_views as views  # noqa: E402
from tools import canon_parts as P  # noqa: E402
from tools import canon_sight as S  # noqa: E402

UTC = datetime.timezone.utc


def quad(a, b, c, d):
    a, b, c, d = (np.array(v, float) for v in (a, b, c, d))
    return np.array([[a, b, c], [a, c, d]])


def wall(east, north0, north1, y0, y1):
    """A wall across the way east, facing west."""
    return quad((east, y0, north0), (east, y0, north1), (east, y1, north1), (east, y1, north0))


class Flat:
    """A scene of given solids on ground given by a function of (east, north)."""

    def __init__(self, solids=(), ground=lambda x, z: np.zeros(np.shape(x))):
        self.solids = {f"s{k}": t for k, t in enumerate(solids)}
        self.ground = ground

    def page_ground(self):
        return lambda x, z: (
            self.ground(np.asarray(x, float), np.asarray(z, float)),
            np.full(np.shape(x), -5.0),
            np.ones(np.shape(x)),
        )

    def payload(self):
        return {"chunks": [{"asset": a} for a in self.solids]}

    def payload_part(self, asset):
        return self.solids[asset], None, None


def no_trees(*_):
    return S.Rounds(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0))


def one_tree(at, radius, top):
    return lambda *_: S.Rounds(np.array([at], float), np.array([radius]), np.array([-0.5]), np.array([top]))


class SightTests(unittest.TestCase):
    def look(self, scene, eye, target, grove=no_trees, **kw):
        with mock.patch.object(S, "trees_about", grove):
            return int(S.sight(scene, eye, target, **kw)[0])

    def test_a_line_is_stopped_by_a_wall_and_passes_over_or_beside_it(self):
        scene = Flat([wall(50.0, -5.0, 5.0, 0.0, 10.0)])
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0)), S.BLOCKED)
        self.assertEqual(self.look(scene, (0, 12, 0), (100, 12, 0)), S.CLEAR)
        self.assertEqual(self.look(scene, (0, 2, 7), (100, 2, 7)), S.CLEAR)
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0), through=("s0",)), S.CLEAR)
        self.assertEqual(self.look(scene, (0, 2, 0), (50, 2, 0)), S.CLEAR)  # the wall's own face is reached

    def test_a_tree_leaves_a_line_unsure_only_where_the_line_meets_its_round(self):
        scene = Flat()
        tree = one_tree((50, 0), 4.0, 15.0)
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0), tree), S.UNSURE)
        self.assertEqual(self.look(scene, (0, 16, 0), (100, 16, 0), tree), S.CLEAR)
        self.assertEqual(self.look(scene, (0, 2, 4.5), (100, 2, 4.5), tree), S.CLEAR)
        self.assertEqual(self.look(scene, (0, 2, 0), (45, 2, 0), tree), S.CLEAR)  # it stands beyond the target
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0), tree, trees=False), S.CLEAR)

    def test_a_wall_behind_a_tree_still_stops_the_line(self):
        scene = Flat([wall(60.0, -5.0, 5.0, 0.0, 10.0)])
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0), one_tree((50, 0), 4.0, 15.0)), S.BLOCKED)

    def test_a_ridge_stops_a_line_and_a_line_that_grazes_it_is_unsure(self):
        scene = Flat(ground=lambda x, z: np.where(np.abs(x - 50.0) < 5.0, 3.0, 0.0))
        self.assertEqual(self.look(scene, (0, 2, 0), (100, 2, 0)), S.BLOCKED)
        self.assertEqual(self.look(scene, (0, 3.1, 0), (100, 3.1, 0)), S.UNSURE)
        self.assertEqual(self.look(scene, (0, 3.5, 0), (100, 3.5, 0)), S.CLEAR)

    def test_a_window_does_not_see_behind_its_own_wall(self):
        with mock.patch.object(S, "trees_about", no_trees):
            out = S.between(Flat(), [(0, 5, 0)], [(30, 5, 0), (-30, 5, 0)], [(1.0, 0.0)])
        self.assertEqual(out.tolist(), [[S.CLEAR, S.BLOCKED]])

    def test_sky_shows_over_hills_only_and_not_through_trees_on_them(self):
        hill = lambda high: Flat(ground=lambda x, z: np.where(x > 4000.0, high, 0.0))  # noqa: E731
        with mock.patch.object(S, "trees_about", no_trees):
            sky = lambda high, up: int(S.to_sky(hill(high), (0, 2, 0), 90.0, up)[0])  # noqa: E731
            over = math.degrees(math.atan2(400.0, 4000.0))
            self.assertEqual(sky(400.0, over + 1.0), S.CLEAR)
            self.assertEqual(sky(400.0, over + 0.15), S.UNSURE)  # trees on the hill may reach it
            self.assertEqual(sky(400.0, over - 1.0), S.BLOCKED)

    def test_solids_agree_with_the_asset_tests_own_line_test(self):
        rng = np.random.default_rng(5)
        tris = rng.uniform(-40, 40, (300, 1, 3)) + rng.uniform(-6, 6, (300, 3, 3))
        a, b = rng.uniform(-60, 60, (2, 400, 3))
        b[:20, 0] = a[:20, 0]  # due north
        v = b - a
        far = np.linalg.norm(v, axis=1)
        expected = np.array(
            [world.segment_hits(a[k : k + 1], v[k : k + 1] / far[k], far[k], tris)[0] for k in range(len(a))]
        )
        solid = S.Solid(tris)
        self.assertEqual([solid.crossed(p, q) for p, q in zip(a, b)], expected.tolist())
        self.assertTrue(50 < expected.sum() < 350)

    def test_a_line_meets_the_nearer_of_two_walls_first(self):
        solid = S.Solid(np.concatenate([wall(60.0, -5, 5, 0, 10), wall(25.0, -5, 5, 0, 10)]))
        self.assertAlmostEqual(solid.first(np.array([0, 2, 0.0]), np.array([100, 2, 0.0])), 0.25)
        self.assertEqual(solid.first(np.array([0, 12, 0.0]), np.array([100, 12, 0.0])), math.inf)

    def test_the_sun_stands_where_astropy_puts_it(self):
        site = world.data()["meta"]["extras"]["castle_ll"]  # astropy 7, get_sun to AltAz without air, at this site
        for when, az, up in (
            (datetime.datetime(1998, 5, 2, 5, 20), 69.830, 5.434),
            (datetime.datetime(1997, 6, 3, 21, 0), 315.223, -0.002),
            (datetime.datetime(1996, 6, 18, 3, 40), 44.388, 0.934),
            (datetime.datetime(1995, 10, 5, 10, 55), 159.428, 26.047),
        ):
            got = S.sun(*site, when.replace(tzinfo=UTC))
            self.assertAlmostEqual(got[0], az, delta=0.02)
            self.assertAlmostEqual(got[1], up, delta=0.02)
        self.assertAlmostEqual(S.refracted(-0.567), 0.0, delta=0.02)  # the air lifts the sun by 34' at the horizon

    def test_a_far_hill_sinks_with_the_earths_curve(self):
        scene = Flat(ground=lambda x, z: np.where((x > 19900.0) & (x < 20100.0), 1000.0, -200.0))
        found = S.horizon(scene, np.array([0.0, 0.0, 0.0]), 90.0)
        self.assertAlmostEqual(found.distance, 19950.0, delta=50.0)
        self.assertAlmostEqual(
            found.angle, math.degrees(math.atan2(1000.0 - 19950.0**2 / (2 * 6371008.8), 19950.0)), delta=0.01
        )


class PieceTests(unittest.TestCase):
    def test_a_piece_has_its_facing_and_size(self):
        p = P.piece(quad((0, 5, 0), (0, 5, 2), (0, 9, 2), (0, 9, 0)))
        self.assertAlmostEqual(abs(p.out[0]), 1.0)
        self.assertAlmostEqual(p.width, 2.0)
        self.assertAlmostEqual(p.height, 4.0)
        self.assertEqual(p.sill, 5.0)
        self.assertFalse(P.piece(quad((0, 5, 0), (0, 5, 2), (3, 5, 2), (3, 5, 0))).out.any())  # a floor faces no way

    def test_triangles_that_share_a_corner_are_one_piece(self):
        a, b = quad((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), quad((0, 0, 3), (0, 0, 4), (0, 1, 4), (0, 1, 3))
        label = P.welded(np.concatenate([a, b]))
        self.assertEqual(label[0], label[1])
        self.assertEqual(label[2], label[3])
        self.assertNotEqual(label[0], label[2])

    def test_the_top_storeys_leave_out_the_ones_below(self):
        some = [
            P.Piece(np.zeros(3), np.zeros(2), 1.0, 2.0, np.array([0, y, 0.0]), np.array([1, y + 2, 1.0]))
            for y in (1.0, 5.0, 9.0, 13.0)
        ]
        self.assertEqual([p.sill for p in P.top_storeys(some, 1)], [13.0])
        self.assertEqual([p.sill for p in P.top_storeys(some, 2)], [9.0, 13.0])

    def test_a_missing_part_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no gargoyle"):
            P.found("gargoyle", [])


def variant(name, conifer, share, crown, height, wide=1.0):
    h = wide / 2  # a square trunk up its axis
    sides = [
        quad((x0, -0.5, z0), (x1, -0.5, z1), (x1, height, z1), (x0, height, z0))
        for x0, z0, x1, z1 in ((-h, -h, h, -h), (h, -h, h, h), (h, h, -h, h), (-h, h, -h, -h))
    ]
    pos = np.concatenate(sides).reshape(-1, 3)
    return {
        "species": name,
        "conifer": conifer,
        "share": share,
        "crown_r": crown,
        "height": height,
        "levels": [{"pos": pos, "attr": np.zeros((len(pos), 2), int), "idx": np.arange(len(pos)).reshape(-1, 3)}],
    }


class SpeciesTests(unittest.TestCase):
    KIT = {
        "variants": [
            variant("pine", True, 0.7, 4.0, 17.0),
            variant("yew", True, 0.3, 3.0, 13.0),
            variant("oak", False, 0.5, 9.0, 18.0, 1.2),
            variant("birch", False, 0.5, 3.0, 15.0),
        ]
    }

    def test_a_trees_number_is_the_pages(self):
        for x, z, n in (
            (10.5, -20.25, 0.3175588122103363),
            (-333.3, 1200.7, 0.9935437948442996),
        ):  # template_c.html treeHash
            self.assertAlmostEqual(float(P.tree_number([x], [z])[0][0]), n, places=12)

    def test_a_number_that_rounding_could_change_is_unsure(self):
        self.assertTrue(P.tree_number([0.5 / 64], [5.0])[1][0])
        self.assertFalse(P.tree_number([0.25 / 64], [5.0])[1][0])

    def test_a_tree_gets_a_drawing_of_its_own_class_and_shape(self):
        at = np.array([[1.0, 1.0], [2.0, 5.0], [9.0, 3.0]])
        trees = G.Trees(at, np.array([18.0, 15.0, 14.0]), np.array([9.0, 3.0, 3.2]), np.array([False, False, True]))
        kinds = P.species(self.KIT, trees)
        self.assertEqual(kinds[:2].tolist(), ["oak", "birch"])
        self.assertIn(kinds[2], ("pine", "yew"))

    def test_a_trunks_width_is_scaled_with_its_crown(self):
        trees = G.Trees(np.array([[1.0, 1.0]]), np.array([18.0]), np.array([4.5]), np.array([False]))
        with mock.patch.object(P, "variants", lambda *_: np.array([2])):
            self.assertAlmostEqual(float(P.trunk_widths(self.KIT, trees)[0]), 0.6, places=6)  # 1.2 m at half its spread

    def test_a_trunk_is_its_widest_stem_with_those_grown_into_it_and_no_bough(self):
        square = lambda x, wide: (
            variant("x", True, 1.0, 1.0, 4.0, wide)["levels"][0]["pos"].reshape(-1, 3, 3) + [x, 0.0, 0.0]
        )  # noqa: E731
        across = np.array([[1.0, 0.0], [0.0, 1.0]])
        trunk, bough, grown = square(0.1, 0.8), square(1.5, 0.05), square(-0.4, 0.4)
        self.assertAlmostEqual(P._width_at(trunk, 1.3, across), 0.8)
        self.assertAlmostEqual(
            P._width_at(np.concatenate([bough - [1.5, 0, 0] + [0.9, 0, 0], trunk]), 1.3, across), 0.8
        )  # a bough nearer or not
        self.assertAlmostEqual(
            P._width_at(np.concatenate([trunk, grown]), 1.3, np.array([[1.0, 0.0]])), 1.1
        )  # two grown together
        self.assertEqual(P._width_at(trunk, 9.0, across), 0.0)


class NamedPartTests(unittest.TestCase):
    """The names on the current page."""

    def test_every_part_is_found_and_every_row_it_serves_exists(self):
        rows = {r["id"] for r in canon.load(canon.CANON)["rows"]}
        inventory = set(canon.load(canon.CANON)["inventory"])
        for part in P.PARTS.values():
            with self.subTest(part.id):
                self.assertTrue(part.find(world))
                self.assertLessEqual(set(part.rows), rows)
                self.assertIn(part.id.rsplit("/", 1)[0], inventory)
        self.assertLessEqual({r for a in P.ABSENT for r in a.rows}, rows)

    def test_a_towers_windows_are_in_its_own_round_and_no_other_part(self):
        seen = {}
        for name in (*P.TOWERS, "heads-tower"):
            _, at, r = P.tower_circle(world, name)
            for p in P.in_tower(world, name):
                self.assertGreater(p.out @ (p.plan - at) / math.dist(p.plan, at), 0.0, name)  # they look outwards
                self.assertLess(math.dist(p.plan, at), r)
                self.assertIsNone(seen.setdefault(id(p), name) if id(p) in seen else None)
                seen[id(p)] = name
        for name in P.WINGS:
            for p in P.in_wing(world, name):
                self.assertNotIn(id(p), seen, name)

    def test_the_great_halls_windows_are_the_tall_ones(self):
        import mesh_castle

        tall = mesh_castle.WINDOWS["great_hall"].height
        self.assertTrue(all(abs(p.height - tall) < 0.1 for p in P.in_wing(world, "great-hall")))

    def test_the_steps_go_down_from_the_main_doors(self):
        [door], steps = P.main_doors(world), P.treads(world)
        out = [float((p.plan - door.plan) @ door.out) for p in steps]
        self.assertEqual(out, sorted(out))
        self.assertAlmostEqual(steps[0].hi[1], door.sill, delta=0.05)
        self.assertGreater(steps[0].hi[1] - steps[-1].hi[1], 0.9)

    def test_a_roof_lies_under_its_parapet_and_over_its_towers_windows(self):
        for name in P.TOWERS:
            if name != "north-tower":
                d = P.deck(world, name)
                self.assertTrue(d.floor < d.rim < d.top < d.floor + 2.5, (name, d))
                self.assertGreater(d.floor, max(p.sill for p in P.in_tower(world, name)))
        with self.assertRaises(ValueError):
            P.deck(world, "north-tower")  # it has a dome

    def test_the_train_is_in_order_and_its_front_coach_is_nearest_the_locomotive(self):
        kinds = [k for k, _ in P.vehicles(world)]
        self.assertEqual(kinds, ["van"] + ["coach"] * 9 + ["van", "tender", "engine"])
        [engine], [front] = (
            P.PARTS["transport/engine-tender/engine"].find(world),
            P.PARTS["transport/coach/front"].find(world),
        )
        coaches = P.PARTS["transport/coach/all"].find(world)
        self.assertEqual(min(math.dist(p.plan, engine.plan) for p in coaches), math.dist(front.plan, engine.plan))

    def test_every_tour_caption_has_bounds_round_what_the_inventory_puts_there(self):
        from tools.inspection.inventory import FOREST_PLACES, TOUR_SUBJECTS

        self.assertEqual(set(P.CAPTIONS), set(TOUR_SUBJECTS) | set(FOREST_PLACES))
        places = {p["name"]: p["p"] for p in world.data()["meta"]["extras"]["poi"]}
        for caption in P.CAPTIONS:
            with self.subTest(caption):
                lo, hi = P.bounds(world, caption)
                self.assertTrue((hi >= lo).all())
                if caption in places and caption != "Durmstrang ship":  # its mark stands beside it
                    at = np.array(places[caption], float)
                    self.assertTrue((at >= lo[[0, 2]] - 60.0).all() and (at <= hi[[0, 2]] + 60.0).all(), (at, lo, hi))


class MeasureTests(unittest.TestCase):
    def test_a_person_is_seen_only_from_the_chest_up(self):
        self.assertEqual(
            views.whole(np.array([[1, 1, 1, 1], [1, 1, 0, 1], [1, -1, 1, 0]])).tolist(), [S.CLEAR, S.UNSURE, S.BLOCKED]
        )

    def test_trees_leave_a_share_open_only_if_they_could_make_it_enough(self):
        self.assertIsNotNone(views.hidden_by_trees(20.0, 60.0, 50.0))
        self.assertIsNone(views.hidden_by_trees(20.0, 40.0, 50.0))
        self.assertIsNone(views.hidden_by_trees(70.0, 80.0, 50.0))

    def test_windows_make_a_row_only_on_one_wall_and_storey_and_close_together(self):
        def at(n, y, out=(1.0, 0.0), e=0.0):
            return P.Piece(
                np.array([e, y + 1, n]), np.array(out), 1.0, 2.0, np.array([e, y, n - 0.5]), np.array([e, y + 2, n + 0.5])
            )

        row = [at(0.0, 9.0), at(4.0, 9.0), at(8.0, 9.0)]
        others = [at(20.0, 9.0), at(4.0, 13.0), at(0.0, 9.0, (-1.0, 0.0)), at(12.0, 9.0, e=5.0)]
        self.assertEqual([len(r) for r in views.rows_of_windows(row + others)], [3])

    def test_a_street_is_in_view_only_as_far_as_the_first_break(self):
        self.assertEqual(views.first_run([True] * 5 + [False] + [True] * 9), 5)
        self.assertEqual(views.first_run([False, True, True, False]), 3)
        self.assertEqual(views.first_run([False] * 4 + [True] * 9), 0)

    def test_a_poster_must_fit_on_one_clear_block_of_glass(self):
        glass = np.ones((40, 40), bool)
        self.assertTrue(views.clear_rectangle(glass, 21, 30))
        glass[:, 20] = False  # a glazing bar down the middle
        self.assertFalse(views.clear_rectangle(glass, 21, 30))
        self.assertTrue(views.clear_rectangle(glass, 19, 40))

    def test_a_step_on_the_way_in_is_found(self):
        step = quad((2.0, 0.4, -1), (2.0, 0.4, 1), (6.0, 0.4, 1), (6.0, 0.4, -1))
        scene = Flat()
        scene.surface_heights = world.surface_heights
        rise = views.trodden(scene, step, (0.0, 0.0), (4.0, 0.0), 1.0)
        self.assertAlmostEqual(np.diff(rise).max(), 0.4)
        self.assertAlmostEqual(
            views.trodden(scene, step + [0, 2, 0], (0.0, 0.0), (4.0, 0.0), 1.0).max(), 0.0
        )  # a lintel is no step

    def test_right_and_left_follow_the_walker(self):
        self.assertEqual(
            parts.on_the_right([[5.0, 5.0], [5.0, 9.0]], np.zeros(2), np.array([0.0, 1.0])), 100.0
        )  # walking north
        self.assertEqual(parts.on_the_right([[5.0, 5.0], [5.0, 9.0]], np.zeros(2), np.array([0.0, -1.0])), 0.0)
        line = np.array([[0.0, 0.0], [0.0, 100.0]])
        left, right = parts.beside_path(line, np.array([[-3.0, 50.0], [4.0, 50.0], [9.0, 50.0]]), 1.0)
        self.assertEqual(
            (left.any(axis=0).tolist(), right.any(axis=0).tolist()), ([True, False, False], [False, True, False])
        )
        self.assertFalse(left[30:39, 0].any())  # 10 m along, no more

    def test_an_opening_is_as_wide_as_its_unbroken_run(self):
        clear = [True, False, True, True, True, False, True]
        self.assertEqual(parts.open_run(clear, 3), 3)
        self.assertEqual(parts.open_run(clear, 1), 0)

    def test_a_bare_patch_is_measured_to_trunks_and_to_the_clearings_edge(self):
        from shapely.geometry import box

        pts, room = parts.bare_circles(box(0, 0, 20, 10), np.array([[5.0, 5.0]]))
        self.assertAlmostEqual(room.max(), 5.0, delta=0.3)  # clear of the trunk, 5 m to each side
        self.assertGreater(pts[np.argmax(room)][0], 9.0)
        self.assertAlmostEqual(parts.bare_circles(box(0, 0, 20, 10), np.zeros((0, 2)))[1].max(), 5.0, delta=0.3)

    def test_the_forest_is_the_forbidden_forest_and_no_other_wood(self):
        poi = {p["name"]: np.array(p["p"], float) for p in world.data()["meta"]["extras"]["poi"]}
        wood = lambda at: P.in_forest(
            world, at + np.array([[e, n] for e in range(-120, 121, 8) for n in range(-120, 121, 8)], float)
        )  # noqa: E731
        for name in ("Forbidden Forest", "Grawp's clearing", "Aragog's hollow", "Hagrid's hut"):
            self.assertGreater(wood(poi[name]).mean(), 0.1, name)
        self.assertFalse(wood(poi["Hogsmeade station"]).any())  # dense pines, but another wood

    def test_pairs_are_only_those_close_together(self):
        at = np.array([[0.0, 0.0], [4.0, 0.0], [20.0, 0.0]])
        self.assertEqual(parts.close_together(at, 5.0).tolist(), [[0, 1]])
        self.assertEqual(len(parts.close_together(at[2:], 5.0)), 0)


def outcome(procedure, **values):
    """How a policy judges the page's own measurement with some of its values changed."""
    policy = E.MEASUREMENTS[procedure]
    card = json.loads((ROOT / "canon_scorecard.json").read_text(encoding="utf-8"))
    record = copy.deepcopy(card["rows"][policy["row"]]["measurement"])
    record["observed"].update(values)
    row = next(r for r in canon.load(canon.CANON)["rows"] if r["id"] == policy["row"])
    return E.measurement_state(row, record, record["page_hash"], record["inputs"])["outcome"]


class RulingTests(unittest.TestCase):
    """What the owner accepted, after seeing it measured; the figures are those of 29 December 2026."""

    def test_every_limit_he_accepted_names_what_was_asked_first_and_follows_a_ruling_on_its_row(self):
        rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
        ruled = [(p, c) for p in E.MEASUREMENTS.values() for c in p["conditions"] if "accepted" in c]
        self.assertTrue(ruled)
        for policy, condition in ruled:
            with self.subTest(policy["title"], metric=condition["metric"]):
                self.assertEqual(condition["uncertainty"], 0)
                self.assertRegex(condition["accepted"], "after seeing the measurement. (A blind reviewer|Our first limit|The register)")
                day = re.search(r"accepted this on (\d+) December 2026", condition["accepted"])[1]
                self.assertRegex(" ".join(rows[policy["row"]]["reading"]["basis"]), f"ruling:[a-z-]+-{day}dec")

    def test_the_accepted_figures_pass_and_nothing_worse_does(self):
        for procedure, metric, worse, then in (
            ("astronomy-foot-v1", "grass_from_foot", 2.5, E.FAIL),
            ("station-exits-v1", "beyond_path", 95.0, E.UNRESOLVED),
            ("grounds-entrances-v1", "beyond_path", 95.0, E.UNRESOLVED),
            ("pines-lake-walk-v1", "both_sides", 65.0, E.FAIL),
            ("yew-pair-v1", "closest_old_pair", 5.8, E.FAIL),
            ("grawp-place-v1", "tallest_beside", 18.0, E.FAIL),
        ):
            with self.subTest(procedure):
                self.assertEqual(outcome(procedure), E.PASS)
                self.assertEqual(outcome(procedure, **{metric: worse}), then)

    def test_the_doorway_without_the_doors_fails(self):
        self.assertEqual(outcome("astronomy-doors-below-v1"), E.FAIL)
        self.assertEqual(outcome("astronomy-doors-below-v1", doors_in_view=20.0), E.PASS)


if __name__ == "__main__":
    unittest.main()
