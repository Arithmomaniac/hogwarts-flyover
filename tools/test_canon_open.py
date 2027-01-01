"""tools.canon_measure_shore, canon_measure_paths and canon_measure_outlook: the helpers behind their measurements, each on a
made-up scene whose answer is known, and on inputs that a wrong helper would get wrong.

    .venv\\Scripts\\python.exe -X utf8 -m unittest tools.test_canon_open
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import assets_testing as world  # noqa: E402

from tools import canon_ground as G  # noqa: E402
from tools import canon_measure_outlook as outlook  # noqa: E402
from tools import canon_measure_paths as paths  # noqa: E402
from tools import canon_measure_shore as shore  # noqa: E402
from tools import canon_parts as P  # noqa: E402
from tools import canon_open_policies as policies  # noqa: E402
from tools import canon_evidence as E  # noqa: E402
from tools import canon_trees as T  # noqa: E402
from tools.test_canon_parts import outcome, quad  # noqa: E402


def panel(x0, x1, y0, y1, z=0.0):
    """An upright panel facing north."""
    return quad((x1, y0, z), (x0, y0, z), (x0, y1, z), (x1, y1, z))[:, ::-1]


def box(x, y, z):
    """A closed box about the origin in plan, standing on 0, its faces outward."""
    a, b = x / 2, z / 2
    c = np.array([[-a, 0, -b], [a, 0, -b], [a, 0, b], [-a, 0, b], [-a, y, -b], [a, y, -b], [a, y, b], [-a, y, b]], float)
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    tris = np.concatenate([c[[[p, q, r], [p, r, s]]] for p, q, r, s in faces])
    out = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    turned = (out * (tris.mean(axis=1) - [0.0, y / 2, 0.0])).sum(axis=1) < 0
    tris[turned] = tris[turned][:, ::-1]
    return tris


class FieldTests(unittest.TestCase):
    """The Quidditch field's measure reads the line the page paints, not the 2 m squares under it."""

    def oval(self, field):
        data = world.data()
        data["meta"]["pitch"]["field"] = list(field)
        with mock.patch.object(world, "data", lambda: data):
            return paths.pitch_oval(world)

    def test_a_field_of_the_books_size_reads_as_it_whatever_the_squares_under_it(self):
        got, more = self.oval((76.2, 27.432))
        self.assertLess(max(got["length_off"], got["width_off"]), 0.1)
        self.assertAlmostEqual(more["centre_circle"], 0.61, delta=0.03)
        self.assertAlmostEqual(more["scoring_areas_in_from_ends"], 24.38, delta=0.2)
        self.assertEqual(outcome("pitch-oval-v1", **got), E.PASS)

    def test_a_field_of_another_size_is_out_by_as_much(self):
        got, _ = self.oval((76.2 * 1.02, 27.432 * 0.97))
        self.assertAlmostEqual(got["length_off"], 2.0, delta=0.05)
        self.assertAlmostEqual(got["width_off"], 3.0, delta=0.05)
        self.assertEqual(outcome("pitch-oval-v1", **got), E.FAIL)


class SharedTests(unittest.TestCase):
    def test_places_are_spread_by_area_and_keep_their_surfaces_facing(self):
        tris = np.concatenate([panel(0, 1, 0, 1), panel(10, 13, 0, 1)])
        at, face = shore.spread_over(tris, 400)
        self.assertAlmostEqual(np.mean(at[:, 0] > 5), 0.75, delta=0.01)
        np.testing.assert_allclose(np.abs(face), np.tile([0.0, 0.0, 1.0], (400, 1)), atol=1e-12)

    def test_one_place_is_kept_for_each_square(self):
        pts = np.array([[1.0, 1.0], [2.4, 2.6], [4.9, 4.9], [6.0, 1.0]])
        self.assertEqual(shore.thinned(pts, 5.0).tolist(), [1, 3])

    def test_a_thing_s_share_leaves_out_what_it_hides_itself(self):
        """Two walls of one thing, the nearer hiding the farther: all that can show of it shows."""
        near, far = panel(-5, 5, 0, 5, -10.0), panel(-5, 5, 0, 5, -20.0)

        class Scene:
            def payload_part(self, asset):
                return (np.concatenate([near, far]),)

            def payload(self):
                return {"chunks": [{"asset": "thing"}]}

            def page_ground(self):
                return lambda x, z: (np.full(np.shape(x), -50.0), np.full(np.shape(x), -60.0), np.ones(np.shape(x)))

        scene, (at, face) = Scene(), shore.spread_over(np.concatenate([near, far]), 60)
        face = np.abs(face)  # both face the viewer, to the north
        with mock.patch.object(T, "past_trees", lambda w, a, b, *more, **kw: (np.ones(len(a)), np.ones(len(a)))):
            eye = np.array([[0.0, 2.5, 30.0]])
            plain = shore.in_view(scene, eye, at, face)[0, 0]
            own = shore.in_view(scene, eye, at, face, "thing")[0, 0]
        self.assertLess(plain, 60.0)
        self.assertEqual(own, 100.0)

    def test_the_bed_is_lost_where_a_twentieth_of_it_comes_through(self):
        self.assertAlmostEqual(math.exp(-shore.BED_FADE_PER_M * shore.lost_depth()), shore.BED_LOST)
        source = (ROOT / "src" / "frag5.glsl").read_text(encoding="utf-8")
        self.assertIn(f"exp(-depth * {shore.BED_FADE_PER_M})", source)

    def test_the_line_runs_from_the_hill_round_the_loop(self):
        (at, _, heading), along, whole = shore.rails(world)
        self.assertGreater(shore.arrives_at(world), float(along[:18].max()))
        self.assertLess(shore.arrives_at(world), whole)
        self.assertGreater(whole, 500.0)
        steps = np.linalg.norm(np.diff(at, axis=0), axis=1)
        self.assertLess(np.median(steps), 10.1)
        np.testing.assert_allclose(np.linalg.norm(heading, axis=1), 1.0, atol=0.15)

    def test_a_place_behind_a_hedge_is_reached_round_its_end_only(self):
        """A hedge from north to south; one can walk on its west side only, unless it stops short."""
        e, n = np.meshgrid(np.arange(-10.0, 11.0, 2.0), np.arange(-10.0, 11.0, 2.0), indexing="ij")

        class Grid:
            to_texel = staticmethod(lambda x, z: ((x + 10.0) / 2.0, (z + 10.0) / 2.0))

        f = {"E": e, "N": n, "building": np.zeros(e.shape, bool), "water": np.zeros(e.shape), "grid": Grid}
        far = np.where(e < 0, 100.0, np.inf)
        long_ = np.column_stack([np.full(41, 0.0), np.arange(-10.0, 10.5, 0.5)])
        foot = np.array([1.0, 0.0])
        self.assertEqual(shore.round_growth(f, far, long_, foot), math.inf)
        self.assertLess(shore.round_growth(f, far, long_[(long_[:, 1] < -1.0) | (long_[:, 1] > 1.0)], foot), 104.0)
        self.assertEqual(shore.round_growth(f, far, long_[:1], np.array([9.0, 0.0])), math.inf)  # too far off


class OwleryTests(unittest.TestCase):
    """"None of the windows had glass in them": the Owlery's row passes with every window open, and one pane fails it."""

    def painted(self, glazed):
        """The page's scene with glass in the first `glazed` of the Owlery's windows, and the dark room behind the rest."""
        import mesh_castle

        tris, attr, normal = world.payload_part("castle")
        attr, glass = attr.copy(), [(4, a) for a in mesh_castle.GLASS_PANES]
        filling = np.any([np.all(attr == c, axis=1) for c in (*glass, mesh_castle.BARE)], axis=0)
        windows = P.top_storeys(P.in_tower(world, "west-tower"), 1)
        for k, p in enumerate(windows):
            own = filling & np.all((tris > p.lo - 0.01) & (tris < p.hi + 0.01), axis=(1, 2))
            self.assertTrue(own.any())
            attr[own] = glass[0] if k < glazed else mesh_castle.BARE

        class Painted:
            def __getattr__(self, name):
                return getattr(world, name)

            def payload_part(self, asset):
                return (tris, attr, normal) if asset == "castle" else world.payload_part(asset)

        return Painted(), len(windows)

    def test_a_single_glazed_window_fails_the_row(self):
        for glazed, then in ((0, E.PASS), (1, E.FAIL), (3, E.FAIL)):
            with self.subTest(glazed=glazed):
                scene, windows = self.painted(glazed)
                observed, _ = paths.owlery_bare_windows(scene)
                self.assertEqual((observed["glazed_windows"], observed["windows"], windows), (glazed, 3, 3))
                self.assertEqual(outcome("owlery-bare-windows-v1", **observed), then)


class SizeTests(unittest.TestCase):
    def test_a_rectangle_is_measured_along_its_own_sides(self):
        turn = math.radians(31.0)
        c = np.array([[0, 0], [6, 0], [6, 2], [0, 2]]) @ np.array(
            [[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]]
        )
        np.testing.assert_allclose(paths.plan_size(c), (6.0, 2.0), atol=1e-9)

    def test_a_branchs_thickness_is_a_tubes(self):
        turn = np.linspace(0.0, 2 * np.pi, 13)[:-1]
        ring = lambda x: np.column_stack([np.full(12, x), 0.02 * np.cos(turn), 0.02 * np.sin(turn)])  # noqa: E731
        a, b, on = ring(0.0), ring(2.0), np.roll(np.arange(12), -1)
        tris = np.concatenate([np.stack([a, b, a[on]], axis=1), np.stack([a[on], b, b[on]], axis=1)])
        long_, thick = paths.branch(tris)
        self.assertAlmostEqual(long_, 2.0, places=2)
        self.assertAlmostEqual(thick, 0.04, delta=0.001)

    def test_a_gap_in_a_wall_shows_its_far_side_and_a_whole_wall_does_not(self):
        out = np.array([0.0, 0.0, 1.0])
        whole = box(4.0, 3.0, 4.0)
        depth, front, _ = paths.first_faces(whole, out, 0.05)
        self.assertTrue(front.all())
        self.assertAlmostEqual(float(depth.max()), 0.0, places=9)
        north = whole.mean(axis=1)[:, 2] > 1.9
        frame = [
            panel(-2, -0.5, 0, 3, 2.0),
            panel(0.5, 2, 0, 3, 2.0),
            panel(-0.5, 0.5, 0, 1, 2.0),
            panel(-0.5, 0.5, 2, 3, 2.0),
        ]
        frame = np.concatenate(frame)
        if np.cross(frame[0, 1] - frame[0, 0], frame[0, 2] - frame[0, 0])[2] < 0:
            frame = frame[:, ::-1]
        depth, front, (u, v) = paths.first_faces(np.concatenate([whole[~north], frame]), out, 0.05)
        self.assertAlmostEqual(0.05**2 * float((~front).sum()), 1.0, delta=0.06)
        self.assertAlmostEqual(float(depth[~front].min()), 4.0, places=9)

    def test_coaches_stand_two_rows_to_a_lane(self):
        self.assertEqual(
            paths.coaches_on(np.ones((44, 60), bool), 0.5), 20
        )  # 22 m by 30 m: two rows of ten and their lane
        self.assertEqual(paths.coaches_on(np.ones((28, 60), bool), 0.5), 10)  # 14 m: one row and its lane
        self.assertEqual(paths.coaches_on(np.ones((26, 60), bool), 0.5), 0)  # 13 m: no way to drive off
        broken = np.ones((28, 60), bool)
        broken[:, 30] = False  # a post in the middle costs a place, not the row
        self.assertEqual(paths.coaches_on(broken, 0.5), 9)

    def test_the_shortest_way_goes_round_what_stands_in_it(self):
        clear = np.ones((41, 41), bool)
        self.assertAlmostEqual(paths.lattice_walk(clear, 0.1, (20, 0), (20, 40)), 4.0)
        clear[10:, 20] = False
        clear[10:, 21] = False
        self.assertGreater(paths.lattice_walk(clear, 0.1, (20, 0), (20, 40)), 4.4)
        clear[:, 20:22] = False
        self.assertEqual(paths.lattice_walk(clear, 0.1, (20, 0), (20, 40)), math.inf)

    def test_low_branches_are_counted_within_one_stretch(self):
        found = [(0.0, True), (30.0, True), (60.0, True), (61.0, False), (200.0, True)]
        self.assertEqual(paths.most_within(found, 1), 2)
        self.assertEqual(paths.most_within(found, 1, 60.0), 3)
        self.assertEqual(paths.most_within([], 1), 0)

    def test_a_branch_is_side_wood_in_the_way_and_neither_trunk_nor_leaves(self):
        kit, level = world.kit(), lambda x, z: (np.zeros(np.shape(x)),) * 3
        at = lambda v: G.Trees(
            np.zeros((1, 2)), np.array([v["height"]]), np.array([v["crown_r"]]), np.array([v["conifer"]])
        )  # noqa: E731
        wood = [paths.low_growth(world, at(v), [k], 0, 0.0) for k, v in enumerate(kit["variants"])]
        low = [w[(w[:, 1] > 0.6) & (w[:, 1] < 1.9)] for w in wood]
        k = max(range(len(low)), key=lambda k: len(low[k]))
        self.assertGreater(len(low[k]), 0)
        some = T._stand(level, kit, at(kit["variants"][k]))._replace(variant=np.array([k]), turn=np.zeros(1))

        class Level:
            kit = staticmethod(world.kit)
            page_ground = staticmethod(lambda: level)

        by = lambda east: paths.branches_on(Level, some, np.array([[east, -20.0], [east, 20.0]]))  # noqa: E731
        [(along, on_foot, riding, sure)] = by(float(low[k][0, 0]))
        self.assertEqual((on_foot, riding, sure), (True, True, True))
        self.assertAlmostEqual(along, 20.0)
        self.assertEqual(by(1.2 * kit["variants"][k]["crown_r"] + 2.0), [])
        past_wood = float(wood[k][:, 0].max()) + 0.6
        self.assertFalse(any(f[1] or f[2] for f in by(past_wood)))  # only leaves reach out there

    def test_a_yews_thick_foot_is_its_trunk_and_no_branch(self):
        kit = world.kit()
        k = next(k for k, v in enumerate(kit["variants"]) if v["species"] == "yew")
        v = kit["variants"][k]
        tree = G.Trees(
            np.zeros((1, 2)), np.array([v["height"]]), np.array([1.6 * v["crown_r"]]), np.array([True])
        )  # as wide as some
        level = v["levels"][0]
        wood = np.asarray(level["pos"], float)[np.asarray(level["attr"])[:, 0] == T.BARK]
        foot = np.hypot(*wood[(wood[:, 1] > 0.4) & (wood[:, 1] < 1.2)][:, [0, 2]].T)
        self.assertGreater(1.6 * foot.max(), float(tree.trunk[0]) + 0.1)  # thicker than the plain drawing's trunk
        low = paths.low_growth(world, tree, [k], 0, 0.0)
        self.assertFalse(((low[:, 1] > 0.4) & (low[:, 1] < 1.2)).any())


class OutlookTests(unittest.TestCase):
    def test_bearings_are_compared_round_the_circle(self):
        np.testing.assert_allclose(outlook.turned([350.0, 10.0, 180.0], 5.0), [15.0, 5.0, 175.0])

    def test_a_crowns_near_side_faces_the_eye_and_lies_on_the_drawn_egg(self):
        eye = np.array([-100.0, 10.0, 0.0])
        pts = outlook.crown_side(np.array([0.0, 0.0]), 0.0, 20.0, 4.0, eye)
        self.assertGreater(len(pts), 15)
        self.assertLess(pts[:, 0].max(), 0.8)
        rel = (pts - [0.0, 12.8, 0.0]) / [4.0, 7.2, 4.0]
        np.testing.assert_allclose(np.linalg.norm(rel, axis=1), 1.0)

    def test_a_tower_stands_against_the_sky_only_over_what_shows_of_it_and_with_its_top(self):
        eye, plan = np.array([0.0, 10.0, 0.0]), np.array([0.0, 100.0])

        def told(shown_from, sky_from, hill):
            shares = lambda w, e, pts, **k: ((pts[:, 1] >= shown_from).astype(float),) * 2  # noqa: E731
            sky = lambda w, pts, az, up, some: np.where(pts[:, 1] >= sky_from, 1.0, 0.0)  # noqa: E731
            with (
                mock.patch.object(outlook.T, "open_share", shares),
                mock.patch.object(outlook.T, "to_sky", sky),
                mock.patch.object(outlook.S, "horizon", lambda *a: outlook.S.Horizon(hill, 5000.0, 0.0)),
            ):
                return outlook.against_sky(None, eye, plan, 5.0, 20.0, 60.0)

        self.assertTrue(told(0.0, 40.0, 1.0))
        self.assertFalse(told(0.0, 50.0, 1.0))  # hills or walls behind all but its top fifth
        self.assertTrue(told(45.0, 45.0, 1.0))  # roofs in front hide its foot: what shows stands against the sky
        self.assertFalse(told(0.0, 70.0, 1.0))
        self.assertFalse(told(0.0, 0.0, 40.0))  # the hills stand higher than its top

    def test_a_place_is_screened_only_if_it_has_the_view_as_well(self):
        places, ways = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.tile([1.0, 0.0], (3, 1))
        view = lambda p: (100.0 - 40.0 * p[0], 100.0)  # noqa: E731
        with mock.patch.object(
            outlook, "bearings_closed", lambda w, foot, way: 90.0 - 60.0 * foot[0] if foot[0] < 2 else 100.0
        ):
            good, best, seen, most = outlook.screened(None, places, ways, [("tree", view)])
        self.assertEqual([p.tolist() for p in good], [[0.0, 0.0]])
        self.assertEqual(most, [100.0])
        self.assertEqual((best[0], seen), (90.0, 2))  # the third, though closed all round, does not have the view


class RulingTests(unittest.TestCase):
    """What the owner ruled on 30 December 2026, after seeing it measured."""

    def test_the_accepted_figures_pass_and_nothing_worse_does(self):
        for procedure, metric, worse, then in (
            ("castle-first-sight-v1", "seen_before", 12.0, E.FAIL),
            ("lake-bottom-lost-v1", "out_from_typical_bank", 17.5, E.FAIL),
            ("front-doors-slope-v1", "grass", 83.0, E.FAIL),
            ("doors-to-forest-v1", "grass", 92.0, E.FAIL),
            ("teashop-small-v1", "plan_share", 93.5, E.FAIL),
            ("station-earth-track-v1", "earth_first_30m", 65.0, E.FAIL),
            ("stadium-from-drive-v1", "passes_at", 53.0, E.FAIL),
            ("screened-willow-view-v1", "bearings_closed", 47.4, E.UNRESOLVED),
        ):
            with self.subTest(procedure):
                self.assertEqual(outcome(procedure), E.PASS)
                self.assertEqual(outcome(procedure, **{metric: worse}), then)

    def test_the_refused_rows_fail_until_the_scene_has_what_they_lack(self):
        for procedure, better in (
            ("train-wild-country-v1", {"line": 3100.0}),
            ("first-view-castle-v1", {"seen_farther_back": 3.0}),
            ("centaur-clearing-v1", {"depth": 310.0, "canopy_round": 85.0}),
            ("stadium-under-edge-trees-v1", {"stadium_in_view": 60.0}),
            ("willow-gap-screened-v1", {"places": 1}),
            ("hideout-steps-willow-v1", {"places": 1}),
        ):
            with self.subTest(procedure):
                self.assertEqual(outcome(procedure), E.FAIL)
                self.assertEqual(outcome(procedure, **better), E.PASS)

    def test_the_rows_the_scene_has_since_met_fail_again_without_what_was_built(self):
        for procedure, worse in (
            ("shore-cover-two-banks-v1", {"places": 0}),
            ("ivy-opening-v1", {"hidden": 31.0}),
            ("willow-whips-v1", {"whips": 0}),
        ):
            with self.subTest(procedure):
                self.assertEqual(outcome(procedure), E.PASS)
                self.assertEqual(outcome(procedure, **worse), E.FAIL)

    def test_a_result_between_the_ruling_and_the_loosest_reading_stays_open(self):
        """With the owner's limit set a little stricter than the scene, each of these falls between the two."""
        for module, run, stricter in (
            (paths, paths.teashop_small, 90.0),
            (paths, paths.station_earth_track, 70.0),
            (paths, paths.doors_to_forest, 95.0),
            (paths, paths.front_doors_slope, 85.0),
            (shore, shore.lake_bottom_lost, 15.0),
        ):
            with self.subTest(run.__name__):
                self.assertNotIn("inconclusive", run(world)[1])
                with mock.patch.object(module, "limit", lambda *a: stricter):
                    self.assertIn("than the owner accepted", run(world)[1]["inconclusive"])

    def test_a_view_that_opens_for_two_metres_of_the_line_is_not_stepped_over(self):
        (at, _, _), along, _ = shore.rails(world, 1.0)
        spot = at[np.argmin(np.abs(along - 455.0))]

        def first_sight(share):
            shows = lambda w, eyes, **k: np.tile(  # noqa: E731
                np.where(np.hypot(*(eyes[:, [0, 2]] - spot).T) <= 2.0, share, 0.0), (2, 1)
            )
            with mock.patch.object(shore, "castle_shows", shows):
                return shore.castle_first_sight(world)

        observed, details = first_sight(11.3)
        self.assertEqual(observed["seen_from_train"], 11.3)
        self.assertNotIn("inconclusive", details)
        self.assertIn("more than the owner accepted", first_sight(12.0)[1]["inconclusive"])


class PolicyTests(unittest.TestCase):
    def test_every_limit_says_whose_it_is(self):
        for name, p in policies.POLICIES.items():
            with self.subTest(name):
                self.assertRegex(p["basis"], r"register|convention|companion book|ruling")

    def test_every_policy_has_its_procedure_and_reports_what_it_promises(self):
        run = {**shore.PROCEDURES, **paths.PROCEDURES, **outlook.PROCEDURES}
        self.assertEqual(set(run), set(policies.POLICIES))
        quick = ("first-years-downhill-v1", "lake-bed-unseen-v1", "pumpkin-shed-v1", "harbour-passage-v1")
        for name in quick:
            with self.subTest(name):
                self.assertEqual(set(run[name](world)[0]), set(policies.POLICIES[name]["values"]))


if __name__ == "__main__":
    unittest.main()
