"""tools.canon_trees: lines of sight through the page's drawn trees."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import assets_testing as world  # noqa: E402

from tools import canon_ground as G  # noqa: E402
from tools import canon_sight as S  # noqa: E402
from tools import canon_trees as T  # noqa: E402
from tools.canon_sight import BLOCKED, CLEAR, UNSURE  # noqa: E402

LEVEL = lambda x, z: (np.zeros(np.shape(x)), np.zeros(np.shape(x)), np.zeros(np.shape(x)))  # noqa: E731


def one(height, crown, conifer, ground=LEVEL):
    trees = G.Trees(np.array([[10.0, 20.0]]), np.array([height]), np.array([crown]), np.array([conifer]))
    return T._stand(ground, world.kit(), trees)


def line(x, y, z):
    """From west to east past the tree at a height, z north of its middle."""
    return np.array([x, y, 20.0 + z]), np.array([20.0 - x, y, 20.0 + z])


class FarDrawingTest(unittest.TestCase):
    def test_a_line_meets_a_far_conifers_cone_and_trunk_and_passes_beside_them(self):
        meets = lambda y, z: T.far_drawing_stops(np.array([-50.0, y, z]), np.array([100.0, 0.0, 0.0]), 4.0, 20.0, True)  # noqa: E731
        self.assertTrue(meets(1.0, 0.4))  # its trunk, 0.49 m in radius...
        self.assertFalse(meets(1.0, 0.6))  # ...and under its branches beside it
        half = 4.0 * (20.0 - 10.0) / (0.88 * 20.0)  # the cone's radius at half its height
        self.assertTrue(meets(10.0, half - 0.05))
        self.assertFalse(meets(10.0, half + 0.05))
        self.assertFalse(meets(20.1, 0.0))

    def test_a_line_meets_a_far_broadleafs_crown_only_inside_its_egg(self):
        meets = lambda y, z: T.far_drawing_stops(np.array([-50.0, y, z]), np.array([100.0, 0.0, 0.0]), 4.0, 20.0, False)  # noqa: E731
        self.assertTrue(meets(12.8, 3.95))
        self.assertFalse(meets(12.8, 4.05))
        self.assertTrue(meets(19.95, 0.0))
        self.assertFalse(meets(5.0, 1.0))  # below it, beside the trunk

    def test_a_line_that_ends_before_a_tree_is_not_stopped(self):
        self.assertFalse(T.far_drawing_stops(np.array([-50.0, 10.0, 0.0]), np.array([40.0, 0.0, 0.0]), 4.0, 20.0, True))

    def test_a_steep_line_meets_the_cones_base(self):
        o, d = np.array([3.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])
        self.assertTrue(T.far_drawing_stops(o, d, 4.0, 20.0, True))
        self.assertFalse(T.far_drawing_stops(o + np.array([1.5, 0.0, 0.0]), d, 4.0, 20.0, True))


class NearDrawingTest(unittest.TestCase):
    def test_the_leaves_cover_from_the_side_agrees_with_the_kits_own_account(self):
        import mesh_trees

        kit, step = world.kit(), 0.25
        for name in ("scots-pine", "oak"):
            v = next(v for v in kit["variants"] if v["species"] == name)
            level = v["levels"][1]
            whole = T.drawing(level)
            leaves = np.asarray(level["attr"])[np.asarray(level["idx"])[:, 0], 0] != T.BARK
            leaves = T.Drawn(*(part[leaves] for part in whole))  # but for its bark
            z = np.arange(-1.3 * v["crown_r"], 1.3 * v["crown_r"], step)
            y = np.arange(0.1, v["height"] * 1.1, step)
            lets = lambda a, b: T.near_drawing_lets(np.array([-30.0, b, a]), np.array([60.0, 0.0, 0.0]), leaves)[1]  # noqa: E731
            covered = step**2 * sum(1.0 - lets(a, b) for a in z for b in y)

            class Own:
                pos, idx, attr = (np.asarray(level[k]) for k in ("pos", "idx", "attr"))

            self.assertAlmostEqual(covered / mesh_trees.coverage(Own, turns=(math.pi / 2,)), 1.0, delta=0.05)

    @staticmethod
    def leaf_there(across, uv):
        """frag5.glsl's leafMask and leafEdge: whether the page draws a leaf at each place on a card."""
        g = np.float32(uv * 64.0) * np.float32(3.5)
        c, most = np.floor(g), np.full(len(g), -1.0)
        for j in range(9):
            k = c + np.array([j % 3 - 1, j // 3 - 1], np.float32)
            h = G._hash42(np.float32(k + np.float32(31.7))).astype(float)
            q, a = g - k - 0.2 - 0.6 * h[:, :2], 6.2832 * h[:, 2]
            turned = np.column_stack(
                [np.cos(a) * q[:, 0] + np.sin(a) * q[:, 1], np.cos(a) * q[:, 1] - np.sin(a) * q[:, 0]]
            )
            most = np.maximum(most, 1.0 - np.linalg.norm(turned / [0.62, 0.3], axis=1))
        t = np.clip((np.linalg.norm(across * 2 - 1, axis=1) - 0.6) / 0.4, 0.0, 1.0)
        return most >= t * t * (3 - 2 * t)

    def test_the_pages_own_leaves_leave_open_what_the_two_shares_say(self):
        """Lines through one, two and more leaf cards of every kind of tree, each against the shader's leaf pattern."""
        rng, cards, open_, told = np.random.default_rng(3), [], [], []
        for v in world.kit()["variants"]:
            drawn = T.drawing(v["levels"][0])
            for _ in range(500):
                y, turn, off = (
                    rng.uniform(v["crown_base"], v["height"]),
                    rng.uniform(0, 2 * math.pi),
                    rng.uniform(-0.9, 0.9),
                )
                on, side = np.array([math.cos(turn), 0, math.sin(turn)]), np.array([-math.sin(turn), 0, math.cos(turn)])
                met = T.near_drawing_met(np.array([0, y, 0]) - 30 * on + off * v["crown_r"] * side, 60 * on, drawn)
                if met is not None and len(met[0]):
                    cards.append(len(met[0]))
                    open_.append(not self.leaf_there(*met).any())
                    told.append(
                        T.near_drawing_lets(np.array([0, y, 0]) - 30 * on + off * v["crown_r"] * side, 60 * on, drawn)
                    )
        cards, open_, told = map(np.array, (cards, open_, told))
        for few, many in ((1, 1), (2, 2), (3, 4), (5, 99)):
            own = (cards >= few) & (cards <= many)
            with self.subTest(cards=(few, many), lines=int(own.sum())):
                self.assertGreater(own.sum(), 100)
                slack, (least, most) = 3.0 * 0.5 / math.sqrt(own.sum()), told[own].mean(axis=0)
                self.assertTrue(least - slack <= open_[own].mean() <= most + slack, (least, open_[own].mean(), most))
                self.assertLess(most - least, 0.12)

    def test_bark_stops_a_line_and_the_open_air_beside_it_does_not(self):
        some = one(20.0, 7.8, False)
        near = lambda z: T.lets_by(some, 0, *line(0.0, 1.0, z), T.kit(world))  # noqa: E731
        self.assertEqual(near(0.0), (0.0, 0.0))
        self.assertEqual(near(3.0), (1.0, 1.0))


class EitherDrawingTest(unittest.TestCase):
    def setUp(self):
        self.kit = T.kit(world)

    def test_the_drawings_are_those_the_distance_allows(self):
        some = one(20.0, 7.8, False)
        a, b = line(-200.0, 19.7, 0.0)  # over the kit's crown or through the egg's top, from 210 m
        least, most = T.lets_by(some, 0, a, b, self.kit)
        self.assertEqual(least, 0.0)
        a, b = line(-800.0, 19.7, 0.0)  # from 810 m only the egg
        self.assertEqual(T.lets_by(some, 0, a, b, self.kit), (0.0, 0.0))
        self.assertGreaterEqual(most, least)

    def test_the_far_drawing_leans_with_the_ground_and_the_near_one_does_not(self):
        slope = lambda x, z: (0.5 * (np.asarray(x) - 10.0), np.zeros(np.shape(x)), np.zeros(np.shape(x)))  # noqa: E731
        some = one(20.0, 4.6, True, slope)
        np.testing.assert_allclose(some.slope, [[0.5, 0.0]], atol=1e-9)
        east = np.array([13.0, 2.7, -780.0]), np.array([13.0, 2.7, 820.0])  # 3 m uphill, 1.2 m over the ground there
        self.assertEqual(T.lets_by(some, 0, *east, self.kit), (1.0, 1.0))
        self.assertEqual(T.lets_by(one(20.0, 4.6, True), 0, *east, self.kit), (0.0, 0.0))
        near = [T.lets_by(t, 0, *line(0.0, 6.0, 1.5), self.kit) for t in (some, one(20.0, 4.6, True))]
        self.assertEqual(*near)

    def test_a_tree_whose_drawing_is_not_certain_settles_nothing_close_up(self):
        some = one(20.0, 7.8, False)._replace(variant=np.array([-1]))
        self.assertEqual(T.lets_by(some, 0, *line(0.0, 1.0, 0.0), self.kit), (0.0, 1.0))


class ManyLinesTest(unittest.TestCase):
    def test_many_lines_meet_what_each_would_alone(self):
        rng = np.random.default_rng(5)
        castle = S.solid(world, "castle")
        a, b = (castle.lo + rng.random((400, 3)) * (castle.hi - castle.lo) for _ in range(2))
        b[:40, 0] = a[:40, 0]  # along the squares' own edges
        b[40:60] = a[40:60] + [0.0, 5.0, 0.0]
        a[60:80] += 1000.0
        b[60:80] += 1000.0
        alone = np.array([castle.crossed(p, q) for p, q in zip(a, b)])
        self.assertTrue(100 < alone.sum() < 390)
        np.testing.assert_array_equal(T.crossed(castle, a, b), alone)
        np.testing.assert_array_equal(T.crossed(castle, a, b, most_pairs=500), alone)

    def test_the_walls_and_the_ground_are_the_older_tests(self):
        front, turn = G.hut_front(world), np.radians(np.arange(0.0, 360.0, 6.0))
        far = front + 330.0 * np.column_stack([np.sin(turn), np.cos(turn)])
        up = lambda p, h: np.column_stack([p[:, 0], world.page_ground()(p[:, 0], p[:, 1])[0] + h, p[:, 1]])  # noqa: E731
        eye, ends = up(front[None], 1.6), up(far, 6.0)
        old = S.sight(world, eye, ends, ("willow",), trees=False)
        np.testing.assert_array_equal(T.past_walls(world, eye, ends, ("willow",)), old)
        self.assertGreater(len(np.unique(old)), 1)


class PlainDrawingTest(unittest.TestCase):
    def test_a_screens_tree_and_a_mirrored_one_keep_their_plain_crowns_however_near(self):
        kit = T.kit(world)
        some = one(20.0, 7.8, False)
        a, b = line(-4.0, 12.8, 7.5)  # 14 m off, through the rim of the egg, where the kit's own oak is open
        self.assertGreater(T.lets_by(some, 0, a, b, kit)[1], 0.0)
        self.assertEqual(T.lets_by(some, 0, a, b, kit, mirrored=True), (0.0, 0.0))
        self.assertEqual(T.lets_by(some._replace(screen=np.array([True])), 0, a, b, kit), (0.0, 0.0))

    def test_a_screen_holds_the_trees_within_reach_of_its_line(self):
        at = np.array([[5.0, 9.0], [5.0, 11.0], [-12.0, 0.0]])
        self.assertEqual(T.screened(at, [{"line": [[0, 0], [10, 0]], "r": 10.0}]).tolist(), [True, False, False])

    def test_the_payloads_screens_stand_by_the_station(self):
        some = T.stand(world, (100.0, -100.0, 500.0, 500.0))
        self.assertGreater(some.screen.sum(), 100)
        self.assertFalse(T.stand(world, (-500.0, -500.0, -100.0, 0.0)).screen.any())


class ShareTest(unittest.TestCase):
    def test_shares_read_as_clear_unsure_and_blocked(self):
        got = T.states(np.array([1.0, 0.2, 0.0, 0.0]), np.array([1.0, 1.0, 0.5, 0.02]))
        self.assertEqual(got.tolist(), [CLEAR, UNSURE, UNSURE, BLOCKED])

    def test_only_lines_the_older_test_left_unsure_are_changed(self):
        front = G.hut_front(world)
        ground = world.page_ground()
        turn = np.radians(np.arange(0.0, 360.0, 9.0))
        far = front + 120.0 * np.column_stack([np.sin(turn), np.cos(turn)])
        up = lambda p, h: np.column_stack([p[:, 0], ground(p[:, 0], p[:, 1])[0] + h, p[:, 1]])  # noqa: E731
        eye, ends = up(front[None], 1.6), up(far, 12.0)
        old, new = S.sight(world, eye, ends), T.states(*T.open_share(world, eye, ends))
        self.assertTrue((old == UNSURE).any())
        np.testing.assert_array_equal(new[old == CLEAR], CLEAR)
        np.testing.assert_array_equal(new[old == BLOCKED], BLOCKED)

    def test_a_tree_that_is_itself_the_target_can_be_left_out(self):
        lo, hi = np.array([-420.0, -300.0]), np.array([-320.0, -200.0])
        trees = G.standing_trees(world, lo, hi)
        at = trees.at[int(np.argmax(trees.height))]
        foot = float(world.page_ground()(at[:1], at[1:])[0][0])
        a = np.array([[at[0] - 12.0, foot + 1.6, at[1]]])
        b = np.array([[at[0], foot + 1.6, at[1]]])
        self.assertEqual(T.past_trees(world, a, b)[1][0], 0.0)
        self.assertGreater(T.past_trees(world, a, b, but=[at])[1][0], 0.0)


if __name__ == "__main__":
    unittest.main()
