"""The builders give the same bytes on every processor. OpenBLAS, behind NumPy's matrix products and solvers, picks its
routines by processor, and they round the last digit differently; portable.py stands in for it."""
import ast
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import assets_testing as world  # noqa: E402
import build_meshes  # noqa: E402
import mesh_grounds  # noqa: E402
import mesh_village_roofs as roofs  # noqa: E402
import portable  # noqa: E402

BUILDERS = ("build_meshes.py", "mesh_*.py", "materials/*.py", "railway.py", "datum_shift.py", "portable.py")
LIBRARY = {"dot", "vdot", "inner", "matmul", "tensordot", "convolve", "correlate", "cov", "corrcoef", "polyfit"}
# pieces made and measured by the steps that differed; it prints their digest, and that of a product through the library
PIECES = """
import hashlib, sys
sys.path.insert(0, "src")
import numpy as np
import mesh_geometry, mesh_source, mesh_thin
r, h = np.random.default_rng(5), hashlib.sha256()
for k in range(40):
    a, b, turn = r.uniform(-300, 300, 3), r.uniform(-1, 1, 3), r.uniform(0, 6)
    m = mesh_geometry.bar(a, a + 3 * b, 0.05 + 0.01 * k, (0, 0))
    m = mesh_geometry.placed(m, *mesh_geometry.frame((a[0], a[2]), (np.cos(turn), np.sin(turn)), a[1]))
    grid = mesh_source.Grid({"nx": 64, "ny": 64, "aff": [[b[0], b[1], 0.5], [-b[1], b[0], 0.5]]})
    for x in (m.pos, m.nrm, mesh_thin.widths(m, np.round(m.pos, 6)), np.array(grid.to_world(a, b))):
        h.update(np.asarray(x).tobytes())
m = r.random((50, 3))
print(h.hexdigest(), hashlib.sha256((m @ m.T[:, :3]).tobytes()).hexdigest())
"""


def library_calls(source):
    """The lines of Python source that reach OpenBLAS: matrix products, and np.linalg but for lengths along an axis."""
    found = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, (ast.BinOp, ast.AugAssign)) and isinstance(n.op, ast.MatMult):
            found.append(n.lineno)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            solver = isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "linalg"
            along = n.func.attr == "norm" and any(k.arg == "axis" for k in n.keywords)
            if solver and not along or n.func.attr in LIBRARY:
                found.append(n.lineno)
    return sorted(found)


class PortableTests(unittest.TestCase):
    def test_no_builder_goes_through_the_matrix_library(self):
        src = ROOT / "src"
        found = [f"{path.relative_to(src).as_posix()}:{line}" for pattern in BUILDERS for path in sorted(src.glob(pattern))
                 for line in library_calls(path.read_text(encoding="utf-8"))]
        self.assertEqual(found, [], "use portable's dot, norm, inverse or principal_axes")

    def test_a_library_call_is_found(self):
        source = "a @ b\nnp.dot(a, b)\nnp.linalg.norm(a)\nnp.linalg.norm(a, axis=1)\nnp.linalg.svd(a)\nnp.hypot(a, b)\n"
        self.assertEqual(library_calls(source), [1, 2, 3, 5])

    def test_the_same_pieces_come_out_of_every_processors_routines(self):
        pieces, products = set(), set()
        for core in ("Nehalem", "Haswell", "Zen"):               # routines that any PC can run
            run = subprocess.run([sys.executable, "-X", "utf8", "-c", PIECES], cwd=ROOT, capture_output=True, text=True,
                                 check=True, env={**os.environ, "OPENBLAS_CORETYPE": core})
            piece, product = run.stdout.split()
            pieces.add(piece)
            products.add(product)
        self.assertGreater(len(products), 1)                     # the setting did change the library's own rounding
        self.assertEqual(len(pieces), 1)

    def test_the_inverse_keeps_the_digits_the_page_was_built_with(self):
        got = portable.inverse([[0.3, 0.6], [0.2, 0.7]])         # rounded twice, the first would end in 78, not 779
        self.assertEqual(got.tolist(), [[7.777777777777779, -6.666666666666669], [-2.2222222222222228, 3.333333333333334]])
        swapped = portable.inverse([[0.2, 0.7], [0.3, 0.6]])     # its rows the other way round: its columns are too
        self.assertEqual(swapped.tolist(), got[:, ::-1].tolist())
    def test_the_principal_axes_are_those_of_the_spread(self):
        turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])          # three square unit axes
        box = np.array([[x, y, z] for x in (-5, 5) for y in (-2, 2) for z in (-1, 1)], float)
        axes = portable.principal_axes(portable.dot(box, turn))
        np.testing.assert_allclose(np.abs(np.sum(axes * turn, axis=1)), 1.0, atol=1e-12)    # the widest first


class WallStepTests(unittest.TestCase):
    """The boundary walls' steps (mesh_grounds.steps) are cut from boxes that meet at each other's edges, so exact cuts
    came out otherwise by the last digit: on some processors with a tilted sliver of coping."""

    @classmethod
    def setUpClass(cls):
        cls.scene = build_meshes.Scene(world.data(), world.scene())
        base = mesh_grounds.above(cls.scene, 0.0, 0.5)
        cls.runs = [r for r in mesh_grounds.wall_runs(cls.scene, mesh_grounds.road_ink_polygon(cls.scene))
                    if mesh_grounds.steps(r, base)]

    def tops(self, seed=None):
        """The triangles of the stepped walls, to 0.1 mm; with a `seed`, every box's corners moved by up to 2e-13 m."""
        r, across = np.random.default_rng(seed), mesh_grounds.across

        def moved(xy):                                           # equal corners alike, so that rings stay closed
            corners, at = np.unique(xy, axis=0, return_inverse=True)
            return xy + r.uniform(-2e-13, 2e-13, corners.shape)[at.ravel()]

        def shaken(poly, base):
            return [(shapely.transform(box, moved), level) for box, level in across(poly, base)]
        with mock.patch.object(mesh_grounds, "across", across if seed is None else shaken):
            meshes = mesh_grounds.coped(self.scene, self.runs, mesh_grounds.WALL_HEIGHT_M, step=mesh_grounds.WALL_SAMPLE_M,
                                        stepped=True)
        return [np.round(m.pos[m.idx], 4).tolist() for m in meshes]

    def test_the_last_digits_of_the_boxes_change_nothing(self):
        self.assertGreater(len(self.runs), 0)
        built = self.tops()
        for seed in range(6):
            with self.subTest(seed=seed):
                self.assertTrue(self.tops(seed) == built, "the walls were cut differently")


class RoofFaceTests(unittest.TestCase):
    def test_no_last_digit_folds_a_roof_whose_face_touches_itself(self):
        """The roof over village building 403's eaves, whose front slope pinches to a point beside its bay: folded, it
        would be refused for the in-repo roofer's."""
        ring = np.array([[-0.29000000000000004, -4.159999999999999], [1.5000000000000002, -4.159999999999999],
                         [1.5, -3.0100000000000002], [3.749999999999999, -3.0100000000000002], [3.75, 3.38],
                         [-3.680000000000001, 3.3800000000000003], [-3.68, -3.01], [-0.2900000000000005, -3.0100000000000002]])
        area = shapely.Polygon(ring).area
        for seed in range(20):
            r = np.random.default_rng(seed)

            def last_digits(a, b, r=r):
                out = portable.dot(a, b)
                return out * (1 + r.integers(-1, 2, np.shape(out)) * np.finfo(float).eps)
            with self.subTest(seed=seed), mock.patch.object(roofs, "dot", last_digits):
                self.assertTrue(roofs._stands(*roofs._cgal([ring], [[38.6] * len(ring)], cap=3.0), area))


if __name__ == "__main__":
    unittest.main()