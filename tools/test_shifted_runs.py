"""tools.shifted_runs: the runs on a raised and a lowered world leave out only test modules that never read the world, and
a module that starts to read it, by any route, is back in them."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools import shifted_runs, stages
from tools.paths import ROOT, SRC

ASSET_TESTS = sorted(SRC.glob("test_assets_*.py"))
WORLD = re.compile(r"HOG_DATUM_SHIFT_M|\bSHIFT_M\b|\bload_data\b|\b(?:data|meshes)\.js\b")
# what importing a module loads, and the files it opens, on a raised world
LOADED = """
import json, os, sys
sys.path[:0] = [{src!r}, {root!r}]
opened = []
sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == "open" else None)
__import__({name!r})
print(json.dumps([[getattr(m, "__file__", None) for m in list(sys.modules.values())], opened]))
"""


def loaded(path):
    """(the repository's files that importing the test module at `path` loads, every file it opens)."""
    run = subprocess.run([sys.executable, "-X", "utf8", "-c", LOADED.format(src=str(SRC), root=str(ROOT), name=path.stem)],
                         cwd=ROOT, capture_output=True, text=True, check=True, env={**os.environ, "HOG_DATUM_SHIFT_M": "140"})
    modules, opened = json.loads(run.stdout.splitlines()[-1])
    return {Path(m) for m in modules if m and Path(m).is_relative_to(ROOT) and ".venv" not in Path(m).parts}, opened


def mentioned(files):
    """`files` and every module of the repository named on a line that imports something, in them or in what they name:
    a plain reading of the text, apart from the one shifted_runs makes."""
    seen, todo = set(), list(files)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if "import" in line:
                todo += [f for name in re.findall(r"[A-Za-z_][\w.]*", line) if (f := stages._module_file(name))]
    return seen


def world_readers(path):
    """The files through which the test module at `path` reads the world or its shift, by what loading it does and by the
    text of all it names."""
    files, opened = loaded(path)
    return {f.name for f in mentioned({path} | files) if WORLD.search(f.read_text(encoding="utf-8"))} | \
        {Path(f).name for f in opened if Path(f).name in ("data.js", "meshes.js")}


class ShiftedRunTests(unittest.TestCase):
    def test_no_module_that_reads_the_world_is_left_out(self):
        left_out = [p for p in ASSET_TESTS if not shifted_runs.judge(p)[0]]
        for path in left_out:
            with self.subTest(module=path.name):
                self.assertEqual(world_readers(path), set())

    def test_the_check_above_sees_a_module_that_reads_the_world(self):
        self.assertIn("assets_testing.py", world_readers(SRC / "test_assets_manifest.py"))

    def judged(self, source, **helpers):
        """The judgement of a test module of this source beside a copy of src's modules, with `helpers` changed or added."""
        with tempfile.TemporaryDirectory() as folder:
            for name, text in helpers.items():
                (Path(folder) / f"{name}.py").write_text(text, encoding="utf-8")
            path = Path(folder) / "test_assets_new.py"
            path.write_text(source, encoding="utf-8")
            real = stages._module_file
            with mock.patch.object(shifted_runs, "_module_file",
                                   lambda name: Path(folder) / f"{name}.py" if name in helpers else real(name)), \
                    mock.patch.object(shifted_runs, "rel", lambda f: Path(f).name):
                return shifted_runs.judge(path)

    def test_a_module_that_only_builds_and_measures_is_not_repeated(self):
        reads, why = self.judged("import numpy as np\nimport mesh_geometry\nfrom materials import code\nX = np.zeros(3), code('gold')\n")
        self.assertFalse(reads, why)
        self.assertIn("mesh_geometry.py", why)

    def test_every_way_of_reading_the_world_brings_a_module_back(self):
        test = "import unittest\n{top}\n\nclass NewTests(unittest.TestCase):\n    def test_one(self):\n        {body}\n"
        for name, top, body in (
                ("the shared fixtures", "import assets_testing as world", "world.data()"),
                ("the shared fixtures, inside a test", "", "from assets_testing import payload; payload()"),
                ("the registered world itself", "from mesh_source import load_data", "load_data()"),
                ("the shift itself", "import os", "os.environ['HOG_DATUM_SHIFT_M']"),
                ("the shift through another package", "import pathlib", "pathlib.os.getenv('HOG_DATUM_SHIFT_M')"),
                ("the world's file", "from pathlib import Path", "Path('build/data.js').read_text()"),
                ("the world's file, opened plainly", "", "open('build/data.js')"),
                ("a script run apart", "import subprocess", "subprocess.run(['python', 'src/build_meshes.py'])"),
                ("a module named by a string", "import importlib", "importlib.import_module('assets_testing')"),
                ("a module that is already loaded", "import sys", "sys.modules['assets_testing'].data()"),
                ("a patch of a module named by a string", "from unittest import mock", "mock.patch('assets_testing.SHIFT_M', 0)"),
                ("code made as it runs", "", "exec('import assets_testing')"),
                ("a package this cannot judge", "import rasterio", "rasterio"),
                ("a relative import", "from . import assets_testing", "assets_testing")):
            with self.subTest(name):
                self.assertTrue(self.judged(test.format(top=top, body=body))[0])

    def test_a_helper_that_starts_to_read_the_world_brings_its_tests_back(self):
        source = "import mesh_plants\n"
        self.assertFalse(self.judged(source, mesh_plants="import mesh_leaves\n", mesh_leaves="LEAF_M = 0.1\n")[0])
        reads, why = self.judged(source, mesh_plants="import mesh_leaves\n",
                                 mesh_leaves="def planted():\n    from mesh_source import load_data\n    return load_data()\n")
        self.assertTrue(reads)
        self.assertIn("mesh_source.py", why)

    def test_a_module_that_cannot_be_read_is_repeated(self):
        self.assertTrue(self.judged("def broken(:\n")[0])
        self.assertTrue(shifted_runs.judge(ROOT / "src" / "no_such_module.py")[0])


if __name__ == "__main__":
    unittest.main()
