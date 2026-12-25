"""tools.inputs: packs, the compressed inputs whose files are checked against their pins once decoded."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from tools import inputs


def npy(array):
    file = io.BytesIO()
    np.save(file, array)
    return file.getvalue()


class PackTests(unittest.TestCase):
    """A pack `layers` of two files, in a private lock and state folder."""
    CLASSES = np.zeros((300, 400), np.uint8)
    FILES = {"build/classes.npy": npy(CLASSES), "named.json": b'{"EH": [-93.0, -80.0]}'}

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="hog-inputs-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "source"
        for rel, data in self.FILES.items():
            (self.source / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.source / rel).write_bytes(data)
        lock = self.root / "inputs.lock.json"
        lock.write_text(json.dumps({"layers": {"kind": "pack", "file": "layers.zip", "manifest": "layers.json",
                                               "about": "two layers", "obtain": "Pack them."}}), encoding="utf-8")
        (self.root / "layers.json").write_text(json.dumps(
            {rel: [len(data), hashlib.sha256(data).hexdigest()] for rel, data in self.FILES.items()}), encoding="utf-8")
        for patch in (mock.patch.dict(os.environ, {"HOG_STATE_DIR": str(self.root / "state")}),
                      mock.patch.object(inputs, "LOCK", lock), mock.patch.object(inputs, "BUILD", self.root / "build")):
            patch.start()
            self.addCleanup(patch.stop)
        self.pack = self.root / "state" / "inputs" / "layers.zip"

    def zipped(self, files):
        """A sound zip of `files` where the pack belongs, whatever the pins say."""
        self.pack.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.pack, "w", zipfile.ZIP_LZMA) as pack:
            for rel, data in files.items():
                pack.writestr(rel, data)

    def packed(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return inputs.main(["pack", "layers", str(self.source)])

    def test_a_pack_gives_back_its_files_from_its_permanent_place_in_less_space(self):
        self.assertEqual(self.packed(), 0)
        self.assertEqual(inputs.require("layers"), self.pack)
        self.assertEqual(inputs.unpack("layers"), self.FILES)
        np.testing.assert_array_equal(inputs.array("layers", "build/classes.npy"), self.CLASSES)
        self.assertLess(self.pack.stat().st_size, 0.1 * sum(map(len, self.FILES.values())))

    def test_a_changed_file_is_refused_however_it_is_packed(self):
        changed = self.CLASSES.copy()
        changed[7, 9] = 1
        self.zipped({**self.FILES, "build/classes.npy": npy(changed)})
        self.assertEqual(inputs.problems("layers", self.pack), ["changed build/classes.npy"])
        for read in (lambda: inputs.require("layers"), lambda: inputs.array("layers", "build/classes.npy")):
            with self.assertRaisesRegex(inputs.Blocked, "changed build/classes.npy"):
                read()

    def test_a_step_needs_only_the_files_it_asks_for(self):
        self.zipped({"named.json": self.FILES["named.json"]})
        self.assertEqual(inputs.unpack("layers", "named.json"), {"named.json": self.FILES["named.json"]})
        for files in (("build/classes.npy",), ()):              # no names: every file
            with self.assertRaisesRegex(inputs.Blocked, "missing build/classes.npy"):
                inputs.unpack("layers", *files)

    def test_a_damaged_pack_is_refused(self):
        self.assertEqual(self.packed(), 0)
        whole = self.pack.read_bytes()
        start = whole.index(b"named.json") + len(b"named.json")
        flipped = bytearray(whole)
        flipped[start + 12] ^= 0xFF
        for damaged in (whole[:len(whole) // 2], bytes(flipped)):
            self.pack.write_bytes(damaged)
            with self.assertRaises(inputs.Blocked):
                inputs.unpack("layers")

    def test_packing_refuses_a_file_that_differs_from_its_pin_and_keeps_the_pack_there(self):
        self.assertEqual(self.packed(), 0)
        before = self.pack.read_bytes()
        (self.source / "named.json").write_bytes(b"{}")
        self.assertEqual(self.packed(), 1)
        (self.source / "named.json").unlink()
        self.assertEqual(self.packed(), 1)
        self.assertEqual(self.pack.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
