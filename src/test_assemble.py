"""The modular sources must reproduce the standalone deliverable."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import assemble  # noqa: E402
import meshopt  # noqa: E402

class AssemblyTests(unittest.TestCase):
    def test_sources_reproduce_standalone_page(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "flyover.html"
            subprocess.run(
                [sys.executable, str(ROOT / "src" / "assemble.py"), str(output)],
                check=True, capture_output=True,
            )
            self.assertEqual(
                hashlib.sha256(output.read_bytes()).hexdigest(),
                hashlib.sha256((ROOT / "hogwarts-flyover.html").read_bytes()).hexdigest(),
            )
            page = output.read_text(encoding="utf-8")
            self.assertNotIn("/*__", page)
            self.assertNotIn("<!--__", page)

    def test_the_page_inlines_the_pinned_meshoptimizer_decoder(self):
        decoder = (meshopt.VENDOR / "meshopt_decoder.cjs").read_text(encoding="utf-8").strip()
        self.assertIn(f"<script>{decoder}</script>", (ROOT / "hogwarts-flyover.html").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            tampered = Path(folder) / "meshopt_decoder.cjs"
            tampered.write_text(decoder.replace("Malformed buffer data", "Malformed buffer"), encoding="utf-8")
            with mock.patch.object(meshopt, "VENDOR", Path(folder)), self.assertRaises(ValueError):
                assemble.page()

    def test_the_page_carries_every_star_of_the_table_to_within_its_packing_steps(self):
        table = json.loads((ROOT / "src" / "stars.json").read_text(encoding="utf-8"))["stars"]
        packed = json.loads(assemble.stars().removeprefix("const STARS = ").removesuffix(";"))
        n = packed["n"]
        raw = zlib.decompress(base64.b64decode(packed["b64"]))
        ra, dec = (np.frombuffer(raw, "<u2", n, k * 2 * n).astype(float) for k in (0, 1))
        mag, ci = (np.frombuffer(raw, "u1", n, 4 * n + k * n).astype(float) for k in (0, 1))
        self.assertEqual((n, len(raw)), (len(table), 6 * n))
        want = np.array([r[2:5] for r in table], float)
        turn = (ra / 65536 * 360 - want[:, 0] + 180) % 360 - 180
        self.assertLessEqual(np.abs(turn).max(), 360 / 65536 / 2 + 1e-9)
        self.assertLessEqual(np.abs(dec / 65535 * 180 - 90 - want[:, 1]).max(), 180 / 65535 / 2 + 1e-9)
        offset, scale = packed["mag"]
        self.assertLessEqual(np.abs(mag / scale + offset - want[:, 2]).max(), 0.5 / scale + 1e-9)
        known = np.array([r[5] is not None for r in table])
        self.assertTrue(np.array_equal(ci != packed["ciUnknown"], known))
        offset, scale = packed["ci"]
        colour = np.array([r[5] for r in table if r[5] is not None], float)
        self.assertLessEqual(np.abs(ci[known] / scale + offset - colour).max(), 0.5 / scale + 1e-9)


if __name__ == "__main__":
    unittest.main()
