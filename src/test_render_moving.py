"""Moving frames: what the temporal filter and the thin parts' widening make of a view while the camera flies on.

The filter's tests show a diagnostic payload, step the camera sideways one rendered frame at a time, read the displayed
frame the flight ends in, and let the view settle into the still it should have looked like. One frame's error depends on
which of the eight sub-pixel offsets it was drawn at (by up to 40% from flight to flight on one page), so each error is the
mean over a flight ending at each. The filter's three rules for moving detail have a debug bit each that turns them off, so a
test can measure the same flights under the plain filter."""
import json
import math
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_meshes  # noqa: E402
import mesh_thin  # noqa: E402
from materials import code  # noqa: E402
from mesh_geometry import bar, box, rod, rod_radius  # noqa: E402
from render_testing import FRAME_TIMEOUT_S, JITTER_CYCLE, SCENE, SUNLIT, WALL, RenderTestCase  # noqa: E402

DBG_WIDEN_ON = 67108864             # thin parts widen however far off (template_c.html widest)
DBG_OWN_DISTANCE = 134217728        # the history is looked up at each sample's own distance (template_b.html taaSrc)
DBG_NEVER_EASED = 268435456         # the clamp never eases
DBG_FAR_UNHELD = 536870912          # far detail counts towards the easing only as near detail does
PLAIN = DBG_OWN_DISTANCE | DBG_NEVER_EASED
IRON = code("black-iron")
SCALE = 0.5                         # the flights' internal scale, the page's floor for smoothness
FRAMES = 3 * JITTER_CYCLE + 1       # a flight, long enough for the count's full rise; one over whole cycles, so that each
                                    # of JITTER_CYCLE flights in a row ends at the next offset
SETTLED = 100                       # frames a still takes (template_c.html IDLE_N) and a few over
CLEAR_M = 60.0                      # the flights' height over the ground, which rises behind SUNLIT and would hide what they pass
# two posts, a pale and a dark, POST_AWAY_M off, passed at 15 m/s and 30 frames a second: an edge moves some 10 pixels a
# frame against the country behind it
POST_AWAY_M, POST_TALL_M, POST_STEP_M = 25.0, 12.0, 0.5
# a moving frame's mean error over the plain filter's (measured on both GPUs: 0.92 to 0.93 with the nearest distance, 1.00
# with the easing alone, and 4.2 to 4.5 with a clamp eased everywhere, a trail)
EDGE_NEAREST, EDGE_EASED = 0.97, 1.03
# uprights as the front gates', from where they stand UPRIGHTS_PX internal pixels apart: every frame then draws blotches of
# solid iron and of none, several pixels wide, which the plain clamp stamps on the history (measured on NVIDIA: 0.50 to 0.51)
UPRIGHT_M, UPRIGHT_PITCH_M, UPRIGHTS, UPRIGHT_TALL_M = 0.028, 0.135, 80, 8.0
UPRIGHTS_PX, UPRIGHTS_STEP_M = 1.03, 0.05
UPRIGHTS_EASED = 0.7
# glazing bars in a row in the sky, seen square on: whole in every row while they widen to under ROW_WIDEST_M, and no more
# of the picture than they are from where a pixel would ask three times that of them
ROW_BAR_M, ROW_PITCH_M, ROW_BARS, ROW_TALL_M, ROW_WIDEST_M = 0.08, 1.2, 12, 8.0, 0.12
SKY_M = 400.0
# a wall of dark windows as the castle's from afar, PANE_PX internal pixels across and tall and PANE_PITCH_PX apart, seen
# square on in the sky from beyond the distance the filter holds far detail from (FAR_M in template_b.html) and from nearer
PANE_PX, PANE_PITCH_PX, PANES, PANE_STEP_M = (0.7, 1.3), 3.0, (24, 12), 0.5
PANE_FAR_M, PANE_NEAR_M = 700.0, 450.0
# the share of the windows' contrast a moving frame keeps, over the share without the far rule (measured on both GPUs: 0.48
# over 0.28 from afar), and how far the two may differ from nearer, where the rule does nothing (0.57 to 0.58)
PANES_HELD, PANES_ALIKE = 1.5, 0.05

FLY = """async ([body, eye, step, n, dbg, rect, still, ms]) => {
  const cv = document.querySelector("canvas"), [x0, y0, w, h] = rect;
  const drawn = async () => {                       // the next frame the page renders, the camera's own
    const f = __hog.frames, end = performance.now() + ms;
    while (__hog.frames === f) {
      if (performance.now() > end) throw new Error("no frame");
      await new Promise((done) => requestAnimationFrame(done));
    }
  };
  const gl = cv.getContext("webgl2"), read = () => {
    const px = new Uint8Array(4 * w * h);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null); gl.readPixels(x0, y0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return Array.from(px);
  };
  await __hog.loadMeshes(body);
  __hog.dbg(dbg);
  const moving = [], offsets = [];
  for (let flight = 0; flight < %d; flight++) {
    for (let k = n - 1; k >= 0; k--) { __hog.camera(eye.map((v, a) => v - k * step[a]), 0, 0); await drawn(); }
    moving.push(read()); offsets.push(__hog.probe(0, 0).jit.join());
  }
  const scale = __hog.probe(0, 0).res[0] / cv.width;
  __hog.scale(still);
  for (let k = 0; k < %d; k++) await drawn();
  const settled = read();
  __hog.scale(scale); await drawn();
  return [moving, settled, offsets]; }""" % (JITTER_CYCLE, SETTLED)


class MovingFrameTests(RenderTestCase):
    """A solid edge stays closer to its still than under the plain filter, without a trail, bars finer than a pixel show no
    blotches, a far wall's windows keep their contrast, and bars in a row widen close by without closing up from afar."""
    QUERY = f"?t=60&pause=1&scale={SCALE}&hud=0"

    @staticmethod
    def body(*meshes):
        return json.loads(build_meshes.strip_js(build_meshes.encode_payload({"diagnostic": list(meshes)}, SCENE)))

    async def flown(self, body, eye, step, rect, dbg, still=SCALE):
        """The frames (RGB, 255 levels) that flights end in, one at each of the camera's sub-pixel offsets, and the still
        they settle into, drawn at the internal scale `still`."""
        moving, still, offsets = await self.page.evaluate(FLY, [body, eye, step, FRAMES, dbg, rect, still, FRAME_TIMEOUT_S * 1000])
        self.assertEqual(len(set(offsets)), JITTER_CYCLE, "the flights did not end at every offset")
        x, y, w, h = await self.internal(rect)
        shown = {p[0] for p in await self.page.evaluate("(r) => __hog.probeRect(...r)", [x, y, w, h])}
        self.assertTrue(shown & {WALL[0], IRON[0]}, "what the flight passes is not in the picture")
        return tuple(np.array(v, float).reshape(-1, rect[2] * rect[3], 4)[..., :3] for v in (moving, still))

    async def error(self, *flight):
        """The mean difference between the frames of `flown` and their still."""
        moving, still = await self.flown(*flight)
        return float(np.abs(moving - still).mean())

    async def kept(self, *flight):
        """The share of the scene's contrast that the frames of `flown` keep, where it stands: against a still at full
        resolution, since the clamp fades one at the flight's own."""
        moving, still = await self.flown(*flight, 1.0)
        pattern = still - still.mean(axis=1, keepdims=True)
        return float((moving * pattern).sum() / (len(moving) * (pattern ** 2).sum()))

    async def internal(self, rect):
        """A rectangle of canvas pixels as the internal pixels it covers."""
        k = await self.page.evaluate("__hog.probe(0, 0).res[0] / document.querySelector('canvas').width")
        return [int(v * k) for v in rect[:2]] + [max(int(v * k), 1) for v in rect[2:]]

    async def rect(self, wide, tall):
        """A rectangle of canvas pixels round its middle."""
        w, h = await self.page.evaluate("(() => { const c = document.querySelector('canvas'); return [c.width, c.height]; })()")
        return [(w - wide) // 2, (h - tall) // 2, wide, tall]

    async def test_a_solid_edge_stays_near_its_still_and_leaves_no_trail(self):
        x, z = SUNLIT
        y = await self.ground(x, z) + CLEAR_M
        post = lambda dx, attr: box(x + dx - 0.5, x + dx + 0.5, y - POST_TALL_M / 2, y + POST_TALL_M / 2,
                                    z + POST_AWAY_M, z + POST_AWAY_M + 1.0, attr)
        body = self.body(post(-1.5, WALL), post(1.5, IRON))
        flight = (body, [x, y, z], [POST_STEP_M, 0.0, 0.0], await self.rect(260, 100))
        plain = await self.error(*flight, PLAIN)
        for name, dbg, most in (("both rules", 0, EDGE_NEAREST), ("the nearest distance alone", DBG_NEVER_EASED, EDGE_NEAREST),
                                ("the easing alone", DBG_OWN_DISTANCE, EDGE_EASED)):
            with self.subTest(rules=name):
                self.assertLess(await self.error(*flight, dbg), most * plain)

    async def test_bars_finer_than_a_pixel_show_no_blotches(self):
        x, z = SUNLIT
        y = await self.ground(x, z) + CLEAR_M
        view = await self.centre()
        away = UPRIGHT_PITCH_M * view["res"][1] / (2 * view["tanH"] * UPRIGHTS_PX)
        bars = [bar((x + (k - UPRIGHTS / 2) * UPRIGHT_PITCH_M, y - UPRIGHT_TALL_M / 2, z + away),
                    (x + (k - UPRIGHTS / 2) * UPRIGHT_PITCH_M, y + UPRIGHT_TALL_M / 2, z + away), UPRIGHT_M, IRON)
                for k in range(UPRIGHTS)]
        flight = (self.body(*bars), [x, y, z], [UPRIGHTS_STEP_M, 0.0, 0.0], await self.rect(100, 60))
        plain = await self.error(*flight, PLAIN)
        for name, dbg in (("both rules", 0), ("the easing alone", DBG_OWN_DISTANCE)):
            with self.subTest(rules=name):
                self.assertLess(await self.error(*flight, dbg), UPRIGHTS_EASED * plain)

    async def test_far_windows_keep_their_contrast_as_the_camera_flies(self):
        x, z = SUNLIT
        eye = [x, await self.ground(x, z) + SKY_M, z]
        view = await self.centre()
        for name, away in (("far", PANE_FAR_M), ("near", PANE_NEAR_M)):
            pixel = 2 * view["tanH"] / view["res"][1] * away
            half = [(n + 1) / 2 * PANE_PITCH_PX * pixel for n in PANES]
            wall = box(x - half[0], x + half[0], eye[1] - half[1], eye[1] + half[1], z + away, z + away + 1.0, WALL)
            panes = [box(cx - PANE_PX[0] / 2 * pixel, cx + PANE_PX[0] / 2 * pixel, cy - PANE_PX[1] / 2 * pixel,
                         cy + PANE_PX[1] / 2 * pixel, z + away - 0.5, z + away, IRON)
                     for i in range(PANES[0]) for j in range(PANES[1])
                     for cx, cy in [(x + (i - (PANES[0] - 1) / 2) * PANE_PITCH_PX * pixel,
                                     eye[1] + (j - (PANES[1] - 1) / 2) * PANE_PITCH_PX * pixel)]]
            canvas = await self.page.evaluate("document.querySelector('canvas').width") / view["res"][0]
            rect = await self.rect(*(int((n - 4) * PANE_PITCH_PX * canvas) for n in PANES))
            flight = (self.body(wall, *panes), eye, [PANE_STEP_M, 0.0, 0.0], rect)
            held, unheld = await self.kept(*flight, 0), await self.kept(*flight, DBG_FAR_UNHELD)
            with self.subTest(wall=name):
                self.assertGreater(unheld, 0.0)
                if name == "far":
                    self.assertGreater(held, PANES_HELD * unheld)
                else:
                    self.assertAlmostEqual(held, unheld, delta=PANES_ALIKE)

    async def test_bars_in_a_row_widen_close_by_and_never_close_up_from_afar(self):
        x, z = SUNLIT
        eye = [x, await self.ground(x, z) + SKY_M, z]
        await self.page.evaluate("([p]) => __hog.camera(p, 0, 0)", [eye])
        view = await self.centre()
        per_m = 2 * view["tanH"] / view["res"][1] * 0.55                  # the radius a pixel asks for, per metre of depth
        half = (ROW_BARS - 1) / 2
        true = 2 * rod_radius(ROW_BAR_M) * math.cos(math.pi / mesh_thin.SIDES) / ROW_PITCH_M
        for name, radius, dbg in (("near", 0.8 * ROW_WIDEST_M, 0), ("far", 3 * ROW_WIDEST_M, 0), ("far, no limit", 3 * ROW_WIDEST_M, DBG_WIDEN_ON)):
            away = radius / per_m
            row = [rod([(x + (k - half) * ROW_PITCH_M, eye[1] - ROW_TALL_M / 2, z + away),
                        (x + (k - half) * ROW_PITCH_M, eye[1] + ROW_TALL_M / 2, z + away)], ROW_BAR_M, IRON) for k in range(ROW_BARS)]
            with mock.patch.dict(mesh_thin.POLICY, {"diagnostic": ("black-iron",)}), \
                    mock.patch.dict(mesh_thin.WIDEST_M, {"diagnostic": ROW_WIDEST_M}):
                body = self.body(*row)
            await self.page.evaluate("async ([b, d]) => { __hog.dbg(d); await __hog.loadMeshes(b); }", [body, dbg])
            w, h = view["res"]
            across = int(half * ROW_PITCH_M / away / view["tanH"] * h / 2)      # to the outer bars' middles
            tall = max(int(0.4 * ROW_TALL_M / away / view["tanH"] * h / 2), 1)
            rect = [w // 2 - across, h // 2 - tall, 2 * across, 2 * tall]
            frames = await self.each_frame("(r) => __hog.probeRect(...r).map((p) => [p[0], p[4]])", rect)
            iron = np.array(frames).reshape(len(frames), rect[3], rect[2], 2)
            iron = (iron[..., 0] == IRON[0]) & (iron[..., 1] == IRON[1])
            with self.subTest(row=name):
                if name == "near":
                    self.assertGreaterEqual(int(iron.sum(axis=2).min()), ROW_BARS - 2, "a bar missing from some row")
                elif dbg:
                    self.assertGreater(float(iron.mean()), 3 * true, "the measure cannot tell a closed row from an open one")
                else:
                    self.assertLess(float(iron.mean()), 1.5 * true)


if __name__ == "__main__":
    unittest.main()
