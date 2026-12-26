"""The later books' pieces, the Durmstrang ship and Dumbledore's tomb (template_b.html LATER, decision
later-books-hidden): the page opens with them hidden, in none of its passes, and ?later=1 or __hog.later shows them in
every one. Each pass is judged on its own output, hidden and then shown: the depth pre-pass and the G-buffer on the
frame, the static and the near shadow layers on the sun term, the lake's mirror on its target and the light points on
the shaded image. A piece still in the pre-pass alone would end the march and leave a hole, so the hidden frames must
have none. The Controls dialog's box is test_ui's, the tour without their stops test_render_tour's. Each test names a
fault it must catch in tools/mutate/later.py."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import assets_testing as at  # noqa: E402
from materials import code  # noqa: E402
from pagetest import PAGE, START_TIMEOUT_MS, smoke  # noqa: E402
from render_testing import FRAME_TIMEOUT_S, MAT_GROUND, MAT_SKY, RenderTestCase  # noqa: E402

PIECES = {"ship", "tomb"}
DBG_NO_NEAR_LAYER = 16384
SETTLE_FRAMES = 12
# (eye, target), each (east, metres over the ground or water there, north): the ship as the tour's stop at it sees it, and
# the tomb as its review sheet does
VIEWS = {"ship": ((53.0, 20.0, -362.0), (-58.0, 15.0, -252.0)), "tomb": ((106.0, 2.5, -645.0), (116.7, 1.0, -653.8))}
SHOWN_SHARE = 0.01                  # of the frame at least, for a piece shown
HORIZON = -0.05                     # a ray dipping more than this can meet no sky
# the tomb's shadow, seen from straight above at an hour when the low sun reaches it over the lake: only ground whose sun
# ray meets the tomb CLEAR_M or more away counts, farther than the static layers' depth bias
SHADOW_HOUR, ABOVE_M, CLEAR_M, REACH_M = 18.0, 15.0, 2.0, 12.0
SHADED_PIXELS_MIN = 60              # of every third pixel in each row and column
SHADE_MAX, LIT_MIN = 0.3, 0.9
# the ship's mirror image, from low over the lake on its side
MIRROR_BACK_M, MIRROR_UP_M, MIRROR_BOX_M = 100.0, 6.0, 1.0
MIRRORED_MIN = 100
# the ship's lit ports, from over the lake's middle: 235 m off each covers under a pixel, so its light point shows it. From
# near, the panes draw themselves and their points fade out, and points left lit would go unseen
PORTS_HOUR, PORTS_UP_M = 21.5, 30.0
PORT_LIGHT = 40.0                   # how much redder (0-255) the brightest port shows than anything there without it
FRAME = "() => { const v = __hog.probe(0, 0), [w, h] = v.res; return [v, __hog.probeRect(0, 0, w, h)]; }"


def rays(view, x, y):
    """Unit directions of the rays through internal pixels (x, y), arrays, as render_testing.ray casts one."""
    w, h = view["res"]
    u = (2 * (x + 0.5 + view["jit"][0]) - w) / h * view["tanH"]
    v = (2 * (y + 0.5 + view["jit"][1]) - h) / h * view["tanH"]
    d = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.array(view["rot"]).reshape(3, 3)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def in_box(points, asset, margin):
    corners = at.payload_part(asset)[0].reshape(-1, 3)
    return np.all((points >= corners.min(0) - margin) & (points <= corners.max(0) + margin), axis=-1)


class LaterPiecesTests(RenderTestCase):
    async def settle(self, frames, n=SETTLE_FRAMES):
        await self.page.wait_for_function(f"__hog.frames >= {frames + n}", timeout=FRAME_TIMEOUT_S * 1000)

    async def later(self, on):
        await self.settle(await self.page.evaluate("(on) => { __hog.later(on); return __hog.frames; }", on))

    async def over(self, point):
        """(east, metres over the ground or water, north) as a world point."""
        return [point[0], await self.ground(point[0], point[2]) + point[1], point[2]]

    async def look(self, eye, target):
        await self.settle(await self.page.evaluate("([e, t]) => { __hog.view(e, t); return __hog.frames; }", [eye, target]))

    async def frame(self):
        """The view, and each internal pixel's column, row, material, distance and unit ray, one row per pixel."""
        view, rect = await self.page.evaluate(FRAME)
        w, h = view["res"]
        y, x = np.divmod(np.arange(w * h), w)
        rect = np.array(rect, float)
        return view, x, y, rect[:, 0].astype(int), rect[:, 5], rays(view, x, y)

    async def opened(self, query):
        """What a fresh page opened with `query` draws, and whether the Controls dialog's box is ticked."""
        page = await self.context.new_page()
        try:
            await page.goto(PAGE.as_uri() + query)
            await page.wait_for_function("window.__hog && (__hog.error || (__hog.ready && __hog.frames >= 10))",
                                         timeout=START_TIMEOUT_MS)
            return await page.evaluate("""() => ({ ...__hog.meshStats(), assets: __hog.groups().map((g) => g.asset),
                                                   ticked: document.getElementById("later").checked })""")
        finally:
            await page.close()

    @smoke
    async def test_the_page_opens_without_them_unless_asked(self):
        hidden, shown = await self.opened(self.QUERY), await self.opened(self.QUERY + "&later=1")
        self.assertEqual((hidden["later"], hidden["ticked"]), (False, False))
        self.assertEqual((shown["later"], shown["ticked"]), (True, True))
        self.assertEqual(set(shown["assets"]) - set(hidden["assets"]), PIECES)
        self.assertGreater(hidden["drawn"], 0)
        self.assertLess(hidden["chunks"], shown["chunks"])

    async def test_a_hidden_piece_is_in_neither_the_pre_pass_nor_the_g_buffer(self):
        for asset, (eye, target) in VIEWS.items():
            await self.look(await self.over(eye), await self.over(target))
            for on in (False, True):
                await self.later(on)
                view, _, _, mat, t, d = await self.frame()
                objects = np.isin(mat, at.build_meshes.OPAQUE_MATS)
                share = float(np.mean(objects & in_box(np.array(view["pos"]) + d * t[:, None], asset, 0.3)))
                with self.subTest(asset=asset, shown=on):
                    if on:
                        self.assertGreater(share, SHOWN_SHARE)
                    else:
                        self.assertEqual(share, 0.0)
                    self.assertEqual(int(np.sum((mat == MAT_SKY) & (d[:, 1] < HORIZON))), 0, "holes below the horizon")

    async def test_a_hidden_piece_casts_no_shadow(self):
        tris = at.payload_part("tomb")[0]
        middle = (tris.reshape(-1, 3).min(0) + tris.reshape(-1, 3).max(0)) / 2
        await self.page.evaluate("(h) => __hog.tod(h)", SHADOW_HOUR)
        sun = np.array((await self.page.evaluate("(h) => __hog.light(h)", SHADOW_HOUR))["dir"])
        await self.look([float(middle[0]), float(middle[1]) + ABOVE_M, float(middle[2]) - 0.5], [float(v) for v in middle])
        for dbg, layer in ((0, "near"), (DBG_NO_NEAR_LAYER, "static")):
            await self.page.evaluate(f"__hog.dbg({dbg})")
            for on in (False, True):
                await self.later(on)
                view, x, y, mat, t, d = await self.frame()
                ground = (mat == MAT_GROUND) & (x % 3 == 0) & (y % 3 == 0)
                points = (np.array(view["pos"]) + d * t[:, None])[ground]
                shaded = at.segment_hits(points + sun * CLEAR_M, np.tile(sun, (len(points), 1)), REACH_M, tris)
                spots = np.stack([x, y], axis=1)[ground][shaded]
                suns = await self.page.evaluate("(spots) => spots.map(([x, y]) => __hog.probeSun(x, y))", spots.tolist())
                with self.subTest(layer=layer, shown=on):
                    self.assertGreater(len(suns), SHADED_PIXELS_MIN, "too little of the tomb's shadow in view")
                    if on:
                        self.assertLess(float(np.median(suns)), SHADE_MAX)
                    else:
                        self.assertGreater(float(np.median(suns)), LIT_MIN)

    async def test_a_hidden_piece_has_no_reflection(self):
        meta = await self.page.evaluate("DATA.meta")
        ship = np.mean([meta["extras"]["ship"][k] for k in ("a", "b")], axis=0)
        out = np.array(meta["extras"]["lake_c"]) - ship
        eye = ship + out / np.linalg.norm(out) * MIRROR_BACK_M
        await self.look(await self.over((eye[0], MIRROR_UP_M, eye[1])), [float(ship[0]), meta["lake"], float(ship[1])])
        for on in (False, True):
            await self.later(on)
            view, found = await self.page.evaluate("""() => {
                const v = __hog.probe(0, 0), [w, h] = v.res, out = [];
                for (let y = 1; y < h; y += 3) for (let x = 1; x < w; x += 3) {
                  const s = __hog.probeRefl(x, y)[3];
                  if (s > 0) out.push([x, y, s]);
                }
                return [v, out]; }""")
            x, y, s = np.array(found, float).reshape(-1, 3).T
            points = np.array(view["pos"]) + rays(view, x, y) * s[:, None]
            points[:, 1] = 2 * meta["lake"] - points[:, 1]           # the mirror draws each mesh about the lake's plane
            mirrored = int(in_box(points, "ship", MIRROR_BOX_M).sum())
            with self.subTest(shown=on):
                if on:
                    self.assertGreater(mirrored, MIRRORED_MIN)
                else:
                    self.assertEqual(mirrored, 0)

    async def test_a_hidden_pieces_lights_are_out(self):
        tris, attr, _ = at.payload_part("ship")
        ports = tris[np.all(attr == code("port-glass"), axis=1)].mean(axis=1)
        self.assertGreater(len(ports), 0)
        await self.page.evaluate("(h) => __hog.tod(h)", PORTS_HOUR)
        lake = await self.page.evaluate("DATA.meta.extras.lake_c")
        await self.look(await self.over((lake[0], PORTS_UP_M, lake[1])), ports.mean(axis=0).tolist())
        points, reddest = {}, {}
        for on in (False, True):
            await self.later(on)
            view, colours, stats = await self.page.evaluate("""() => { const v = __hog.probe(0, 0), [w, h] = v.res;
                return [v, Array.from(__hog.probeColorRect(0, 0, w, h)), __hog.meshStats()]; }""")
            w, h = view["res"]
            red = 255 * np.array(colours, float).reshape(h, w, 4)[..., 0]
            c = (ports - np.array(view["pos"])) @ np.array(view["rot"]).reshape(3, 3).T
            px = np.round((c[:, 0] / c[:, 2] / view["tanH"] * h + w) / 2 - 0.5 - view["jit"][0]).astype(int)
            py = np.round((c[:, 1] / c[:, 2] / view["tanH"] * h + h) / 2 - 0.5 - view["jit"][1]).astype(int)
            seen = (c[:, 2] > 0) & (px > 0) & (px < w - 1) & (py > 0) & (py < h - 1)
            self.assertTrue(seen.any(), "no port in view")
            reddest[on] = max(float(red[j - 1:j + 2, i - 1:i + 2].max()) for i, j in zip(px[seen], py[seen]))
            points[on] = stats["lightPoints"]
            self.assertEqual(stats["lights"], points[on])
        self.assertLess(points[False], points[True])
        self.assertGreater(reddest[True], reddest[False] + PORT_LIGHT)


if __name__ == "__main__":
    unittest.main()
