"""The night sky (frag4.glsl starLight, template_b.html skyMap, template_c.html starFrame and starLimit): the
catalogue's stars (src/stars.json) stand where an independent calculation puts them over the castle's site on 1 September
1991, turning with the hour; every star the eye could see is drawn; a star's light falls 2.512 times a magnitude and
takes its colour index's tint; none shows while the sun is less than 4 degrees down, the brightest first, the field as
the twilight ends; and the loch mirrors them."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mesh_source import load_data  # noqa: E402
from pagetest import smoke  # noqa: E402
from render_testing import FRAME_TIMEOUT_S, MAT_WATER, RenderTestCase, ray  # noqa: E402

DBG_NO_STARS = 33554432
TABLE = {r[0]: r for r in json.loads((ROOT / "src" / "stars.json").read_text(encoding="utf-8"))["stars"] if r[0]}
CATALOGUE = np.array([r[2:5] for r in TABLE.values()], float)      # right ascension, declination (J2000, degrees), V
VEGA, SHELIAK, ELTANIN = 91262, 92420, 87833                       # Hipparcos numbers
SKY_UP_M = 300.0                                                   # the camera's height over the lake, clear of the hills

# where an independent calculation puts the test's stars (Polaris, the Plough's seven, Cassiopeia's five) at the site
# at two hours BST: astropy's altitude and azimuth (degrees, the azimuth from north through east, -180 to 180) from their
# J2000 places in src/stars.json, without refraction, as tools/sky_reference.py prints them (astropy 7.2). The hour
# between them turns the sky by 15 degrees.
REFERENCE_SITE = (57.541954649253036, -5.075977649056908)
REFERENCE = {
    22.5: {
        11767: (57.4260, 1.4262),   # Polaris
        54061: (34.9826, -25.3109),   # Dubhe
        53910: (30.1329, -28.0593),   # Merak
        58001: (31.5677, -37.1149),   # Phecda
        59774: (36.0615, -37.8155),   # Megrez
        62956: (38.6215, -43.8399),   # Alioth
        65378: (40.7687, -48.7753),   # Mizar
        67301: (39.2812, -57.2782),   # Alkaid
        3179: (52.6426, 59.9405),   # Schedar
        746: (57.5520, 59.5208),   # Caph
        4427: (53.0172, 52.2173),   # Navi
        6686: (49.7294, 49.8057),   # Ruchbah
        8886: (48.9326, 42.5404),   # Segin
    },
    23.5: {
        11767: (57.6289, 1.4373),   # Polaris
        54061: (32.0309, -17.5725),   # Dubhe
        53910: (26.8871, -19.3607),   # Merak
        58001: (27.2115, -28.2288),   # Phecda
        59774: (31.5823, -29.6015),   # Megrez
        62956: (33.4623, -35.6435),   # Alioth
        65378: (35.0977, -40.5377),   # Mizar
        67301: (32.8659, -48.1283),   # Alkaid
        3179: (59.8692, 67.2824),   # Schedar
        746: (64.7122, 65.4700),   # Caph
        4427: (59.6404, 57.9968),   # Navi
        6686: (56.1719, 56.0730),   # Ruchbah
        8886: (54.6733, 48.0331),   # Segin
    },
}
# a star's spot is centred within POSITION_TOL_DEG of its reference direction, found as the centroid of the primary
# march's star light round the brightest pixel within SPOT_WINDOW internal pixels of the view's centre. On NVIDIA the
# spots lay a median 0.004 degrees from their references, Mizar's 0.027, pulled by Alcor's 0.2 degrees away. Without the
# precession from J2000 these stars would lie 0.047 (Polaris) to 0.082 degrees off
POSITION_TOL_DEG = 0.05
SPOT_WINDOW = 8
# every catalogue star in view (FIELD_MARGIN internal pixels inside the frame's edges) to FIELD_DARK's magnitude at
# FIELD_DARK's altitude and above is drawn at full dark (the sun FIELD_DARK's depression down), and to FIELD_NAUTICAL's
# at the end of nautical twilight: its pixel or one beside it carries star light. FIELD_VIEWS: where the views look
# (azimuth, altitude), over cube faces' edges of the sky map as well as their middles. On NVIDIA they held 987 and 212
# such stars, and to magnitude 5 at the end of nautical twilight about 403, all drawn; at full dark 38 of the 1,385 or so
# to 6.3, near the eye's limit after the air's dimming, were not. The counts move by a star or two with the frame's jitter
FIELD_DARK = (18.5, 6.0, 40.0)                  # the sun's depression, a star's magnitude, its altitude (degrees)
FIELD_NAUTICAL = (12.5, 4.5, 30.0)
FIELD_VIEWS = ((0.0, 45.0), (90.0, 50.0), (200.0, 60.0), (300.0, 45.0))
FIELD_MARGIN = 3
# no star is drawn with the sun DUSK_DEG down, and with it LATE_CIVIL_DEG down only stars brighter than LATE_CIVIL_MAG.
# Round Vega on NVIDIA: none to 4.5 degrees down, Vega (0.03) from 5, and Altair (0.76) and Deneb (1.25) too at 6, as
# civil twilight ends
DUSK_DEG = 3.5
LATE_CIVIL_DEG, LATE_CIVIL_MAG = 5.5, 1.6
# a star's light (summed over FLUX_WINDOW internal pixels either side of its spot's centre) falls 2.512 times a
# magnitude: Vega's over Sheliak's (at nearly one altitude) within FLUX_TOL of 10^(0.4 (V(Sheliak) - V(Vega))); and an
# orange star is redder than a white one, Eltanin's red over blue light (B-V 1.52) at least REDDER times Vega's (B-V
# 0.00). On NVIDIA: 0.996 of 10^(0.4 x 3.49), and 2.57 times
FLUX_HOUR, FLUX_WINDOW, FLUX_TOL = 23.5, 4, 0.05
REDDER = 1.8
# the loch mirrors the stars: at LOCH_HOUR, seen from LOCH_UP_M over the lake's centre looking LOCH_PITCH down to the
# north, at least LOCH_GLINTS water pixels whose reflected ray leaves the scene carry star light, which by day none
# does; and those pixels' display values (0-1, luminance) fall by at least LOCH_DIM on average with the stars off (debug
# bit 33554432). On NVIDIA: 2,400 to 2,500 pixels, falling by about 0.018
LOCH_HOUR, LOCH_DAY_HOUR, LOCH_UP_M, LOCH_PITCH = 23.5, 15.0, 30.0, -0.3
LOCH_GLINTS, LOCH_DIM = 500, 0.005


def direction(alt, az):
    a, z = math.radians(alt), math.radians(az)
    return np.array([math.sin(z) * math.cos(a), math.sin(a), math.cos(z) * math.cos(a)])


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def degrees_between(a, b):
    return math.degrees(math.acos(min(max(float(np.dot(a, b)), -1.0), 1.0)))


def pixels(view, world):
    """The internal pixel coordinates (x, y) where the view sees world directions `world` (n, 3), and whether each lies
    in front: render_testing.ray inverted."""
    w, h = view["res"]
    cam = world @ np.array(view["rot"]).reshape(3, 3).T
    front = cam[:, 2] > 1e-6
    z = np.where(front, cam[:, 2], 1.0)
    x = (cam[:, 0] / z / view["tanH"] * h + w) / 2 - 0.5 - view["jit"][0]
    y = (cam[:, 1] / z / view["tanH"] * h + h) / 2 - 0.5 - view["jit"][1]
    return x, y, front


class SkyTestCase(RenderTestCase):
    async def hour_down(self, depression):
        """The first evening hour (in steps of 36 s, from 19:00 to the slider's 23:30) with the sun `depression` degrees
        down or more."""
        hour = await self.page.evaluate("""(d) => { for (let h = 19; h <= 23.5; h += 0.01) if (__hog.light(h).el <= -d) return h;
            return null; }""", depression)
        self.assertIsNotNone(hour, f"the sun is never {depression} degrees down")
        return hour

    async def look(self, hour, alt, az, up=SKY_UP_M, dbg=0, half=None):
        """Look at (alt, az) from `up` metres over the lake's centre at `hour`; the frame's view, the stars' frame at that
        hour (rows: world = m @ J2000) and the primary march's star light (h, w, 5), as probeStars gives it, for the
        whole frame or, with `half`, the square of 2 * half + 1 internal pixels round its centre (the view then gives
        that square's origin as `at`)."""
        lake = await self.page.evaluate("DATA.meta.extras.lake_c")
        eye = [lake[0], await self.ground(*lake) + up, lake[1]]
        frames = await self.page.evaluate("([h, p, y, q, d]) => { __hog.tod(h); __hog.dbg(d); __hog.camera(p, y, q); return __hog.frames; }",
                                          [hour, eye, math.radians(az), math.radians(alt), dbg])
        await self.page.wait_for_function(f"__hog.frames >= {frames + 4}", timeout=FRAME_TIMEOUT_S * 1000)
        view, frame, star = await self.page.evaluate("""([h, half]) => { const v = __hog.probe(0, 0), [w, hh] = v.res, L = __hog.light(h);
            const at = half === null ? [0, 0] : [(w >> 1) - half, (hh >> 1) - half], n = half === null ? [w, hh] : [2 * half + 1, 2 * half + 1];
            return [{ ...v, at, size: n }, Array.from(L.starRot), Array.from(__hog.probeStars(at[0], at[1], n[0], n[1]))]; }""", [hour, half])
        w, h = view["size"]
        return view, np.array(frame).reshape(3, 3), np.array(star, float).reshape(h, w, 5)

    async def frame_at(self, hour):
        return np.array(await self.page.evaluate("(h) => Array.from(__hog.light(h).starRot)", hour)).reshape(3, 3)

    @staticmethod
    def in_view(view, frame, alt_min, mag_max, margin=FIELD_MARGIN):
        """The catalogue's stars in the view to `mag_max` at `alt_min` and above, `margin` pixels inside its edges:
        (x, y, V) by the page's frame."""
        world = unit(CATALOGUE[:, 0], CATALOGUE[:, 1]) @ frame.T
        x, y, front = pixels(view, world)
        w, h = view["res"]
        keep = (front & (CATALOGUE[:, 2] <= mag_max) & (np.degrees(np.arcsin(world[:, 1])) >= alt_min)
                & (x >= margin) & (y >= margin) & (x <= w - 1 - margin) & (y <= h - 1 - margin))
        return np.stack([x[keep], y[keep], CATALOGUE[keep, 2]], axis=-1)

    @staticmethod
    def drawn(star, x, y):
        """Whether pixel (x, y) or one beside it carries star light."""
        lit = star[..., 2:].sum(axis=-1) > 0
        i, j = int(round(y)), int(round(x))
        return bool(lit[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any())


class StarPositionTests(SkyTestCase):
    QUERY = "?t=60&pause=1&scale=1&hud=0"           # an internal pixel 0.074 degrees across

    async def offset(self, hour, hip):
        """Degrees between a star's reference direction and its spot's centre, the view looking at the reference."""
        alt, az = REFERENCE[hour][hip]
        view, _, star = await self.look(hour, alt, az, half=SPOT_WINDOW)
        light = star[..., 2:].sum(axis=-1)
        self.assertGreater(light.max(), 0.0, "no star light near the reference")
        i, j = np.unravel_index(np.argmax(light), light.shape)
        i0, i1, j0, j1 = max(i - 2, 0), min(i + 3, light.shape[0]), max(j - 2, 0), min(j + 3, light.shape[1])
        ys, xs = np.mgrid[i0:i1, j0:j1]
        win = light[i0:i1, j0:j1]
        cx, cy = (xs * win).sum() / win.sum(), (ys * win).sum() / win.sum()
        return degrees_between(ray(view, view["at"][0] + cx, view["at"][1] + cy)[1], direction(alt, az))

    def test_the_reference_is_for_the_scenes_site(self):
        self.assertEqual(tuple(load_data()["meta"]["extras"]["castle_ll"]), REFERENCE_SITE)

    @smoke
    async def test_the_stars_stand_where_an_independent_calculation_puts_them(self):
        for hour, stars in REFERENCE.items():
            for hip in stars:
                with self.subTest(hour=hour, hip=hip):
                    self.assertLess(await self.offset(hour, hip), POSITION_TOL_DEG)


class StarFieldTests(SkyTestCase):
    async def missing(self, depression, mag_max, alt_min):
        """The catalogue's stars to `mag_max` at `alt_min` and above, in each of FIELD_VIEWS with the sun `depression`
        degrees down, that no star light marks: (view's azimuth, altitude, V)."""
        hour = await self.hour_down(depression)
        out, seen = [], 0
        for az, alt in FIELD_VIEWS:
            view, frame, star = await self.look(hour, alt, az)
            stars = self.in_view(view, frame, alt_min, mag_max)
            seen += len(stars)
            out += [(az, alt, round(float(m), 2)) for x, y, m in stars if not self.drawn(star, x, y)]
        self.assertGreater(seen, 0, "no catalogue star in the views")
        return out

    async def test_every_star_the_eye_could_see_at_full_dark_is_drawn(self):
        self.assertEqual(await self.missing(*FIELD_DARK), [])

    async def test_the_end_of_nautical_twilight_shows_the_stars_most_people_see(self):
        self.assertEqual(await self.missing(*FIELD_NAUTICAL), [])


class TwilightTests(SkyTestCase):
    async def at_vega(self, depression):
        """Vega's quarter of the sky, the view centred 10 degrees under it, with the sun `depression` degrees down."""
        hour = await self.hour_down(depression)
        world = await self.frame_at(hour) @ unit(*TABLE[VEGA][2:4])
        return await self.look(hour, math.degrees(math.asin(world[1])) - 10.0, math.degrees(math.atan2(world[0], world[2])))

    async def test_no_star_shows_while_the_sun_is_less_than_four_degrees_down(self):
        _, _, star = await self.at_vega(DUSK_DEG)
        self.assertEqual(float(star[..., 2:].max()), 0.0)

    async def test_late_civil_twilight_shows_only_the_brightest_stars(self):
        view, frame, star = await self.at_vega(LATE_CIVIL_DEG)
        light = star[..., 2:].sum(axis=-1)
        spots, n = ndi.label(light > 0)
        self.assertGreater(n, 0, "no star drawn")
        bright = self.in_view(view, frame, -90.0, LATE_CIVIL_MAG, margin=-SPOT_WINDOW)
        for y, x in ndi.center_of_mass(light, spots, range(1, n + 1)):
            with self.subTest(at=(round(x), round(y))):
                self.assertTrue(len(bright) and np.hypot(bright[:, 0] - x, bright[:, 1] - y).min() < 2.0,
                                "a star fainter than the late twilight shows is drawn")


class StarLookTests(SkyTestCase):
    QUERY = "?t=60&pause=1&scale=1&hud=0"

    async def light(self, hip, hour=FLUX_HOUR):
        """A star's light (r, g, b), summed over its spot, the view looking at it."""
        world = await self.frame_at(hour) @ unit(*TABLE[hip][2:4])
        _, _, star = await self.look(hour, math.degrees(math.asin(world[1])), math.degrees(math.atan2(world[0], world[2])),
                                     half=FLUX_WINDOW)
        return star[..., 2:].sum(axis=(0, 1))

    async def test_a_stars_light_falls_two_and_a_half_times_a_magnitude(self):
        vega, sheliak = (await self.light(VEGA)).sum(), (await self.light(SHELIAK)).sum()
        want = 10 ** (0.4 * (TABLE[SHELIAK][4] - TABLE[VEGA][4]))
        self.assertLess(abs(vega / sheliak / want - 1), FLUX_TOL, f"Vega over Sheliak {vega / sheliak:.2f}, want {want:.2f}")

    async def test_an_orange_star_is_redder_than_a_white_one(self):
        vega, eltanin = await self.light(VEGA), await self.light(ELTANIN)
        self.assertGreater((eltanin[0] / eltanin[2]) / (vega[0] / vega[2]), REDDER)


class LochTests(SkyTestCase):
    async def glints(self, hour, dbg=0):
        """The water pixels whose reflected ray leaves the scene carrying star light, and every pixel's display luminance."""
        lake = await self.page.evaluate("DATA.meta.extras.lake_c")
        frames = await self.page.evaluate("([h, p, q, d]) => { __hog.tod(h); __hog.dbg(d); __hog.camera(p, 0, q); return __hog.frames; }",
                                          [hour, [lake[0], await self.ground(*lake) + LOCH_UP_M, lake[1]], LOCH_PITCH, dbg])
        await self.page.wait_for_function(f"__hog.frames >= {frames + 4}", timeout=FRAME_TIMEOUT_S * 1000)
        star, colour = await self.page.evaluate("""() => { const [w, h] = __hog.probe(0, 0).res;
            return [Array.from(__hog.probeStars(0, 0, w, h)), Array.from(__hog.probeColorRect(0, 0, w, h))]; }""")
        star, colour = np.array(star, float).reshape(-1, 5), np.array(colour, float).reshape(-1, 4)
        water = (star[:, 0] == MAT_WATER) & (star[:, 1] == 0)
        return water & (star[:, 2:].sum(axis=-1) > 0), colour[:, :3] @ np.array([0.2126, 0.7152, 0.0722])

    async def test_the_loch_mirrors_the_stars(self):
        lit, shown = await self.glints(LOCH_HOUR)
        self.assertGreaterEqual(int(lit.sum()), LOCH_GLINTS)
        _, dark = await self.glints(LOCH_HOUR, DBG_NO_STARS)
        self.assertGreater(float((shown[lit] - dark[lit]).mean()), LOCH_DIM)
        lit, _ = await self.glints(LOCH_DAY_HOUR)
        self.assertEqual(int(lit.sum()), 0)
