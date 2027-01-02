"""The tour frames what its captions name: at each waypoint whose caption names an object, that object is the visible
surface over at least MIN_SHARE of the frame as the flyover shows it, so trees, terrain and buildings in front of it
count against it. Where it names a part of the castle, but for the opening's wide view of it in its setting, trees in
front of the castle cover at most TREES_AHEAD of the frame, so it reads over them. A caption that names a clearing in
the Forest names its ground within the clearing's recorded outline (meta.clearings), which, being dry ground in the
Forest, must also show more than any water in its frame; and one that names a spot the scene does not model, Sirius's
cave, is held to showing that spot: in the frame, EDGE of it inside each edge, and not hidden. A caption the test does
not know fails, so a new waypoint says what it shows. Where a view promises the castle whole above what its caption
names (the station's, tour-station-close), no part of the castle comes within TOP_CLEAR of the frame's top, so its
towers are not cut off. The path's clearance follows the ground and the trees, not the meshes, so the camera is also
kept out of every building's box. On its hops (template_c.html HOPS; decision tour-hops) the camera climbs well above
both stops and has the next in the frame all the way down, and nowhere on the tour does its speed jump. The page opens
without the later books' pieces, and its tour without the stops made to
show them (decision tour-later-stops); with them shown, those stops and the ones beside them are held to the same."""
import json
import math
from pathlib import Path
import re
import sys
from typing import NamedTuple
import unittest

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT))

import assets_testing as at  # noqa: E402
import mesh_trees  # noqa: E402
from pagetest import PAGE, PageTestCase  # noqa: E402
from tools.manifest.families.village import SHOPS  # noqa: E402
from tools.review import tour  # noqa: E402


class Clearing(NamedTuple):
    """A clearing's ground, by its decision in meta.clearings."""
    decision: str


MIN_SHARE = 0.0025                  # about a 48 px square at 1280 x 720
# a higher bar where the object must stand out from its like: the Willow is a tree among trees
MINIMUM = {"Whomping Willow": 0.01}
VILLAGE = tuple(a["id"] for a in at.scene()["assets"] if a["family"] == "village")
# what each caption names: a material wherever it shows (the castle and its towers; the lake; the forest), payload
# assets, or a clearing's ground
SUBJECTS = {
    "Hogwarts Castle": "castle", "The Lake": "lake", "Durmstrang ship": ("ship",), "Gryffindor Tower": "castle",
    "Hogsmeade station": ("station",), "North Tower": "castle", "Greenhouses": ("greenhouses-north", "greenhouses-5b"),
    "Whomping Willow": ("willow",), "Forbidden Forest": "forest", "Aragog's hollow": Clearing("aragogs-hollow"),
    "Grawp's clearing": Clearing("grawps-clearing"), "Entrance Hall": "castle",
    "West Tower (Owlery)": "castle", "Hagrid's hut": ("hut",), "Astronomy Tower": "castle",
    "Quidditch pitch": ("pitch",), "Winged-boar gates": ("gates",), "Hogsmeade": VILLAGE,
    "Hogsmeade High Street": tuple(id for id, _, _ in SHOPS),
    "Shrieking Shack": ("shrieking-shack",), "Dumbledore's tomb": ("tomb",),
}
LATER_STOPS = {"Durmstrang ship", "Dumbledore's tomb"}  # flown only while the later books' pieces are shown
SPOTS = {"Sirius's cave"}           # points of interest (meta.extras.poi) on the ground that the scene does not model
EDGE = 0.1                          # a spot lies at least this share of the frame inside each of its edges
HIDDEN = 0.05                       # and the first surface along its ray within this share of its distance
MATERIALS = {"castle": 4, "lake": 2, "forest": 3}
WIDE = {"Hogwarts Castle"}          # the opening: the castle in its setting (tour-opening-wide)
TREES_AHEAD = 0.04                  # trees nearer than the castle's nearest tenth, as a share of the frame
CASTLE_WHOLE = {"Hogsmeade station"}    # views that show the castle whole above what their caption names
TOP_CLEAR = 0.05                    # the share of the frame's height above the castle's top in them
GROUND = 1
NOT_AN_OBJECT = (0, 1, 2, 3)        # sky, ground, water and trees: an asset's box holds some of them around it
CLEAR_M = 3.0                       # how near a building's box the camera may pass
# an asset spread wider than this is many small pieces (walls, fences, bridges, track, houses), its box mostly empty
SPREAD_M = 400.0
HOP_CLIMB_M = 100.0                 # a hop's top over the higher of its two stops, at least
HOP_DOWN = 0.6                      # the share of a hop's time after which it comes down on the next stop
FOV_TAN = math.tan(math.radians(25.0))      # half the page's field of view (template_c.html FOV)
FRAME_S, JUMP_MPS = 1 / 60, 15.0    # the most the camera's velocity changes from one frame to the next
JOIN_MPS, JOIN_S = 3.0, 0.3         # ... and within JOIN_S of where a hop meets the legs beside it (1.4 m/s, measured)
GRID = """() => {
    const view = __hog.probe(0, 0), [w, h] = view.res, g = __hog.probeRect(0, 0, w, h), out = [];
    for (let y = 2; y < h; y += 4) for (let x = 2; x < w; x += 4) { const p = g[y * w + x]; out.push([x, y, p[5], p[0]]); }
    return { view, out }; }"""


def points(view, samples):
    """World points of probed (x, y, hit distance) samples, along the rays render_testing.ray gives."""
    w, h = view["res"]
    u = (2 * (samples[:, 0] + 0.5 + view["jit"][0]) - w) / h * view["tanH"]
    v = (2 * (samples[:, 1] + 0.5 + view["jit"][1]) - h) / h * view["tanH"]
    d = np.stack([u, v, np.ones_like(u)], axis=1) @ np.array(view["rot"]).reshape(3, 3)
    return np.array(view["pos"]) + d / np.linalg.norm(d, axis=1, keepdims=True) * samples[:, 2:3]


def projected(view, world):
    """The internal pixel (x, y) a world point lies at in a probed view, and its depth along the view (points
    inverted)."""
    w, h = view["res"]
    c = np.array(view["rot"], float).reshape(3, 3) @ (np.asarray(world, float) - np.asarray(view["pos"], float))
    return ((c[0] / c[2] / view["tanH"] * h + w) / 2 - 0.5 - view["jit"][0],
            (c[1] / c[2] / view["tanH"] * h + h) / 2 - 0.5 - view["jit"][1], float(c[2]))


def outline(meta, decision):
    """A clearing's outlines as recorded (meta.clearings), the islands of wood it leaves standing cut out, or None."""
    parts = [shapely.Polygon(c["outline"], c.get("islands", [])) for c in meta.get("clearings", [])
             if c["decision"] == decision]
    return shapely.union_all(parts) if parts else None


def share(frame, subject):
    """The share of the probed frame whose visible surface is `subject`: a material, payload assets, or the ground
    within an outline (a shapely geometry in east and north)."""
    samples = np.array(frame["out"], dtype=float)
    mats = samples[:, 3].astype(int)
    if isinstance(subject, str):
        return float(np.mean(mats == MATERIALS[subject]))
    p = points(frame["view"], samples)
    if isinstance(subject, shapely.Geometry):
        return float(np.mean(shapely.contains_xy(subject, p[:, 0], p[:, 2]) & (mats == GROUND)))
    inside = np.zeros(len(samples), bool)
    for asset in subject:
        corners = at.payload_part(asset)[0].reshape(-1, 3)
        inside |= np.all((p >= corners.min(0) - 0.3) & (p <= corners.max(0) + 0.3), axis=1)
    return float(np.mean(inside & ~np.isin(mats, NOT_AN_OBJECT)))


def trees_ahead(frame):
    """The share of the probed frame whose visible surface is a tree nearer than the nearest tenth of the castle in it."""
    samples = np.array(frame["out"], dtype=float)
    mats = samples[:, 3].astype(int)
    castle = samples[mats == MATERIALS["castle"], 2]
    if not castle.size:
        return 0.0
    return float(np.mean((mats == MATERIALS["forest"]) & (samples[:, 2] < np.quantile(castle, 0.1))))


class TourFramingTests(PageTestCase):
    QUERY = "?t=0&pause=1&scale=0.35&hud=0"
    OPENING_T = 0                               # the tour's start, as the flyover shows it
    JUDGED = SUBJECTS.keys() | SPOTS            # the captions whose frames the class judges

    def waypoints(self):
        return tour.waypoints(PAGE.read_text(encoding="utf-8", errors="replace"), later=self.LATER)

    async def spot(self, meta, name):
        """Where a point of interest on the ground lies in the frame, as shares of the frame's width and height (None
        behind the camera), and the distance to the first surface along its ray over the spot's (None outside the
        frame)."""
        e, n = next(x["p"] for x in meta["extras"]["poi"] if x["name"] == name)
        point = [e, await self.page.evaluate("([x, z]) => __hog.ground(x, z)[1]", [e, n]), n]
        view = await self.page.evaluate("__hog.probe(0, 0)")
        (w, h), (x, y, depth) = view["res"], projected(view, point)
        if depth <= 0:
            return None, None, None
        if not (0 <= round(x) < w and 0 <= round(y) < h):
            return x / w, y / h, None
        hit = await self.page.evaluate("([x, y]) => __hog.probe(x, y).t", [round(x), round(y)])
        return x / w, y / h, hit / float(np.linalg.norm(np.subtract(point, view["pos"])))

    async def show(self, t):
        """Puts the camera where the tour has it at t s, and waits for the frame to settle."""
        frames = await self.page.evaluate("""(t) => {
            const p = __hog.path(t);
            __hog.camera(p.pos, Math.atan2(p.fwd[0], p.fwd[2]), Math.asin(p.fwd[1]));
            return __hog.frames; }""", t)
        await self.page.wait_for_function(f"__hog.frames >= {frames + 12}", timeout=60000)

    async def test_each_captioned_object_covers_its_share_of_the_frame(self):
        wps = self.waypoints()
        _, positions = await self.page.evaluate(tour.TRACK, tour.STEP_S)
        meta = await self.page.evaluate("DATA.meta")
        for k, (w, t) in enumerate(zip(wps, tour.waypoint_times(positions, wps))):
            caption = w[6]
            if caption is None:
                continue
            with self.subTest(waypoint=k + 1, caption=caption):
                self.assertIn(caption, SUBJECTS.keys() | SPOTS, "say what this caption names")
                if caption not in self.JUDGED:
                    continue
                await self.show(t)
                if caption in SPOTS:
                    fx, fy, seen = await self.spot(meta, caption)
                    self.assertIsNotNone(fx, f"{caption} lies behind the camera at {t:.0f} s")
                    self.assertTrue(EDGE <= fx <= 1 - EDGE and EDGE <= fy <= 1 - EDGE,
                                    f"{caption} lies at ({fx:.2f}, {fy:.2f}) of the frame at {t:.0f} s")
                    self.assertGreaterEqual(seen, 1 - HIDDEN, f"something nearer hides {caption} at {t:.0f} s")
                    continue
                subject = SUBJECTS[caption]
                if isinstance(subject, Clearing):
                    subject = outline(meta, subject.decision)
                    self.assertIsNotNone(subject, f"no clearing is recorded for {caption}")
                frame = await self.page.evaluate(GRID)
                got, least = share(frame, subject), MINIMUM.get(caption, MIN_SHARE)
                self.assertGreaterEqual(got, least, f"{caption} covers {100 * got:.2f} % of the frame at {t:.0f} s")
                if SUBJECTS[caption] == "castle" and caption not in WIDE:
                    ahead = trees_ahead(frame)
                    self.assertLessEqual(ahead, TREES_AHEAD, f"trees in front of the castle cover {100 * ahead:.1f} %"
                                                             f" of {caption}'s frame at {t:.0f} s")
                if isinstance(SUBJECTS[caption], Clearing):     # dry ground in the Forest, not a loch beside it
                    water = share(frame, "lake")
                    self.assertLess(water, got, f"{caption}'s frame shows more water ({100 * water:.2f} %) than its "
                                                f"ground ({100 * got:.2f} %) at {t:.0f} s")

    async def test_the_castle_above_the_station_shows_whole(self):
        wps = self.waypoints()
        _, positions = await self.page.evaluate(tour.TRACK, tour.STEP_S)
        corners = at.payload_part("castle")[0].reshape(-1, 3)
        lo, hi = corners.min(0) - 0.3, corners.max(0) + 0.3
        for k, (w, t) in enumerate(zip(wps, tour.waypoint_times(positions, wps))):
            if w[6] not in CASTLE_WHOLE:
                continue
            with self.subTest(waypoint=k + 1, caption=w[6]):
                await self.show(t)
                frame = await self.page.evaluate(GRID)
                samples = np.array(frame["out"], dtype=float)
                p = points(frame["view"], samples)
                castle = (samples[:, 3] == MATERIALS["castle"]) & np.all((p >= lo) & (p <= hi), axis=1)
                self.assertTrue(castle.any(), f"the castle does not show in {w[6]}'s frame at {t:.0f} s")
                top = samples[castle, 1].max() / frame["view"]["res"][1]     # probe rows count up from the bottom
                self.assertLessEqual(top, 1 - TOP_CLEAR, f"the castle reaches {top:.3f} of the frame's height in "
                                                         f"{w[6]}'s view at {t:.0f} s")

    async def test_the_tour_captions_the_stops_it_makes(self):
        flown = set(await self.page.evaluate("""(step) => {
            const out = new Set();
            for (let t = 0; t < __hog.total; t += step) out.add(__hog.path(t).cap);
            return [...out]; }""", tour.STEP_S))
        self.assertEqual(flown, {w[6] for w in self.waypoints()})
        self.assertEqual(flown & LATER_STOPS, LATER_STOPS if self.LATER else set())
        told = set(await self.page.evaluate("DATA.meta.extras.poi.map((p) => p.name)"))
        self.assertEqual(flown - {None} - told, set(), "the page shows no caption that its points of interest lack")

    async def hops(self):
        """[the caption of the stop a hop leaves, when it leaves it and when it reaches the next, the next's waypoint]"""
        named = json.loads(re.search(r"const HOPS = (\{.*?\});", PAGE.read_text(encoding="utf-8", errors="replace"))[1])
        wps = self.waypoints()
        _, positions = await self.page.evaluate(tour.TRACK, tour.STEP_S)
        times = tour.waypoint_times(positions, wps)
        self.assertLessEqual(named.keys(), {w[6] for w in wps})
        return [(w[6], start, end, to) for w, start, end, to in zip(wps, times, times[1:], wps[1:]) if w[6] in named]

    async def test_a_hop_climbs_and_shows_the_next_stop_all_the_way_down(self):
        for caption, start, end, to in await self.hops():
            e, n, up = to[3:6]
            with self.subTest(hop=caption):
                path = await self.page.evaluate("(ts) => ts.map((t) => __hog.path(t))", np.linspace(start, end, 81).tolist())
                heights = [p["pos"][1] for p in path]
                self.assertGreater(max(heights), max(heights[0], heights[-1]) + HOP_CLIMB_M)
                stop = np.array([e, await self.page.evaluate("([x, z]) => __hog.ground(x, z)[1]", [e, n]) + up, n])
                for p in path[int(HOP_DOWN * 80):]:
                    f = np.array(p["fwd"])
                    right = np.array([f[2], 0, -f[0]]) / math.hypot(f[0], f[2])
                    x, y, z = (float(np.dot(stop - p["pos"], a)) for a in (right, np.cross(f, right), f))
                    self.assertGreater(z, 0, "the next stop lies behind the camera")
                    self.assertLess(max(abs(x) / z * self.VIEWPORT["height"] / self.VIEWPORT["width"], abs(y) / z) / FOV_TAN, 1 - 2 * EDGE)

    async def test_the_cameras_speed_never_jumps(self):
        total, positions = await self.page.evaluate(tour.TRACK, FRAME_S)
        velocity = np.diff(np.asarray(positions, float), axis=0) / FRAME_S
        change = np.linalg.norm(np.diff(velocity, axis=0), axis=1)
        self.assertLess(change.max(), JUMP_MPS, f"at {change.argmax() * FRAME_S:.1f} s of {total:.0f}")
        at = FRAME_S * np.arange(1, len(change) + 1)        # change k is between the steps before and after sample k + 1
        for caption, *ends, _ in await self.hops():
            for t in ends:
                with self.subTest(hop=caption, second=round(t, 1)):
                    self.assertLess(change[np.abs(at - t) <= JOIN_S].max(), JOIN_MPS)

    async def test_the_camera_keeps_out_of_every_building(self):
        _, positions = await self.page.evaluate(tour.TRACK, tour.STEP_S)
        p = np.asarray(positions, float)
        for asset in at.scene()["assets"]:
            if asset["family"] == mesh_trees.FAMILY:     # the tree kit places nothing: its trees are the tree table's
                continue
            corners = at.payload_part(asset["id"])[0].reshape(-1, 3)
            lo, hi = corners.min(0), corners.max(0)
            if max(hi[0] - lo[0], hi[2] - lo[2]) > SPREAD_M:
                continue
            with self.subTest(asset=asset["id"]):
                inside = np.flatnonzero(np.all((p >= lo - CLEAR_M) & (p <= hi + CLEAR_M), axis=1)) * tour.STEP_S
                self.assertEqual(inside.size, 0, f"the camera is inside {asset['id']}'s box"
                                 + (f" from {inside[0]:.1f} s to {inside[-1]:.1f} s" if inside.size else ""))


class LaterTourFramingTests(TourFramingTests):
    """The tour with the later books' pieces shown: its stops at them and the captioned ones beside those, whose legs they
    change. Every other stop is the tour's without them."""
    QUERY = TourFramingTests.QUERY + "&later=1"
    LATER = True
    JUDGED = LATER_STOPS | {"The Lake", "Gryffindor Tower", "Shrieking Shack"}
    test_the_castle_above_the_station_shows_whole = None        # the station's frame is the same either way


if __name__ == "__main__":
    unittest.main()
