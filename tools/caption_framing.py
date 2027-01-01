"""Whether what each tour caption names can be seen while the caption shows (issue #18), from the scene's data and the
tour's own camera path, on the CPU with nothing drawn. It says nothing of light, haze or colour, which can still lose a
subject that is in view.

    python -X utf8 -m tools.caption_framing [--template template_c.html] [--later] [--only CAPTION ...] [--json OUT]

The camera, the captions' timing and the field of view come from the page's own code (tools/tour_path.mjs, which needs
Node), so another version of the path is judged by naming its template_c.html. What a caption names is
canon_parts.CAPTIONS'.

At each moment points are drawn from the subject's surface in proportion to the angle they fill from the camera, and those
that the subject itself hides are dropped: what is left is its OUTLINE, as it would show with nothing before it. From them
come the share of the outline on screen, the share of that which the ground, a building, a tree or the caption's own text
hides, the share of the frame that the rest covers, and where its middle lies. LIMITS says how much of each will do.

Trees are known by the shapes of their crowns, so each moment is judged three times: with every line that meets a crown's
round clear, with every one hidden, and, for the result, with those hidden that pass through CORE of a crown's drawn
shape. A result is `sure` when the three agree. It is `close` when limits a tenth looser or tighter would turn it."""

import argparse
import collections
import functools
import json
import math
import subprocess
import sys
from typing import NamedTuple

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools import locks
from tools.paths import ROOT, write_atomic

STEP_S = 0.5
TRACK_S = 0.1  # the spacing of the path's samples, which places the captions' starts and ends
WIDTH, HEIGHT = 1280, 720
FADE_S = 0.6  # template.html #cap
POINTS = 500  # drawn from a subject's surface at each moment, or twice that where it has a far side that will not show
FACE_M = 6.0  # longer triangles are cut up, so that each fills a small angle
OWN_M = 0.002  # a subject's point is behind the subject's own surface by more than this
RELIEF_M = 0.6  # what stands this little before a castle part (its glass, a string course) is the part's
CORE = 0.7
CANOPY_M = 12.0  # the Forest's surface over its ground: its trees are 8 to 21 m high (frag1.glsl treeH)
HILLSIDE_M = 100.0  # the patch round a spot
KNOWN_TREES_M = G.PLANTATIONS_FROM_M
TILE_M = 250.0
ESTIMATES = ("best", "clear", "hidden")  # how a line that meets a tree's round is counted


# ---------------------------------------------------------------- the limits
class Limits(NamedTuple):
    """What a moment needs to be good. Fixed on 30 December 2026 before the first run, each number by a reviewer who was
    told no results."""

    on: float | None  # the least share of the outline on screen
    hidden: float  # the most of that which may be hidden
    size: float | None  # the least share of the frame
    edge: float  # how far inside each edge of the frame the middle of what shows must lie


OBJECT = Limits(0.50, 0.50, 0.005, 0.10)
WIDE_PLACE = Limits(None, 0.70, 0.05, 0.05)
PLACE = WIDE_PLACE._replace(size=0.02)
SPOT = Limits(None, 0.50, None, 0.25)  # its middle is the spot itself
LIMITS = {
    "Whomping Willow": OBJECT._replace(size=0.01),  # a tree among trees
    "The Lake": WIDE_PLACE,
    "Forbidden Forest": WIDE_PLACE,
    "Hogsmeade": WIDE_PLACE,
    "Aragog's hollow": PLACE,
    "Grawp's clearing": PLACE,
    "Hogsmeade High Street": PLACE,
    "Quidditch pitch": PLACE,
    "Sirius's cave": SPOT,
}
FILLS = 0.10  # a subject that covers this much of the frame may run off it
GOOD_SHARE, BAD_RUN_S = 0.60, 5.0  # of the caption's time


# ---------------------------------------------------------------- the tour
class Tour(NamedTuple):
    total: float
    fov: float
    stops: list  # (time, caption)
    notes: dict
    eye: np.ndarray  # every TRACK_S
    ahead: np.ndarray
    caption: list  # the name the tour asks the page to show, or None
    shown: list  # the name the page shows then: None too where it has no text for the one asked

    def at(self, t):
        return int(round((t % self.total) / TRACK_S)) % len(self.caption)


def tour(template=None, later=False):
    """The tour that a template_c.html flies, by the page's own code."""
    ask = {
        "src": str(ROOT / "src"),
        "data": str(ROOT / "build" / "data.js"),
        "step": TRACK_S,
        "later": later,
        **({"template": str(template)} if template else {}),
    }
    ran = subprocess.run(
        ["node", str(ROOT / "tools" / "tour_path.mjs"), json.dumps(ask)], capture_output=True, encoding="utf-8"
    )
    if ran.returncode:
        raise RuntimeError(f"tour_path.mjs failed:\n{ran.stderr}")
    got = json.loads(ran.stdout)
    flown = np.array([s[:6] for s in got["samples"]], float)
    stops = [(t, w[6]) for t, w in zip(got["starts"], got["stops"])]
    asked, shown = ([s[k] for s in got["samples"]] for k in (6, 7))
    return Tour(got["total"], got["fov"], stops, got["notes"], flown[:, :3], flown[:, 3:], asked, shown)


class Showing(NamedTuple):
    """One unbroken showing of a caption: from when it has faded in to when it starts to fade out, and the legs before and
    after its stops. A showing across the lap's end runs past the tour's length."""

    caption: str
    start: float
    end: float
    before: float
    after: float
    appears: bool  # whether the page has text to show for it


def showings(flight):
    n, cap = len(flight.caption), flight.caption
    firsts = [k for k in range(n) if cap[k] != cap[k - 1]]
    out = []
    for a, b in zip(firsts, firsts[1:] + [firsts[0] + n]):
        if cap[a] is None:
            continue
        start, end = a * TRACK_S, b * TRACK_S
        laps = [(t + lap * flight.total, w) for lap in (-1, 0, 1, 2) for t, w in flight.stops]
        own = [k for k, (t, w) in enumerate(laps) if w == cap[a] and start - 1.0 <= t < end + 1.0]
        if not own:
            raise ValueError(f"{cap[a]} shows from {start:.1f} s to {end:.1f} s, away from its stop")
        out.append(
            Showing(
                cap[a],
                start + (FADE_S if cap[a - 1] is None else 0.0),
                end,
                min(laps[own[0] - 1][0], start),
                max(laps[own[-1] + 1][0], end),
                flight.shown[a] == cap[a],
            )
        )
    return out


@functools.lru_cache(maxsize=None)
def caption_box(name, note):
    """The caption's box on a WIDTH x HEIGHT page (template.html #cap), as (left, top, right, bottom) pixels."""
    from PIL import ImageFont

    wide = max(
        ImageFont.truetype(font, size).getlength(text)
        for font, size, text in (("georgiab.ttf", 18, name), ("segoeui.ttf", 13, note))
    )
    most = 0.52 * WIDTH
    high = 18 * 1.2 + 13 * 1.35 * math.ceil(wide / most)
    return 22.0, HEIGHT - 104.0 - high, 22.0 + min(wide, most), HEIGHT - 104.0


# ---------------------------------------------------------------- what a caption names, as surfaces
class Faces(NamedTuple):
    """Small flat faces: triangles, or parallelograms where `square`."""

    corner: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    square: np.ndarray
    two_sided: np.ndarray

    @property
    def normal(self):
        """Their normals, as long as their areas."""
        return np.cross(self.e1, self.e2) * np.where(self.square, 1.0, 0.5)[:, None]

    @property
    def middle(self):
        return self.corner + (self.e1 + self.e2) * np.where(self.square, 0.5, 1 / 3)[:, None]


def joined(*some):
    return Faces(*(np.concatenate(v) for v in zip(*some)))


def of_tris(tris, longest=FACE_M):
    tris = np.asarray(tris, float)
    while True:
        side = np.linalg.norm(tris - np.roll(tris, -1, axis=1), axis=2)
        long = side.max(axis=1) > longest
        if not long.any():
            break
        turn = (np.argmax(side[long], axis=1)[:, None] + np.arange(3)) % 3
        a, b, c = np.moveaxis(np.take_along_axis(tris[long], turn[:, :, None], axis=1), 1, 0)
        m = (a + b) / 2
        tris = np.concatenate([tris[~long], np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    flag = np.ones(len(tris), bool)
    return Faces(tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0], ~flag, flag)


def of_ground(height, plan, side):
    """Squares of ground `side` across about points in plan, sloping as `height` does."""
    x, z = np.asarray(plan, float).T
    y, zero, h = height(x, z), np.zeros(len(x)), side / 2
    east = np.column_stack([np.full(len(x), side), height(x + h, z) - height(x - h, z), zero])
    north = np.column_stack([zero, height(x, z + h) - height(x, z - h), np.full(len(x), side)])
    flag = np.zeros(len(x), bool)
    # north x east points up
    return Faces(np.column_stack([x, y, z]) - (east + north) / 2, north, east, ~flag, flag)


def within(shape, side):
    """Points `side` apart that fill a shape in plan."""
    import shapely

    x0, z0, x1, z1 = shape.bounds
    x, z = np.meshgrid(np.arange(x0 + side / 2, x1, side), np.arange(z0 + side / 2, z1, side))
    keep = shapely.contains_xy(shape, x, z)
    return np.column_stack([x[keep], z[keep]])


class Subject(NamedTuple):
    """One thing to see. Its `own` tris hide themselves, which costs it nothing; `assets` are wholly its own, so they do not
    hide it otherwise, and one it is `part` of hides it only from RELIEF_M before it. What stands under the `rest` of that
    one's roofs is indoors, where no visitor could see it, and is no part of the outline."""

    name: str
    faces: Faces
    own: object = None  # a Solid
    assets: tuple = ()
    part: str = ""
    rest: object = None  # a Solid
    forest: bool = False  # the Forest, which its own trees do not hide
    spot: np.ndarray = None


def _of(name, tris, **kw):
    return Subject(name, of_tris(tris), S.Solid(tris), **kw)


def _part(world, name, tris, asset):
    """A part of a building, and the rest of it."""
    whole = world.payload_part(asset)[0]
    rows = lambda v: np.ascontiguousarray(v.reshape(len(v), 9)).view(f"V{9 * v.itemsize}").ravel()  # noqa: E731
    return _of(name, tris, part=asset, rest=S.Solid(whole[~np.isin(rows(whole), rows(tris))]))


def _lake(world):
    f, wet, y = G._local(world), G.lake_water(world), float(world.data()["meta"]["lake"])
    side = float(f["grid"].texel_size()[0])
    plan = np.column_stack([f["E"][wet], f["N"][wet]])
    return Subject("The Lake", of_ground(lambda x, z: np.full(np.shape(x), y), plan, side))


def _bed(world):
    page = world.page_ground()
    return lambda x, z: page(x, z)[0]


def _forest(world):
    grid, body = P.forest_body(world)
    bed = _bed(world)
    plan = np.column_stack(grid.to_world(*np.nonzero(body)))
    faces = of_ground(lambda x, z: bed(x, z) + CANOPY_M, plan, float(grid.texel_size()[0]))
    return Subject("Forbidden Forest", faces, forest=True)


def _village(world):
    tris = np.concatenate([world.payload_part(a)[0] for a in P.village_assets()])
    return _of("Hogsmeade", tris[P.village_near(world, tris.mean(axis=1))], assets=P.village_assets())


def _high_street(world):
    shops = P.high_street_shops(world)
    tris = np.concatenate([world.payload_part(a)[0] for a in shops])
    street = of_ground(_bed(world), within(G.high_street(world).line.buffer(P.HIGH_STREET_HALF_M), 1.0), 1.0)
    return Subject("Hogsmeade High Street", joined(of_tris(tris), street), S.Solid(tris), shops)


def _cave(world):
    import shapely

    at, bed = P.cave_at(world), _bed(world)
    faces = of_ground(bed, within(shapely.Point(*at).buffer(HILLSIDE_M), 4.0), 4.0)
    return Subject("the hillside of Sirius's cave", faces, spot=np.array([at[0], bed(*at), at[1]]))


PLACES = {
    "The Lake": _lake,
    "Forbidden Forest": _forest,
    "Hogsmeade": _village,
    "Hogsmeade High Street": _high_street,
    "Sirius's cave": _cave,
}


WITH = {"Hogsmeade station": ("train",)}  # what else a caption's text names: the Express


@functools.lru_cache(maxsize=None)
def subjects(world, caption):
    """What a caption names, each part on its own where it names two: all of them must show."""
    s = P.CAPTIONS[caption]
    if caption in PLACES:
        return (PLACES[caption](world),)
    if s.clearing:
        return (Subject(caption, of_ground(_bed(world), within(G.clearing(world, s.clearing), 1.0), 1.0)),)
    if s.assets:
        assets = s.assets + WITH.get(caption, ())
        return (_of(caption, np.concatenate([world.payload_part(a)[0] for a in assets]), assets=assets),)
    if not (s.towers or s.wings):
        raise ValueError(f"no surface is known for {caption}")
    return (
        *(_part(world, t, P.tower_tris(world, t), "castle") for t in s.towers),
        *(_part(world, w, P.wing_tris(world, w), "castle") for w in s.wings),
    )


# ---------------------------------------------------------------- the trees
class Crowns(NamedTuple):
    rounds: S.Rounds
    height: np.ndarray
    conifer: np.ndarray

    def only(self, keep):
        return Crowns(S.Rounds(*(v[keep] for v in self.rounds)), self.height[keep], self.conifer[keep])

    def about(self, a, b):
        """Those whose rounds stand in the box about some lines."""
        ends = np.concatenate([a, b])[:, [0, 2]]
        reach = self.rounds.radius.max(initial=0.0)
        return self.only(
            ((self.rounds.at >= ends.min(axis=0) - reach) & (self.rounds.at <= ends.max(axis=0) + reach)).all(axis=1)
        )

    def met(self, a, b):
        """(whether the line from a to b meets a tree's round, whether it passes through CORE of a crown's shape)."""
        top = self.rounds.top.max(initial=-np.inf)
        if min(a[1], b[1]) > top:
            return False, False
        # only its stretch below the highest tree, and the trees in the box about that, need looking at
        high, low = (a, b) if a[1] > b[1] else (b, a)
        if high[1] > top:
            high = low + (top - low[1]) / (high[1] - low[1]) * (high - low)
        lo, hi = np.minimum(high, low)[[0, 2]], np.maximum(high, low)[[0, 2]]
        reach = self.rounds.radius.max()
        near = np.flatnonzero(((self.rounds.at >= lo - reach) & (self.rounds.at <= hi + reach)).all(axis=1))
        k = near[S.Rounds(*(v[near] for v in self.rounds)).crossed(high, low)]
        return bool(len(k)), bool(len(k)) and self._core(k, high, low)

    def _core(self, k, a, b, count=25):
        """frag1.glsl treeSD's crowns: a conifer's is a cone from 0.12 of its height up, another's an ellipsoid, 0.36 of
        it from its middle to its top. Each is drawn in towards its own middle by CORE."""
        radius, high, foot = self.rounds.radius[k], self.height[k], self.rounds.foot[k] + 0.5
        d, rel = b - a, a[[0, 2]] - self.rounds.at[k]
        flat = d[[0, 2]]
        nearest, reach = -(rel @ flat), np.sqrt(flat @ flat) * radius
        t = np.clip((nearest[:, None] + reach[:, None] * np.linspace(-1, 1, count)) / max(flat @ flat, 1e-12), 0.0, 1.0)
        off = np.hypot(rel[:, [0]] + t * flat[0], rel[:, [1]] + t * flat[1]) / (CORE * radius[:, None])
        y = (a[1] + t * d[1] - foot[:, None]) / high[:, None]
        base = 0.12 + 0.88 * (1 - CORE) / 4  # a cone's middle is a quarter of the way up it
        cone = (y > base) & (off < 1 - (y - base) / (0.88 * CORE))
        round_ = off**2 + ((y - 0.64) / (0.36 * CORE)) ** 2 < 1
        return bool(np.where(self.conifer[k][:, None], cone, round_).any())


@functools.lru_cache(maxsize=None)
def crowns(world, forest=True):
    """Every tree the page stands within KNOWN_TREES_M of the castle, or only those outside the Forest."""
    n = math.floor(KNOWN_TREES_M / TILE_M)
    tiles = [
        (np.array([i, j]) * TILE_M, np.array([i + 1, j + 1]) * TILE_M)
        for i in range(-n, n)
        for j in range(-n, n)
        if math.hypot(max(abs(i), abs(i + 1)), max(abs(j), abs(j + 1))) * TILE_M <= KNOWN_TREES_M
    ]
    some = [G.standing_trees(world, lo, hi) for lo, hi in tiles]
    at, height, crown, conifer = (np.concatenate(v) for v in zip(*some))
    foot = world.page_ground()(at[:, 0], at[:, 1])[0]
    every = Crowns(S.Rounds(at, crown, foot - 0.5, foot + height), height, conifer)
    return every if forest else every.only(~P.in_forest(world, at))


# ---------------------------------------------------------------- one moment
class View(NamedTuple):
    """The page's camera: no roll, `fov` (radians) high."""

    eye: np.ndarray
    ahead: np.ndarray
    fov: float

    def place(self, points):
        """(x, y, depth): x and y run from 0 to 1 over the frame, from its left and its top."""
        f = self.ahead / np.linalg.norm(self.ahead)
        r = np.array([f[2], 0.0, -f[0]]) / math.hypot(f[0], f[2])
        c = (points - self.eye) @ np.column_stack([r, np.cross(f, r), f])
        depth = np.where(np.abs(c[:, 2]) > 1e-9, c[:, 2], 1e-9)
        tan = math.tan(self.fov / 2)
        return 0.5 + c[:, 0] / depth / tan * HEIGHT / WIDTH / 2, 0.5 - c[:, 1] / depth / tan / 2, c[:, 2]

    @property
    def frame(self):
        """The frame's area at unit depth."""
        return (2 * math.tan(self.fov / 2)) ** 2 * WIDTH / HEIGHT


def drawn(faces, eye, count, rng):
    """(points, the solid angle each stands for): drawn from faces in proportion to the angle they fill from the eye."""
    normal = faces.normal

    def angle(p, n):
        v = p - eye
        toward = -np.einsum("ij,ij->i", v, n)
        return toward / np.maximum(np.linalg.norm(v, axis=1), 1e-6) ** 3

    w = angle(faces.middle, normal)
    w = np.where(faces.two_sided, np.abs(w), np.maximum(w, 0.0))
    total = np.cumsum(w)
    if total[-1] <= 0:
        return np.zeros((0, 3)), np.zeros(0)
    k = np.minimum(np.searchsorted(total, (np.arange(count) + rng.random(count)) / count * total[-1]), len(w) - 1)
    u, v = rng.random((2, count))
    fold = ~faces.square[k] & (u + v > 1)
    u, v = np.where(fold, 1 - u, u), np.where(fold, 1 - v, v)
    p = faces.corner[k] + u[:, None] * faces.e1[k] + v[:, None] * faces.e2[k]
    return p, total[-1] / count * np.abs(angle(p, normal[k])) / np.maximum(w[k], 1e-300)


def lines(world, subject, eye, points, extra=()):
    """For each point of a subject: BLOCKED, or CLEAR, or, of those that meet a tree's round, UNSURE; and whether the line
    passes through a crown's core."""
    way = points - eye
    far = np.linalg.norm(way, axis=1)
    a, b = np.broadcast_to(eye, points.shape) + S.START_M * way / far[:, None], points - S.STOP_M * way / far[:, None]
    bed = _bed(world)
    out = np.zeros(len(points), int)
    near = far < 300.0
    for some, step in ((near, 1.0), (~near, 2.0)):
        if some.any():
            out[some] = S.over_ground(bed, a[some], b[some], step=step)
    out[out == S.UNSURE] = S.CLEAR  # grazing the ground, whose own detail is finer than this
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    solids = [(s, S.solid(world, s)) for s in S.assets(world) if s not in subject.assets] + [("", s) for s in extra]
    for asset, solid in solids:
        spare = (RELIEF_M if asset and asset == subject.part else 0.0) / far
        for k in np.flatnonzero((out != S.BLOCKED) & (hi >= solid.lo).all(axis=1) & (lo <= solid.hi).all(axis=1)):
            if solid.first(a[k], b[k]) < 1.0 - spare[k]:
                out[k] = S.BLOCKED
    core = np.zeros(len(points), bool)
    left = np.flatnonzero(out != S.BLOCKED)
    if len(left):
        trees = crowns(world, forest=not subject.forest).about(a[left], b[left])
        for k in left:
            met, core[k] = trees.met(a[k], b[k])
            if met or _past_known_trees(bed, a[k], b[k]):
                out[k] = S.UNSURE
    return out, core


def _past_known_trees(bed, a, b, end=50.0):
    """Whether a line runs lower than a tree's top over ground whose trees are not known."""
    if max(np.hypot(*a[[0, 2]]), np.hypot(*b[[0, 2]])) < KNOWN_TREES_M - 2 * TILE_M:
        return False
    far = np.linalg.norm(b - a)
    p = a + np.arange(10.0, max(far - end, 10.1), 10.0)[:, None] / far * (b - a)
    p = p[np.hypot(p[:, 0], p[:, 2]) > KNOWN_TREES_M - 2 * TILE_M]
    return bool(len(p)) and bool((p[:, 1] - bed(p[:, 0], p[:, 2]) < S.TALLEST_M).any())


class Seen(NamedTuple):
    on: float  # the share of the outline on screen
    hidden: float  # the share of that which is hidden
    size: float  # the share of the frame that shows it
    x: float  # the middle of what shows, or of a spot, from 0 to 1 over the frame
    y: float


def see(world, subject, view, box=None, extra=(), seed=0):
    """What shows of a subject at one moment: {estimate: Seen}. `box` is the caption's, in pixels; `extra` are Solids that
    stand in the scene as well."""
    count = POINTS if subject.own is None else 2 * POINTS
    points, angle = drawn(subject.faces, view.eye, count, np.random.default_rng(seed))
    if subject.own is not None and len(points):
        way = points - view.eye
        far = np.linalg.norm(way, axis=1)
        ends = points + way * (OWN_M / far)[:, None]
        first = np.array([subject.own.first(view.eye, e) for e in ends]) * (far + OWN_M)
        # what stands below the ground is no part of the outline
        keep = (first > far - OWN_M) & (points[:, 1] > _bed(world)(points[:, 0], points[:, 2]) - 0.05)
        if subject.rest is not None:
            off = points + RELIEF_M * (view.eye - points) / far[:, None]
            sky = off.copy()
            sky[:, 1] = max(subject.rest.hi[1], off[:, 1].max()) + 1.0
            for k in np.flatnonzero(keep):
                keep[k] = not subject.rest.crossed(off[k], sky[k])
        points, angle = points[keep], angle[keep]
    x, y, depth = view.place(points)
    on = (depth > 0) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
    share = float(angle[on].sum() / angle.sum()) if len(angle) else 0.0
    points, x, y, depth, angle = points[on], x[on], y[on], depth[on], angle[on]
    area = angle / (depth / np.linalg.norm(points - view.eye, axis=1)) ** 3 / view.frame
    state, core = lines(world, subject, view.eye, points, extra) if len(points) else (np.zeros(0, int), np.zeros(0, bool))
    clear = state != S.BLOCKED
    if box:
        px, py = x * WIDTH, y * HEIGHT
        clear &= ~((px >= box[0]) & (px <= box[2]) & (py >= box[1]) & (py <= box[3]))
    shows = {"best": clear & ~core, "clear": clear, "hidden": clear & (state == S.CLEAR)}
    out = {}
    for estimate, some in shows.items():
        size = float(area[some].sum())
        mid = (np.nan, np.nan) if size <= 0 else (np.average(v[some], weights=area[some]) for v in (x, y))
        if subject.spot is not None:
            sx, sy, ahead = (float(v[0]) for v in view.place(subject.spot[None]))
            mid = (sx, sy) if ahead > 0 else (np.nan, np.nan)
        out[estimate] = Seen(share, 1.0 - size / float(area.sum()) if len(area) else 1.0, size, *map(float, mid))
    return out


# ---------------------------------------------------------------- the judgement
def scaled(limits, by):
    """The limits a share `by` looser (or tighter, below 0), with the caption's own: (limits, good share, bad run)."""
    less = lambda v: None if v is None else v * (1 - by)  # noqa: E731
    eased = Limits(less(limits.on), limits.hidden * (1 + by), less(limits.size), less(limits.edge))
    return eased, GOOD_SHARE * (1 - by), BAD_RUN_S * (1 + by)


def faults(limits, seen):
    """What is wrong with a moment, the first that applies: "out of frame", "hidden", "too small" or "at the edge"."""
    if seen.on <= 0.0 or (limits.on is not None and seen.on < limits.on and seen.size < FILLS):
        return "out of frame"
    if seen.hidden > limits.hidden:
        return "hidden"
    if limits.size is not None and seen.size < limits.size:
        return "too small"
    inside = min(seen.x, seen.y, 1 - seen.x, 1 - seen.y)
    return "" if inside >= limits.edge else "at the edge"


class Verdict(NamedTuple):
    passes: bool
    good: float  # the share of the time that is good
    bad_run: float  # the longest unbroken bad stretch, in seconds
    faults: dict  # seconds of each


def longest_bad(good):
    run = longest = 0
    for g in good:
        run = 0 if g else run + 1
        longest = max(longest, run)
    return longest


def judge(limits, moments, good_share=GOOD_SHARE, bad_run=BAD_RUN_S):
    """A caption's verdict from its moments' Seen, STEP_S apart."""
    wrong = [faults(limits, m) for m in moments]
    good, longest = wrong.count("") / len(wrong), longest_bad([not w for w in wrong]) * STEP_S
    seconds = {k: n * STEP_S for k, n in collections.Counter(w for w in wrong if w).most_common()}
    return Verdict(good >= good_share and longest <= bad_run, good, longest, seconds)


def better_time(limits, parts, least):
    """The longest stretch, of `least` seconds or more and good at both ends, over which every part of a caption would
    pass: its (first, last) sample, or None."""
    good = np.array([[not faults(limits, m) for m in part] for part in parts])
    ends = np.flatnonzero(good.all(axis=0))
    best = None
    for a in ends:
        for b in ends[::-1]:
            if (b - a + 1) * STEP_S < least or (best and b - a <= best[1] - best[0]):
                break
            some = good[:, a : b + 1]
            if (some.mean(axis=1) >= GOOD_SHARE).all() and max(map(longest_bad, some)) * STEP_S <= BAD_RUN_S:
                best = (int(a), int(b))
                break
    return best


def gently(work, label, some=8):
    """The results of pieces of work, run a few at a time as heavy work of their own: a timing run can start between, and
    the rest then waits for it to end (tools/locks.py)."""
    out = []
    for k in range(0, len(work), some):
        with locks.heavy(label):
            out += [piece() for piece in work[k : k + some]]
    return out


def plain(seen):
    """A Seen as a report's JSON has it: null where it has no number, as for the middle of what is out of view."""
    return [None if math.isnan(v) else v for v in seen]


def check(world, flight, only=None, extra=(), say=lambda line: None):
    """[the result of each showing of a caption] on a tour."""
    out = []
    for show in showings(flight):
        if only and show.caption not in only:
            continue
        limits = LIMITS.get(show.caption, OBJECT)
        box = caption_box(show.caption, flight.notes.get(show.caption, ""))
        first = math.floor((show.start - show.before) / STEP_S)
        times = show.start + STEP_S * np.arange(-first, math.ceil((show.after - show.start) / STEP_S))
        up = (times >= show.start - 1e-6) & (times < show.end - 1e-6)
        with locks.heavy(f"caption framing: {show.caption}"):
            named = subjects(world, show.caption)

        def moment(t, seed):
            k = flight.at(t)
            view = View(flight.eye[k], flight.ahead[k], flight.fov)
            return [see(world, s, view, box, extra, seed) for s in named]

        work = [functools.partial(moment, t, k) for k, t in enumerate(times)]
        seen = gently(work, f"caption framing: {show.caption}")
        parts = []
        for p, s in enumerate(named):
            own = {e: [m[p][e] for m, u in zip(seen, up) if u] for e in ESTIMATES}
            verdict = {e: judge(limits, own[e]) for e in ESTIMATES}
            eased = [judge(lim, own["best"], *caption).passes for lim, *caption in (scaled(limits, v) for v in (0.1, -0.1))]
            parts.append(
                {
                    "subject": s.name,
                    **verdict["best"]._asdict(),
                    "sure": len({v.passes for v in verdict.values()}) == 1,
                    "close": len(set(eased)) > 1,
                    "good_if_clear": verdict["clear"].good,
                    "good_if_hidden": verdict["hidden"].good,
                }
            )
        series = [[m[p]["best"] for m in seen] for p in range(len(named))]
        least = max(6.0, 0.5 * (show.end - show.start))
        time = None if all(p["passes"] for p in parts) else better_time(limits, series, least)
        out.append(
            {
                **show._asdict(),
                "passes": show.appears and all(p["passes"] for p in parts),
                "parts": parts,
                "better_time": time and [float(times[time[0]]), float(times[time[1]]) + STEP_S],
                "times": times.round(2).tolist(),
                "seen": [[{e: plain(v) for e, v in m[p].items()} for m in seen] for p in range(len(named))],
            }
        )
        say(line(out[-1]))
    return out


def line(result):
    text = []
    for p in result["parts"]:
        why = ", ".join(f"{k} {v:g} s" for k, v in p["faults"].items())
        doubt = "sure" if p["sure"] else "likely"
        text.append(
            f"{'pass' if p['passes'] else 'FAIL'} ({doubt}{', close' if p['close'] else ''}) {p['subject']}: good"
            f" {100 * p['good']:.0f}%, longest bad {p['bad_run']:g} s{'; ' + why if why else ''}"
        )
    when = f"{result['caption']} [{result['start']:.1f}-{result['end']:.1f} s]" + (
        "" if result["appears"] else " FAIL: the page has no text for this caption, so it never shows;"
    )
    better = result["better_time"]
    return f"{when} {' | '.join(text)}" + (f"; would pass from {better[0]:.1f} to {better[1]:.1f} s" if better else "")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", help="the template_c.html whose tour to judge (default: this checkout's)")
    ap.add_argument("--later", action="store_true", help="with the later books' pieces shown, and their stops")
    ap.add_argument("--only", nargs="+", metavar="CAPTION")
    ap.add_argument("--json", metavar="OUT")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world

    with locks.heavy("caption framing: the tour"):
        flight = tour(args.template, args.later)
        extra = [S.solid(world, a) for a in S.LATER] if args.later else ()
    results = check(world, flight, args.only, extra, lambda text: print(text, flush=True))
    if args.json:
        write_atomic(args.json, json.dumps(results, allow_nan=False).encode("utf-8"))
    return 0 if all(r["passes"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
