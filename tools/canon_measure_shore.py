"""Canon measurements of the first-years' arrival, the lake and its shore. Their conditions are in canon_open_policies.py, and
how lines pass the page's trees is in canon_trees.py. Each returns (observed values, details) for the decoded world."""

import functools
import math

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools import canon_trees as T
from tools.canon_measure_parts import _shore_distance, grown, lake_way, picked
from tools.canon_measure_views import CHEST_UP_M, EYE_M, at_height, bearing, flat, on_ground, settled, upper, whole
from tools.canon_open_policies import limit
from tools.canon_sight import BLOCKED, CLEAR, UNSURE

BED_FADE_PER_M = 0.8  # frag5.glsl: how fast the bed's colour goes with the water's depth
BED_LOST = 0.05
LINE_EYE_M = 3.0
TREES_DISAGREE = "the page's near and far drawings of the trees disagree about it"


# ---------------------------------------------------------------- shared
@functools.lru_cache(maxsize=None)
def levels(world):
    return world.levels()


@functools.lru_cache(maxsize=None)
def lake_squares(world):
    """Which squares of the local layer are the lake."""
    return G.lake_water(world)


def spread_over(tris, n):
    """n places spread evenly by area over some triangles, and the way each faces: the same ones every time."""
    tris = np.asarray(tris, float)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    size = np.linalg.norm(normal, axis=1)
    total = np.cumsum(size)
    k = np.minimum(np.searchsorted(total, (np.arange(n) + 0.5) / n * total[-1]), len(tris) - 1)
    u, v = np.modf(np.arange(n) * 0.7548776662466927)[0], np.modf(np.arange(n) * 0.5698402909980532)[0]
    over = u + v > 1.0
    u, v = np.where(over, 1.0 - u, u), np.where(over, 1.0 - v, v)
    at = tris[k, 0] + u[:, None] * (tris[k, 1] - tris[k, 0]) + v[:, None] * (tris[k, 2] - tris[k, 0])
    return at, normal[k] / size[k][:, None]


def in_view(world, eyes, at, face=None, of=None, off=0.1, **kw):
    """The (least, most) percent of some places in view from each eye, of those that face it, each `off` metres out. With
    `of`, the asset they belong to, only of those it would show from there if nothing stood in front of it."""
    eyes = np.atleast_2d(np.asarray(eyes, float))
    out = np.zeros((2, len(eyes)))
    if not len(at):
        return out
    e, t = np.repeat(np.arange(len(eyes)), len(at)), np.tile(np.arange(len(at)), len(eyes))
    own = np.ones(len(e), bool)
    if face is not None:
        own = ((eyes[e] - at[t]) * face[t]).sum(axis=1) > 0.0
    e, t = e[own], t[own]
    if of is not None:
        solid = S.solid(world, of)
        ends = at[t] + (off * face[t] if face is not None else 0.0)
        way = (ends - eyes[e]) / np.linalg.norm(ends - eyes[e], axis=1, keepdims=True)
        own = ~T.crossed(solid, eyes[e], ends - 0.02 * way)
        e, t = e[own], t[own]
        kw["through"] = (*kw.get("through", ()), of)
    if len(e):
        shares = T.open_share(world, eyes[e], at[t] + (off * face[t] if face is not None else 0.0), **kw)
        n = np.maximum(np.bincount(e, minlength=len(eyes)), 1)
        out = np.array([100.0 * np.bincount(e, s, len(eyes)) / n for s in shares])
    return out


def people(world, eyes, feet, heights=CHEST_UP_M, facing=None, **kw):
    """CLEAR, UNSURE or BLOCKED for the upper body of someone standing at each place from each eye: (eyes, places)."""
    eyes, feet = np.atleast_2d(eyes), np.atleast_2d(feet)
    out = np.full((len(eyes), len(feet)), BLOCKED)
    e, t = (v.ravel() for v in np.meshgrid(np.arange(len(eyes)), np.arange(len(feet)), indexing="ij"))
    if facing is not None:
        ahead = ((feet[t] - eyes[e])[:, [0, 2]] * np.asarray(facing, float)[e]).sum(axis=1) > 0.05
        e, t = e[ahead], t[ahead]
    # the lowest of them first, over the bare ground: someone that hides from the chest down is not seen, whatever else shows
    page = world.page_ground()
    low = S.over_ground(lambda x, z: page(x, z)[0], eyes[e], feet[t] + [0.0, heights[0], 0.0], step=3.0) != BLOCKED
    e, t = e[low], t[low]
    if len(e):
        pts = feet[np.repeat(t, len(heights))] + np.outer(np.tile(heights, len(t)), [0.0, 1.0, 0.0])
        states = T.states(*T.open_share(world, eyes[np.repeat(e, len(heights))], pts, **kw))
        out[e, t] = whole(states.reshape(len(e), len(heights)))
    return out


def thinned(pts, step):
    """Of some places in plan, one for each square of ground `step` metres wide: that nearest its middle."""
    cell = np.floor(pts / step)
    off = np.hypot(*(pts - (cell + 0.5) * step).T)
    order = np.lexsort([off, cell[:, 1], cell[:, 0]])
    _, first = np.unique(cell[order], axis=0, return_index=True)
    return np.sort(order[first])


def apart(at, places):
    return np.hypot(*(np.asarray(places) - np.asarray(at)[None]).T)


def walks_from(world, start):
    """How far each square of the local layer lies on foot from a place over open ground (inf where one cannot get)."""
    f = G._local(world)
    ground = G.open_ground(f)
    return G.search(f, G.nearest_texel(f, ground, start)[0], ground)[0].reshape(ground.shape)


@functools.lru_cache(maxsize=None)
def walks(world, name):
    where = {
        "steps": lambda: G.steps_foot(world),
        "hut": lambda: G.hut_front(world),
        "willow": lambda: np.array(world.data()["meta"]["extras"]["willow"][:2], float),
    }
    return walks_from(world, where[name]())


def on_foot(f, far, pts):
    """The walk to each place, from the nearest square a walk reaches within 5 m of it and with nothing between."""
    from scipy.spatial import cKDTree

    ok, pts = np.isfinite(far), np.atleast_2d(pts)
    start = np.column_stack([f["E"][ok], f["N"][ok]])
    d, k = cKDTree(start).query(pts)
    t = np.linspace(0.0, 1.0, 11)[None, 1:-1, None]
    between = G.texels(f, start[k][:, None] * (1.0 - t) + pts[:, None] * t)
    shut = (f["blocked"][between] | (f["water"][between] > 0.3)).any(axis=1)
    return np.where((d <= 5.0) & ~shut, far[ok][k] + d, np.inf)


@functools.lru_cache(maxsize=None)
def banks(world):
    """The lake's banks: (places, the way out over the water from each, the depth every half metre along it)."""
    pts, s, depth, _ = G.shore_depths(world, 60.0)
    f, wet = G._local(world), lake_squares(world)
    from scipy.spatial import cKDTree

    lake = np.column_stack([f["E"][wet], f["N"][wet]])
    tree = cKDTree(lake)
    out = np.array(
        [lake[k].mean(axis=0) - p if len(k) else np.zeros(2) for p, k in zip(pts, tree.query_ball_point(pts, 10.0))]
    )
    return pts, out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9), s, depth


def over_lake(world, a, b, step=0.5):
    """(percent of the straight way from a to b over the lake, its longest unbroken stretch over it in metres)."""
    f = G._local(world)
    pts = G.resampled(np.array([a, b]), step)
    wet = lake_squares(world)[G.texels(f, pts)]
    longest = run = 0
    for w in wet:
        run = run + 1 if w else 0
        longest = max(longest, run)
    return 100.0 * float(wet.mean()), longest * step


# ---------------------------------------------------------------- the first-years' arrival
def rails(world, step=10.0):
    """Places along the line from the hill to the platform and round its loop: (in plan, the track bed's level, heading), how far
    along each lies, and the whole length."""
    al = P.alignment(world)
    out = []
    for line, last, before in ((al.main, al.portal_s, None), (al.loop, al.loop.s[-1], al.portal_s)):
        s = np.arange(0.0, last, step)
        at = np.column_stack([np.interp(s, line.s, line.xz[:, k]) for k in (0, 1)])
        on = np.column_stack([np.interp(s + 1.0, line.s, line.xz[:, k]) for k in (0, 1)])
        along = al.portal_s - s if before is None else before + s
        out.append((at, np.interp(s, line.s, np.broadcast_to(line.level, line.s.shape)), on - at, along))
    *places, along = (np.concatenate(v) for v in zip(*out))
    return tuple(places), along, float(al.portal_s + al.loop.s[-1])


def arrives_at(world):
    """How far along the line from the hill the foremost passenger is when the train stands at the platform: the front of its
    first coach."""
    import mesh_transport

    al = P.alignment(world)
    return float(al.portal_s) + max(v.s1 for v in mesh_transport.consist(al) if v.kind == "coach")


STAND_M, STAND_TREES, MOUNTAIN_DEG = 50.0, 5, 3.0


def train_wild_country(world):
    from scipy.spatial import cKDTree

    (at, level, heading), _, whole_line = rails(world)
    trees = G.standing_trees(world, at.min(axis=0) - 60.0, at.max(axis=0) + 60.0)
    stand = np.array([len(k) for k in cKDTree(trees.at).query_ball_point(at, STAND_M)])
    ground = lambda x, z: world.page_ground()(x.ravel(), z.ravel())[0].reshape(x.shape)  # noqa: E731
    sides = []
    for p, y, h in zip(at, level, heading):
        on = bearing(h)
        eye = np.array([p[0], y + LINE_EYE_M, p[1]])
        sides.append(
            [
                float(G.skyline(ground, eye, on + side * np.arange(30.0, 151.0, 3.0), S._far(50.0, 30000.0)).max())
                for side in (1, -1)
            ]
        )
    sides = np.array(sides)
    return settled(
        {
            "wooded": 100.0 * float((stand >= STAND_TREES).mean()),
            "mountains": 100.0 * float((sides >= MOUNTAIN_DEG).all(axis=1).mean()),
            "line": whole_line,
        },
        {"lowest_skyline": float(sides.min()), "middling_skyline": float(np.median(sides)), "places": len(at)},
    )


@functools.lru_cache(maxsize=None)
def castle_points(world, n=400, over=5.0):
    tris = world.payload_part("castle")[0]
    return spread_over(tris[tris.mean(axis=1)[:, 1] > levels(world)["platform"] + over], n)


@functools.lru_cache(maxsize=None)
def upper_castle(world):
    """The points on the castle's upper parts that the register's checks of the arrival count: those that the site's own test
    of it draws (test_site.py railway_and_castle)."""
    pos = np.concatenate([c["pos"] for c in world.payload()["chunks"] if c["asset"] == "castle"])
    upper_ = pos[pos[:, 1] > levels(world)["platform"] + 10.0]
    return np.asarray(upper_[np.random.default_rng(0).choice(len(upper_), 150, False)], float)


def castle_shows(world, eyes, **kw):
    """The (least, most) percent of those points that nothing but the castle itself hides from each eye, as that test has it."""
    return in_view(world, eyes, upper_castle(world), through=("castle", "train"), **kw)


def castle_first_sight(world):
    (at, level, heading), along, _ = rails(world, 1.0)
    side = np.column_stack([heading[:, 1], -heading[:, 0]]) / np.linalg.norm(heading, axis=1)[:, None]
    line = np.concatenate([at_height(at + k * side, level + LINE_EYE_M) for k in (-1.5, 1.5)])
    ends = np.array([P.platform_end(world, near)[0].plan for near in (True, False)])
    platform = on_ground(world, G.resampled(ends, 15.0), EYE_M)
    walk = P.lake_walk(world)
    eyes = on_ground(world, G.resampled(walk, 4.0), EYE_M)
    to_go = G.length(walk) - np.minimum(np.arange(len(eyes)) * 4.0, G.length(walk))
    line = line[np.tile(along <= arrives_at(world), 2)]
    train = castle_shows(world, np.concatenate([line, platform]))
    way = castle_shows(world, eyes)
    early = to_go > 40.0
    before = [max(train[k].max(), way[k][early].max()) for k in (0, 1)]
    proper = np.flatnonzero(way[0] >= 30.0)
    turn, where = G.turns(walk)
    late = where >= G.length(walk) - 40.0
    allowed = limit("castle-first-sight-v1", "seen_before")
    return settled(
        {
            "seen_before": before[1],
            "seen_at_end": float(way[0][-1]),
            "first_sight_from_end": float(to_go[proper[0]]) if len(proper) else 999.0,
            "bend": float(np.abs(turn[late]).max()) if late.any() else 0.0,
            "seen_from_train": float(train[1].max()),
        },
        {
            "certainly_before": before[0],
            "from_line": [np.round(train[k][: len(line)].max(), 1) for k in (0, 1)],
            "from_platform": [np.round(train[k][len(line) :].max(), 1) for k in (0, 1)],
            "from_walk_before": [np.round(way[k][early].max(), 1) for k in (0, 1)],
            "along_walk": np.round(way[0][::4]).tolist(),
            "line_places": len(line),
            "line_places_over_5": int((train[0][: len(line)] > 5.0).sum()),
        },
        f"up to {before[0]:.1f}% shows before the end, more than the owner accepted as a glimpse"
        if allowed < before[0] < 30.0
        else TREES_DISAGREE
        if before[0] <= allowed < before[1]
        else None,
    )


def first_years_downhill(world):
    walk = P.lake_walk(world)
    y = G.heights(world, walk, 1.0)
    down = np.degrees(np.arctan2(y[:-5] - y[5:], 5.0))
    fall, steepest = float(y[0] - y[-1]), float(down.max())
    return settled(
        {"fall": fall, "steepest": steepest, "climb": float(np.maximum(np.diff(y), 0.0).sum()), "length": G.length(walk)},
        {"steepest_at": int(np.argmax(down)), "middling_slope": float(np.degrees(math.atan2(fall, G.length(walk))))},
        "its steepest 5 m might or might not make walkers slip" if fall >= 5.0 and 5.0 <= steepest < 15.0 else None,
    )


@functools.lru_cache(maxsize=None)
def rounds_of_castle(world):
    """The castle's towers and turrets: [(name, its triangles, whether it is a turret)]. The turrets are the small ones that
    hang from the blocks' corners and the three on Gryffindor Tower's drum."""
    import mesh_castle as C

    tris, attr, _ = world.payload_part("castle")
    platform = levels(world)["platform"]
    out = []
    for i, _ in enumerate(world.data()["meta"]["towers"]):
        own = tris[np.all(attr == (4, C.MESH_TOWER_AUX + i), axis=1)]
        if len(own):
            out.append((f"tower {i}", own[own.mean(axis=1)[:, 1] > platform], False))
    out.append(("Head's tower", (h := P.tower_tris(world, "heads-tower"))[h.mean(axis=1)[:, 1] > platform], False))
    block = tris[np.all(attr == (4, C.REAL_AUX + C.CASTLE_CLASSES.index("block")), axis=1)]
    label = P.welded(block)
    for k in np.unique(label):
        own = block[label == k]
        wide = np.ptp(own.reshape(-1, 3), axis=0)
        if max(wide[0], wide[2]) < 2.2 * C.TURRET_R and wide[1] > C.TURRET_FOOT_M:
            out.append((f"turret {k}", own, True))
    drum = P.deck(world, "gryffindor-tower").floor - C.TURRET_M
    high = P.tower_tris(world, "gryffindor-tower")
    high = high[high.mean(axis=1)[:, 1] > drum + 1.0]
    label = G.clusters(high.mean(axis=1)[:, [0, 2]], 0.5)
    out += [(f"Gryffindor turret {k}", high[label == k], True) for k in np.unique(label) if (label == k).sum() > 20]
    return out


def first_view_castle(world):
    walk = P.lake_walk(world)
    whole_walk = G.length(walk)
    back = G.resampled(walk, 1.0)[[int(whole_walk - d) for d in (16.0, 28.0, 40.0, 60.0)]]
    eye = on_ground(world, walk[-1:], EYE_M)
    seen, towers = [], rounds_of_castle(world)
    for name, tris, turret in towers:
        at, face = spread_over(tris, 40)
        lo, hi = in_view(world, eye, at, face, "castle")[:, 0]
        seen.append((name, turret, lo, hi))
    pts, face = castle_points(world, 400)
    ahead = ((eye - pts) * face).sum(axis=1) > 0.0
    clear = np.zeros(len(pts), bool)
    clear[ahead] = T.open_share(world, eye, pts[ahead] + 0.1 * face[ahead])[0] >= 0.5
    look = np.array([bearing(p[[0, 2]] - eye[0, [0, 2]]) for p in pts[clear]])
    corners = world.payload_part("castle")[0].reshape(-1, 3)[:, [0, 2]]
    hull = corners[_hull(corners)]
    nearest = hull[np.argmin(apart(walk[-1], hull))]
    half = lambda k, only: sum(s[k] >= 50.0 for s in seen if s[1] or not only)  # noqa: E731
    early = castle_shows(world, on_ground(world, back, EYE_M))
    observed = {
        "seen_at_end": float(castle_shows(world, eye)[0, 0]),
        "seen_farther_back": float(early[1].max()),
        "towers_in_view": half(2, False),
        "turrets_in_view": half(2, True),
        "towers_in_all": len(towers),
        "castle_long": float(np.linalg.norm(hull[:, None] - hull[None], axis=2).max()),
        "looks_wide": float(np.ptp((look - look[0] + 180.0) % 360.0)) if len(look) else 0.0,
        "base_above_water": levels(world)["platform"] - levels(world)["lake"],
        "over_water": over_lake(world, walk[-1], nearest)[0],
    }
    short = (half(2, False) < 5 <= half(3, False)) or (half(2, True) < 2 <= half(3, True))
    sudden = 100.0 * 2 / 60
    early_unsure = early[0].max() <= sudden < early[1].max()
    return settled(
        observed,
        {
            "certainly_farther_back": np.round(early[0], 1).tolist(),
            "in_view": [[n, round(a), round(b)] for n, _, a, b in seen if b >= 50.0],
        },
        TREES_DISAGREE if short or early_unsure else None,
    )


def _hull(pts):
    from scipy.spatial import ConvexHull

    return ConvexHull(pts).vertices


def opening_points(world, step=0.1):
    """Places over the harbour's opening, between the water and its arch, in its own plane."""
    import mesh_grounds

    [mouth] = P.PARTS["grounds/harbour-mouth/opening"].find(world)
    lake = levels(world)["lake"]
    side = np.array([mouth.out[1], -mouth.out[0]])
    o = np.arange(-mouth.width / 2 + step / 2, mouth.width / 2, step)
    up = np.arange(step / 2, mouth.height, step)
    o, up = (v.ravel() for v in np.meshgrid(o, up))
    own = up < np.asarray(mesh_grounds.vault(o))
    return mouth, at_height(mouth.plan + o[own, None] * side, lake + up[own])


def ivy_opening(world):
    import materials

    mouth, pts = opening_points(world)
    tris, attr, _ = world.payload_part("harbour-mouth")
    leaves = np.all(attr == materials.code("ivy"), axis=1)
    ivy, rock = S.Solid(tris[leaves], 1.0), S.Solid(tris[~leaves], 1.0)
    shore = lake_way(world).path[-1]
    back = (shore - mouth.plan) / math.dist(shore, mouth.plan)
    hidden, by_ivy = [], []
    for d in np.arange(60.0, 9.0, -5.0):
        eye = at_height(mouth.plan + d * back, levels(world)["lake"] + 1.2)[0]
        covered = open_ = 0
        for p in pts:
            end = p + 0.01 * (eye - p) / np.linalg.norm(eye - p)
            a, b = ivy.first(eye, end), rock.first(eye, end)
            covered += a < math.inf and a <= b
            open_ += a == math.inf and b == math.inf
        hidden.append(100.0 - 100.0 * open_ / len(pts))
        by_ivy.append(100.0 * covered / len(pts))
    least = min(hidden)
    return settled(
        {"opening_wide": mouth.width, "hidden": least, "hidden_far": hidden[0]},
        {
            "by_distance": np.round(hidden).tolist(),
            "by_ivy": np.round(by_ivy).tolist(),
            "points": len(pts),
            "opening_high": mouth.height,
        },
        "the opening is partly hidden: how much is enough is the owner's to say" if 50.0 <= least < 95.0 else None,
    )


def harbour_passage(world):
    mouth, _ = opening_points(world, 0.5)
    into, side = -mouth.out, np.array([mouth.out[1], -mouth.out[0]])
    lake, stone = levels(world)["lake"], S.solid(world, "harbour-mouth")
    deep = []
    for up in (0.9, 1.2):
        eye = at_height(mouth.plan - 4.0 * into, lake + up)[0]
        for o in np.linspace(-0.8, 0.8, 9) * mouth.width / 2:
            for y in np.linspace(0.3, 0.8, 3) * mouth.height:
                aim = at_height(mouth.plan + 10.0 * into + o * side, lake + y)[0]
                end = eye + 40.0 / 14.0 * (aim - eye)
                t = stone.first(eye, end)
                deep.append(min(t, 1.0) * 40.0 - 4.0)
    deep = np.array(deep)
    return {"rays_past_10m": 100.0 * float((deep > 10.05).mean()), "deepest": float(deep.max())}, {
        "lines": len(deep),
        "middling": float(np.median(deep)),
    }


# ---------------------------------------------------------------- the lake and its shore
def shaded_shallows(world):
    from scipy.spatial import cKDTree

    f = G._local(world)
    pts, _, s, depth = banks(world)
    meadow = np.isin(f["surface"], G.OPEN_CLASSES) & (f["water"] <= 0.0) & ~f["blocked"]
    off = cKDTree(np.column_stack([f["E"][meadow], f["N"][meadow]])).query(pts)[0]
    far = on_foot(f, walks(world, "steps"), pts)
    grass = (off <= G.BANK_REACH_M + 0.1) & np.isfinite(far)
    four = depth[:, int(np.argmin(np.abs(s - 4.0)))]
    good = grass & (four > 0.0) & (four < 0.6)
    lo, hi = pts.min(axis=0) - 10.0, pts.max(axis=0) + 10.0
    trees = G.standing_trees(world, lo, hi)
    by = cKDTree(trees.at)
    o = np.arange(-4.75, 5.0, 0.5)
    square = np.column_stack([v.ravel() for v in np.meshgrid(o, o)])
    shaded = np.zeros(len(pts), bool)
    for k in np.flatnonzero(good):
        near = by.query_ball_point(pts[k], 10.0)
        if near:
            q = pts[k] + square
            i = G.texels(f, q)
            dry = (
                np.isin(f["surface"][i], G.OPEN_CLASSES)
                & (world.page_ground()(q[:, 0], q[:, 1])[1] <= 0.0)
                & ~f["blocked"][i]
            )
            dry &= _shore_distance(world, q) <= G.BANK_REACH_M
            under = (np.linalg.norm(q[:, None] - trees.at[near][None], axis=2) <= trees.crown[near][None]).any(axis=1)
            shaded[k] = 0.25 * (dry & under).sum() >= 1.0
    return {
        "wading_banks": int(good.sum()),
        "shaded_banks": int(shaded.sum()),
        "nearest": float(far[shaded].min()) if shaded.any() else 9999.0,
    }, {
        "grassy_banks": int(grass.sum()),
        "grass_at_the_water": int((off <= 2.1).sum()),
        "places": pts[shaded][:6].round(1).tolist(),
    }


BUSH_M = (66.0, 353.0, 298.0)  # the register's bush: how far across the lake it faces, and the walks from Willow and hut
BUSH_PAIRS = 10


@functools.lru_cache(maxsize=None)
def facing_banks(world):
    """The pairs of banks across the lake from each other, one to be walked to from the Willow and one from the hut, those
    most like the register's bush and the place across from it first: [(distance, walk from the Willow, walk from the hut,
    the two places)]."""
    f = G._local(world)
    pts, out, _, _ = banks(world)
    keep = thinned(pts, 8.0)
    pts, out = pts[keep], out[keep]
    willow, hut = (on_foot(f, walks(world, n), pts) for n in ("willow", "hut"))
    a, b = np.flatnonzero(willow <= 600.0), np.flatnonzero(hut <= 600.0)
    i, j = (v.ravel() for v in np.meshgrid(a, b, indexing="ij"))
    way = pts[j] - pts[i]
    d = np.linalg.norm(way, axis=1)
    ok = (d >= 20.0) & (d <= 500.0)
    ok[ok] &= ((out[i[ok]] * way[ok]).sum(axis=1) / d[ok] >= 0.5) & ((out[j[ok]] * -way[ok]).sum(axis=1) / d[ok] >= 0.5)
    ok &= (out[i] * -out[j]).sum(axis=1) >= 0.5
    pairs = [(float(d[k]), float(willow[i[k]]), float(hut[j[k]]), pts[i[k]], pts[j[k]]) for k in np.flatnonzero(ok)]
    return sorted(pairs, key=lambda p: sum(abs(p[k] / BUSH_M[k] - 1.0) for k in range(3)))


def seen_across(world, pair):
    """Whether someone on each of two banks sees someone on the other over water that runs unbroken between them; and the
    percent of the way that lies over it."""
    share, run = over_lake(world, pair[3], pair[4])
    if share < 80.0 or run < max(20.0, 0.99 * share / 100.0 * pair[0] - 1.0):
        return False, share
    ends = pair[3:]
    return all(
        people(world, on_ground(world, p, EYE_M), on_ground(world, q))[0, 0] == CLEAR for p, q in (ends, ends[::-1])
    ), share


def far_bank_figure(world):
    pairs = facing_banks(world)
    told = [(*seen_across(world, p), p) for p in pairs[:BUSH_PAIRS]]
    good = [(share, p) for ok, share, p in told if ok]
    share, (d, w, h, near, far) = good[0] if good else (0.0, (999.0, 999.0, 999.0, np.zeros(2), np.zeros(2)))
    return {"places": len(good), "across": d, "over_water": share, "walk_from_willow": w, "walk_from_hut": h}, {
        "near_bank": near.round(1).tolist(),
        "far_bank": far.round(1).tolist(),
        "tried": [[round(v) for v in p[:3]] for _, _, p in told],
        "facing_banks": len(pairs),
    }


def lake_edge_on_run(world):
    f = G._local(world)
    pts, sea, _, _ = banks(world)
    front = G.hut_front(world)
    run = G.way(f, front, facing_banks(world)[0][4], G.open_ground(f))
    whole_run = G.length(run.line)
    at = G.resampled(run.line, 1.0)
    to_go = whole_run - np.minimum(np.arange(len(at)), whole_run)
    eyes = on_ground(world, at[to_go >= 5.0], EYE_M)
    near = np.flatnonzero(apart(front, pts) <= 300.0)
    near = near[thinned(pts[near], 2.5)]
    edge = pts[near]
    states = people(world, eyes, on_ground(world, edge))
    states[np.linalg.norm(edge[None] - eyes[:, None, [0, 2]], axis=2) < 20.0] = BLOCKED
    # and the lake itself beside each: its surface 6 m out
    e, t = np.nonzero(states > BLOCKED)
    wet = at_height(edge + 6.0 * sea[near], levels(world)["lake"] + 0.05)
    lo, hi = T.open_share(world, eyes[e], wet[t]) if len(e) else (np.zeros(0),) * 2
    states[e, t] = np.minimum(states[e, t], np.where(lo >= 0.5, CLEAR, np.where(hi < 0.5, BLOCKED, UNSURE)))
    gap = np.linalg.norm(edge[:, None] - edge[None], axis=2)
    pair = (gap >= 5.0) & (gap <= 12.0)
    holds = lambda least: np.array([(pair & np.outer(s >= least, s >= least)).any() for s in states])  # noqa: E731
    sure, maybe = holds(CLEAR), holds(UNSURE)
    count = (states == CLEAR).sum(axis=1)
    return settled(
        {
            "run_in_view": float(sure.sum()),
            "first_view": float(np.argmax(sure)) if sure.any() else 999.0,
            "run": whole_run,
            "edge_in_view": 2.5 * float(count.max(initial=0)),
        },
        {"if_trees_allow": int(maybe.sum()), "bank": run.line[-1].round(1).tolist(), "edge_places": len(edge)},
        TREES_DISAGREE if not sure.any() and maybe.any() else None,
    )


@functools.lru_cache(maxsize=None)
def shore_growth(world, reach=2.0, cell=0.5):
    """Hedges and bushes within `reach` of the lake: for each half-metre square of ground one of them stands over, its
    middle, its height above the ground and which connected growth it belongs to."""
    import materials

    hedge = materials.code("hedge")
    pts = []
    for asset in S.assets(world):
        tris, attr, _ = world.payload_part(asset)
        own = tris[np.all(attr == hedge, axis=1)]
        if len(own):
            u = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [1 / 3] * 3])
            pts.append(np.einsum("kc,ncd->nkd", u, own).reshape(-1, 3))
    pts = np.concatenate(pts)
    near = np.zeros(len(pts), bool)
    lake, f = lake_squares(world), G._local(world)
    lo, hi = (np.array([fn(f["E"][lake]), fn(f["N"][lake])]) for fn in (np.min, np.max))
    about = np.all((pts[:, [0, 2]] > lo - 5.0) & (pts[:, [0, 2]] < hi + 5.0), axis=1)
    near[about] = _shore_distance(world, pts[about][:, [0, 2]]) <= reach + 3.0
    pts = pts[near]
    square = np.floor(pts[:, [0, 2]] / cell).astype(int)
    key, back = np.unique(square, axis=0, return_inverse=True)
    back = back.ravel()
    top = np.full(len(key), -np.inf)
    np.maximum.at(top, back, pts[:, 1])
    at = (key + 0.5) * cell
    high = top - world.page_ground()(at[:, 0], at[:, 1])[0]
    off = _shore_distance(world, at)
    own = high >= 1.2
    return at[own], high[own], G.clusters(at[own], 1.5 * cell), off[own]


def growths(world):
    """Each growth by the water that is high, long and near enough: (its squares, how far off the water, its height)."""
    at, high, label, off = shore_growth(world)
    for k in np.unique(label):
        own = label == k
        wide = np.ptp(at[own], axis=0)
        if off[own].min() <= 2.0 and np.hypot(*wide) >= 1.0:
            yield at[own], off[own], high[own]


def crouched(foot, across, y):
    """Someone 0.5 m wide and 1.1 m high crouched at a place, `across` the way they hide."""
    ups = np.repeat([0.2, 0.5, 0.8, 1.1], 3)
    return at_height(foot + np.tile([-0.25, 0.0, 0.25], 4)[:, None] * across, y + ups)


def round_growth(f, far, squares, foot, walled=lambda p, q: False, reach=5.0, step=0.1):
    """The walk to a place close by a hedge, from a square that a walk reaches within `reach` of it with none of the hedge's
    own squares, no wall (`walled`) or building and no water over 0.3 m on the straight way between; inf without one."""
    from scipy.spatial import cKDTree

    ok = np.isfinite(far) & (np.hypot(f["E"] - foot[0], f["N"] - foot[1]) <= reach)
    start, hedge = np.column_stack([f["E"][ok], f["N"][ok]]), cKDTree(squares)
    whole_way = far[ok] + apart(foot, start) if ok.any() else np.zeros(0)
    for k in np.argsort(whole_way):
        gap = math.dist(start[k], foot)
        way = start[k] + np.arange(0.0, gap, step)[:, None] * (foot - start[k]) / max(gap, 1e-9)
        ij = G.texels(f, way)
        if (
            hedge.query(way)[0].min() > 0.35
            and not (f["building"][ij] | (f["water"][ij] > 0.3)).any()
            and not walled(start[k], foot)
        ):
            return float(whole_way[k])
    return math.inf


def walls_across(world, p, q):
    """Whether any wall, hedge or building stands across the straight way between two places, at knee, hip and chest height."""
    ups = np.array([0.4, 0.8, 1.2])
    a, b = (on_ground(world, np.tile(v, (3, 1))) + ups[:, None] * [0.0, 1.0, 0.0] for v in (p, q))
    return any(T.crossed(S.solid(world, name), a, b).any() for name in S.assets(world))


def shore_hiding(world, most_m=400.0):
    f = G._local(world)
    steps, foot_of_steps = walks(world, "steps"), G.steps_foot(world)
    pts, out, _, _ = banks(world)
    page = world.page_ground()
    spots = [
        (at[k], float(high[k]), "hedge") for at, off, high in growths(world) for k in thinned(at, 2.0) if off[k] <= 2.0
    ]
    trees, kinds = grown(world, pts.min(axis=0) - 10.0, pts.max(axis=0) + 10.0)
    near = _shore_distance(world, trees.at) <= 2.0
    spots += [(p, float(h), str(k)) for p, h, k in zip(trees.at[near], trees.height[near], kinds[near])]
    spots = [s for s in spots if math.dist(s[0], foot_of_steps) <= most_m]
    squares, good, best = shore_growth(world)[0], [], 0.0
    for at, high, kind in spots:
        sea = out[int(np.argmin(apart(at, pts)))]
        turn = np.radians(np.linspace(-45.0, 45.0, 7))
        c, s = np.cos(turn), np.sin(turn)
        land = -np.column_stack([c * sea[0] - s * sea[1], s * sea[0] + c * sea[1]])
        eyes = np.concatenate([at + d * land for d in (5.0, 10.0, 20.0)])
        eyes = on_ground(world, eyes[page(eyes[:, 0], eyes[:, 1])[1] <= 0.0], EYE_M)
        if not len(eyes):
            continue
        for back in (0.8, 1.1, 1.4):
            foot = at + back * sea
            y, water, _ = page(foot[:1], foot[1:])
            walk = round_growth(f, steps, squares, foot, lambda p, q: walls_across(world, p, q))
            if water[0] > 0.3 or not np.isfinite(walk):
                continue
            shown = T.every(world, eyes, crouched(foot, np.array([sea[1], -sea[0]]), float(y[0])))[1]
            hidden = 100.0 * float((1.0 - shown).mean(axis=1).min())
            best = max(best, hidden)
            if hidden >= 95.0:
                good.append((walk, high, hidden, kind, foot.round(1).tolist()))
                break
    good.sort()
    first = good[0] if good else (999.0, 0.0, best, None, None)
    return {"places": len(good), "from_steps": first[0], "growth_high": first[1], "hidden": first[2]}, {
        "growth": first[3],
        "place": first[4],
        "tried": len(spots),
        "of_hedges": sum(k == "hedge" for _, _, k in spots),
    }


def shore_cover_two_banks(world):
    f = G._local(world)
    pts, out, _, _ = banks(world)
    keep = thinned(pts, 4.0)
    far_pts, far_out = pts[keep], out[keep]
    walk = walks(world, "willow")
    tower, face = spread_over(P.tower_tris(world, "west-tower"), 40)
    middle = P.tower_circle(world, "west-tower")[1]
    windows = [p for p in upper(world) if math.dist(p.plan, middle) > 8.0]
    glass, looks = np.array([p.at for p in windows]), np.array([p.out for p in windows])
    page = world.page_ground()
    top = at_height(middle, float(tower[:, 1].max()) - 1.0)
    tried, good, best = 0, [], (0.0, 0)
    for at, off, _ in growths(world):
        for k in thinned(at, 2.0):
            if off[k] > 2.0:
                continue
            ring = at[k] + 1.2 * np.array([flat(b) for b in range(0, 360, 45)])
            ring = ring[(page(ring[:, 0], ring[:, 1])[1] <= 0.0) & ~f["building"][G.texels(f, ring)]]
            tried += len(ring)
            if not len(ring):
                continue
            over = T.past_walls(world, on_ground(world, ring, EYE_M), np.tile(top, (len(ring), 1)), ("castle",))
            for foot in ring[over != BLOCKED]:
                eye = on_ground(world, foot, EYE_M)
                lo, _ = in_view(world, eye, tower, face, "castle")[:, 0]
                if lo < 50.0:
                    best = max(best, (float(lo), 0))
                    continue
                to = glass[:, [0, 2]] - foot
                right = (np.array([bearing(v) for v in to]) - bearing(middle - foot) + 180.0) % 360.0 - 180.0
                own = (right > 0.0) & (right <= 60.0) & ((-to * looks).sum(axis=1) > 0.0)
                shown = (
                    T.open_share(world, eye, glass[own] + 0.1 * np.insert(looks[own], 1, 0.0, axis=1))[0] >= T.THROUGH
                    if own.any()
                    else np.zeros(0)
                )
                n = int(shown.sum())
                best = max(best, (float(lo), n))
                if n < 3:
                    continue
                w = far_pts - foot
                d = np.linalg.norm(w, axis=1)
                facing = (d >= 20.0) & (d <= 500.0) & ((far_out * -w).sum(axis=1) >= 0.5 * d)
                for j in np.flatnonzero(facing)[np.argsort(d[facing])][:60]:
                    if (
                        over_lake(world, foot, far_pts[j])[0] >= 80.0
                        and people(world, eye, on_ground(world, far_pts[j]))[0, 0] == CLEAR
                    ):
                        reach = float(on_foot(f, walk, foot)[0])
                        if np.isfinite(reach):
                            good.append((n, float(lo), float(d[j]), reach, foot.round(1).tolist()))
                        break
    if not good:
        return {
            "places": 0,
            "across": 999.0,
            "tower_in_view": best[0],
            "windows_to_right": best[1],
            "walk_from_willow": 999.0,
        }, {"places_tried": tried}
    n, share, d, reach, foot = max(good)
    return {"places": len(good), "across": d, "tower_in_view": share, "windows_to_right": n, "walk_from_willow": reach}, {
        "place": foot,
        "places_tried": tried,
    }


def lost_depth():
    return -math.log(BED_LOST) / BED_FADE_PER_M


def lake_bottom_lost(world):
    _, _, s, depth = banks(world)
    lost = lost_depth()
    deep = depth >= lost
    out = np.where(deep.any(axis=1), s[np.argmax(deep, axis=1)], 999.0)
    f, wet = G._local(world), lake_squares(world)
    typical, best = float(np.median(out)), float(out.min())
    return settled(
        {
            "deepest": float(f["water"][wet].max()),
            "out_from_typical_bank": typical,
            "out_from_best_bank": best,
            "lost_at": lost,
        },
        {"banks_within_10_m": 100.0 * float((out <= 10.0).mean()), "banks": len(out)},
        "the bottom is lost soon from some banks, but from the typical one farther out than the owner accepted"
        if best <= limit("lake-bottom-lost-v1", "out_from_typical_bank") < typical
        else None,
    )


def lake_bed_unseen(world):
    from scipy import ndimage as ndi

    f, wet = G._local(world), lake_squares(world)
    away = wet & (ndi.distance_transform_edt(wet) * float(f["grid"].texel_size()[0]) > 20.0)
    return {
        "bed_unseen": 100.0 * float((f["water"][away] >= lost_depth()).mean()),
        "lost_at": lost_depth(),
        "median_depth": float(np.median(f["water"][away])),
    }, {"share_of_lake_away_from_shore": 100.0 * float(away.sum() / wet.sum())}


def mirrored(world, eyes, at, face):
    """The (least, most) percent of the reflections of some places in the lake that each eye sees: the ray goes down to the
    water and up from it, and both legs must be clear."""
    lake, wet, f = levels(world)["lake"], lake_squares(world), G._local(world)
    out = np.zeros((2, len(eyes)))
    for k, eye in enumerate(eyes):
        below = np.array([eye[0], 2.0 * lake - eye[1], eye[2]])
        own = ((below - at) * face).sum(axis=1) > 0.0
        if not own.any():
            continue
        p = at[own] + 0.1 * face[own]
        t = (eye[1] - lake) / (eye[1] - lake + p[:, 1] - lake)
        w = eye + t[:, None] * (p * [1.0, -1.0, 1.0] + [0.0, 2.0 * lake, 0.0] - eye)
        on = wet[G.texels(f, w[:, [0, 2]])]
        if not on.any():
            continue
        spot = w[on] + [0.0, 0.05, 0.0]
        a, b = T.open_share(world, eye, spot), T.open_share(world, spot, p[on], mirrored=True)
        out[:, k] = [100.0 * float((x * y).sum()) / own.sum() for x, y in zip(a, b)]
    return out


def tomb_reflection(world):
    f, wet = G._local(world), lake_squares(world)
    lo, hi = (np.array([fn(f["E"][wet]), fn(f["N"][wet])]) for fn in (np.min, np.max))
    trees, kinds = grown(world, lo - 20.0, hi + 20.0)
    water = _shore_distance(world, trees.at)
    own = (kinds == "beech") & (water <= 15.0)
    beeches, water = picked(trees, own), water[own]
    at, face = spread_over(world.payload_part("tomb")[0], 40)
    tomb = at.mean(axis=0)[[0, 2]]
    page, steps = world.page_ground(), walks(world, "steps")
    good, wide, best = set(), 0, (0.0, 0.0, 0.0, None)
    order = np.argsort(apart(tomb, beeches.at))
    for k in order:
        trunk = float(beeches.trunk[k])
        for off, near in ((trunk + 0.4, True), (2.0, True), (5.0, False), (8.0, False), (12.0, False)):
            ring = beeches.at[k] + off * np.array([flat(b) for b in range(0, 360, 45)])
            ring = ring[(page(ring[:, 0], ring[:, 1])[1] <= 0.0) & ~f["blocked"][G.texels(f, ring)]]
            ring = np.array([p for p in ring if over_lake(world, p, tomb)[0] >= 50.0]).reshape(-1, 2)
            if not len(ring):
                continue
            eyes = on_ground(world, ring, EYE_M)
            direct = in_view(world, eyes, at, face)[0]
            some = direct >= 50.0
            image = np.zeros(len(eyes))
            if some.any():
                image[some] = mirrored(world, eyes[some], at, face)[0]
            both = some & (image >= 50.0)
            dry_bank = np.isfinite(on_foot(f, steps, ring)) & (eyes[:, 1] - EYE_M - levels(world)["lake"] <= G.BANK_LOW_M)
            wide += int((both & dry_bank).sum())
            if near and water[k] <= 5.0:
                n = int(np.argmax(np.minimum(direct, image)))
                best = max(
                    best,
                    (float(min(direct[n], image[n])), float(direct[n]), float(image[n]), float(water[k])),
                    key=lambda v: v[:3],
                )
                if both.any():
                    good.add(int(k))
    return settled(
        {
            "places": len(good),
            "tomb_in_view": best[1],
            "reflection_in_view": best[2],
            "beech_from_water": 999.0 if best[3] is None else best[3],
            "wider_places": wide,
        },
        {"beeches_near_shore": int(own.sum()), "beeches_within_5_m": int((water <= 5.0).sum())},
        "no place right beside a beech near the water will do, but ten farther from one would"
        if not good and wide >= 10
        else "fewer than ten places near a beech will do"
        if good and wide < 10
        else None,
    )


PROCEDURES = {
    "train-wild-country-v1": train_wild_country,
    "castle-first-sight-v1": castle_first_sight,
    "first-years-downhill-v1": first_years_downhill,
    "first-view-castle-v1": first_view_castle,
    "ivy-opening-v1": ivy_opening,
    "harbour-passage-v1": harbour_passage,
    "shaded-shallows-v1": shaded_shallows,
    "far-bank-figure-v1": far_bank_figure,
    "lake-edge-on-run-v1": lake_edge_on_run,
    "shore-cover-two-banks-v1": shore_cover_two_banks,
    "shore-hiding-v1": shore_hiding,
    "lake-bottom-lost-v1": lake_bottom_lost,
    "lake-bed-unseen-v1": lake_bed_unseen,
    "tomb-reflection-v1": tomb_reflection,
}
