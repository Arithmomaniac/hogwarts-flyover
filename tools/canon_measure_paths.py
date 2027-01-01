"""Canon measurements of steps and slopes, sizes and counts: the castle's doors, courts and Owlery, the village's shops and
the Shack, the station's ground, the pitch, the walls, the hut and the Willow, and the Forest's trees. Their conditions are
in canon_open_policies.py. Each returns (observed values, details) for the decoded world."""

import functools
import math

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_trees as T
from tools.canon_measure_parts import _texel, grown, picked
from tools.canon_measure_shore import apart, at_height, in_view, spread_over
from tools.canon_measure_views import clear_rectangle, face_grid, flat, hut_door, main_door, settled
from tools.canon_open_policies import limit

GRASS = G.OPEN_CLASSES
LESS_GRASS = "the way is mostly grass, but less of it than the owner accepted"


# ---------------------------------------------------------------- shared
def up_facing(tris, normal, least=0.99):
    return tris[normal[:, 1] > least]


def plan_size(pts):
    """The (longer, shorter) sides of the smallest rectangle round some places in plan."""
    import shapely

    box = shapely.oriented_envelope(shapely.MultiPoint(np.asarray(pts, float)))
    if box.geom_type != "Polygon":
        return float(getattr(box, "length", 0.0)), 0.0
    c = np.array(box.exterior.coords)
    a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    return float(max(a, b)), float(min(a, b))


def filled(tris, step=0.03):
    """Points over some triangles no more than about `step` apart."""
    out = []
    for t in tris:
        n = max(
            1,
            int(
                math.ceil(
                    max(np.linalg.norm(t[1] - t[0]), np.linalg.norm(t[2] - t[0]), np.linalg.norm(t[2] - t[1])) / step
                )
            ),
        )
        i, j = np.triu_indices(n + 1)
        u, v = i / n, (j - i) / n
        out.append(t[0] + u[:, None] * (t[1] - t[0]) + v[:, None] * (t[2] - t[0]))
    return np.concatenate(out)


def lattice_walk(clear, step, start, end):
    """The shortest walk over the clear cells of a square lattice from one cell to another, in metres; inf without one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    if not (clear[start] and clear[end]):
        return math.inf
    ids = np.arange(clear.size).reshape(clear.shape)
    a, b, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
        lo, hi = (
            (slice(None, -di or None), slice(max(-dj, 0), -max(dj, 0) or None)),
            (slice(di, None), slice(max(dj, 0), dj if dj < 0 else None)),
        )
        ok = clear[lo] & clear[hi]
        a.append(ids[lo][ok])
        b.append(ids[hi][ok])
        w.append(np.full(int(ok.sum()), step * math.hypot(di, dj)))
    a, b, w = map(np.concatenate, (a, b, w))
    graph = coo_matrix((w, (a, b)), shape=(clear.size,) * 2).tocsr()
    return float(dijkstra(graph, directed=False, indices=int(ids[start]))[int(ids[end])])


# ---------------------------------------------------------------- the castle
def front_doors_slope(world):
    import mesh_castle as C

    door, f = main_door(world), G._local(world)
    tris, attr, normal = world.payload_part("castle")
    mid = tris.mean(axis=1)
    rel = mid[:, [0, 2]] - door.plan
    across = rel @ np.array([door.out[1], -door.out[0]])
    face = (np.abs(rel @ door.out) < 0.3) & (normal[:, [0, 2]] @ door.out > 0.9) & (np.abs(across) < door.width / 2)
    face &= (mid[:, 1] > door.lo[1]) & (mid[:, 1] < door.hi[1])
    size = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    leaves = []
    for side in (-1, 1):
        own = face & (across * side > 0.0) & (attr[:, 1] != C.IRON)
        kinds = {int(k): float(size[own & (attr[:, 1] == k)].sum()) for k in np.unique(attr[own][:, 1])}
        leaves.append(max(kinds, key=kinds.get) == C.OAK)
    stone = np.all(attr == (4, C.REVEAL), axis=1) & (np.abs(rel @ door.out) < 1.5) & (np.abs(across) < door.width)
    lining = tris[stone & (mid[:, 1] > door.lo[1]) & (mid[:, 1] < door.hi[1] + 1.0)].reshape(-1, 3)
    wide = (
        float(np.ptp((lining[:, [0, 2]] - door.plan) @ np.array([door.out[1], -door.out[0]])))
        if len(lining)
        else door.width
    )
    willow = np.array(world.data()["meta"]["extras"]["willow"][:2], float)
    way = G.way(f, willow, G.steps_foot(world), G.open_ground(f))
    y = G.heights(world, way.line)
    grass = G.share(f, way.path, np.isin(f["surface"], GRASS))
    return settled(
        {
            "doorway_wide": wide,
            "doorway_high": float(lining[:, 1].max() - door.sill) if len(lining) else door.height,
            "oak": 100.0 * float(np.mean(leaves)),
            "rise": float(y[-1] - y[0]),
            "grass": grass,
            "higher_on_the_way": float(y.max() - door.sill),
        },
        {
            "leaves": [door.width, door.height],
            "way": G.length(way.line),
            "lowest_on_the_way": float(y.min() - y[-1]),
            "short_of_steps": way.gap,
        },
        "no walk reaches the steps" if way.gap > 5.0 else None,
        LESS_GRASS if 75.0 <= grass < limit("front-doors-slope-v1", "grass") else None,
    )


@functools.lru_cache(maxsize=None)
def courts(world, least_m2=60.0):
    """The open courts the castle's walls enclose: (the castle's grid, a label for each square, {label: its size})."""
    from scipy import ndimage as ndi

    grid, csd, _ = P._masses(world)
    lab, _ = ndi.label(csd.min(axis=-1) > 0.0)
    rim = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    size = np.bincount(lab.ravel()) * float(grid.texel_size()[0]) ** 2
    return grid, lab, {int(k): float(size[k]) for k in np.flatnonzero(size >= least_m2) if k and k not in rim}


SEAT_WIDE_M, SEAT_DEEP_M, SEAT_LOW_M, SEAT_HIGH_M = 0.45, 0.25, 0.15, 0.6


def courtyard_step(world):
    import mesh_castle as C

    grid, lab, sizes = courts(world)
    tris, attr, normal = world.payload_part("castle")
    level = (normal[:, 1] > 0.99) & (attr[:, 0] == 4) & (attr[:, 1] == C.PLAIN)
    flat_ = tris[level]
    mid = flat_.mean(axis=1)
    ij = tuple(np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(grid.to_texel(mid[:, 0], mid[:, 2]), lab.shape))
    ground = world.page_ground()(mid[:, 0], mid[:, 2])[0]
    near = np.isin(lab[ij], list(sizes)) & (mid[:, 1] - ground < 6.0) & (mid[:, 1] - ground > 0.05)
    own, court = flat_[near], lab[ij][near]
    found = []
    label = P.welded(own) if len(own) else np.zeros(0, int)
    steps = [(own[label == k], int(court[label == k][0])) for k in np.unique(label)]
    for t, c in steps:
        long_, deep = plan_size(t.reshape(-1, 3)[:, [0, 2]])
        if long_ < SEAT_WIDE_M or deep < SEAT_DEEP_M:
            continue
        y, plan = float(t[:, :, 1].mean()), t.reshape(-1, 3)[:, [0, 2]]
        ring = np.concatenate([plan + 0.35 * flat(b) for b in range(0, 360, 45)])
        below = [float(v) for v in world.page_ground()(ring[:, 0], ring[:, 1])[0]]
        below += [
            float(o[:, :, 1].mean())
            for o, _ in steps
            if np.linalg.norm(o.reshape(-1, 3)[:, None, [0, 2]] - plan[None], axis=2).min() < 0.1
        ]
        highs = [y - b for b in below if SEAT_LOW_M <= y - b <= SEAT_HIGH_M]
        if highs:
            found.append((c, min(highs, key=lambda h: abs(h - 0.42)), y))
    with_step = {c for c, _, _ in found}
    best = max(with_step, key=lambda c: sizes[c]) if with_step else None
    return {
        "courts_with_step": len(with_step),
        "court": sizes[best] if best else 0.0,
        "step_high": min((h for c, h, _ in found if c == best), key=lambda h: abs(h - 0.42)) if best else 0.0,
    }, {"courts": len(sizes), "steps": len(found), "stone_surfaces": len(steps)}


def owlery_bare_windows(world):
    windows = P.top_storeys(P.in_tower(world, "west-tower"), 1)
    tris = P.tower_tris(world, "west-tower")
    _, at, _ = P.tower_circle(world, "west-tower")
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    size = np.linalg.norm(normal, axis=1)
    mid = tris.mean(axis=1)
    rel = mid[:, [0, 2]] - at
    r = np.linalg.norm(rel, axis=1)
    out = (normal[:, [0, 2]] * rel).sum(axis=1) / np.maximum(size * r, 1e-9)
    lo, hi = min(p.sill for p in windows), max(p.hi[1] for p in windows)
    wall = (out > 0.9) & (mid[:, 1] > lo) & (mid[:, 1] < hi)
    order = np.argsort(r[wall])
    share = np.cumsum(size[wall][order]) / size[wall].sum()
    a, m, b = (float(np.interp(q, share, r[wall][order])) for q in (0.05, 0.5, 0.95))
    glazed = sum(all(p is not q for q in P.bare_windows(world)) for p in windows)
    return {"glazed_windows": glazed, "windows": len(windows), "out_of_round": 100.0 * max(b - m, m - a) / m}, {"wall_radius": m}


def carriage_steps(world):
    from scipy.spatial import cKDTree

    f, door, treads = G._local(world), main_door(world), P.treads(world)
    road = G.on_street(f) & (f["surface"] == G.EARTH) | (f["road"] > G.ROAD_INK)
    pts = np.column_stack([f["E"][road], f["N"][road]])
    low = treads[-1]
    e, n = np.meshgrid(np.linspace(low.lo[0], low.hi[0], 20), np.linspace(low.lo[2], low.hi[2], 20))
    box = np.column_stack([e.ravel(), n.ravel()])
    along = (box - door.plan) @ door.out
    front = box[along >= along.max() - 1.0]
    gap = max(float(cKDTree(pts).query(front)[0].min()) - _texel(f) / 2, 0.0)
    way = G.way(f, G.steps_foot(world), road & G.open_ground(f), G.open_ground(f))
    top = treads[0]
    corners = np.array([[a, b] for a in (top.lo[0], top.hi[0]) for b in (top.lo[2], top.hi[2])])
    tris, attr, normal = world.payload_part("castle")
    level = (
        tris[(normal[:, 1] > 0.99) & (np.abs(tris.mean(axis=1)[:, 1] - top.at[1]) < 0.02)].reshape(-1, 3)[:, [0, 2]]
        - door.plan
    )
    side = np.abs(level @ np.array([door.out[1], -door.out[0]])) < door.width
    deep = level[side] @ door.out
    foot = G.ground_at(world, G.steps_foot(world))
    return settled(
        {
            "road_to_step": gap,
            "steps": len(treads),
            "level_before_doors": float(deep[(deep > -1.0) & (deep < 15.0)].max(initial=0.0)),
            "steps_rise": float(top.at[1] - foot),
        },
        {"on_foot": None if way is None else G.length(way.line), "top_step_corners": np.round(corners, 1).tolist()},
        "no walk joins the road to the steps" if way is None else None,
    )


# ---------------------------------------------------------------- the village
def named_units(world, asset):
    units = [u for us in G.village(world).units.values() for u in us if u.asset == asset]
    if not units:
        raise ValueError(f"no {asset} in the built village")
    return units


def teashop_small(world):
    plan = {a: sum(u.outline.area for u in named_units(world, a)) for a in P.SHOP_NAMES}
    inns = ("three-broomsticks", "hogs-head")
    others = [v for a, v in plan.items() if a != "puddifoots" and a not in inns]
    mid, _ = G.front(world, "puddifoots")
    street = G.high_street(world)
    way, off = G.street_way(world, G.doorstep(world, "puddifoots"), "high-street")
    share = 100.0 * plan["puddifoots"] / float(np.median(others))
    return settled(
        {
            "plan_share": share,
            "plan": plan["puddifoots"],
            "from_high_street": abs(street.side(mid)),
            "way_from_high_street": G.length(way.line),
        },
        {
            "plans": {a: round(v) for a, v in plan.items()},
            "with_inns": 100.0 * plan["puddifoots"] / float(np.median([v for a, v in plan.items() if a != "puddifoots"])),
            "off_the_streets": off,
        },
        "it is smaller than the Hog's Head, but larger beside the other shops than the owner accepted"
        if share > limit("teashop-small-v1", "plan_share") and plan["puddifoots"] < plan["hogs-head"]
        else None,
    )


def high_street_windows(world):
    street, shops = G.high_street(world), {}
    for asset in P.SHOP_NAMES:
        mid, out = G.front(world, asset)
        to = street.nearest(mid) - mid
        if np.linalg.norm(to) > 15.0 or to @ out < 0.5 * np.linalg.norm(to):
            continue
        eye = G.ground_at(world, mid + out) + 1.6
        try:
            some = P.front_windows(world, asset)
        except ValueError:
            some = []
        shops[asset] = sum(bool(p.width >= 0.6 and p.sill < eye < p.hi[1]) for p in some)
    n = sum(v > 0 for v in shops.values())
    return {"shops_with_windows": n, "share": 100.0 * n / max(len(shops), 1), "shops": len(shops)}, {"windows": shops}


def first_faces(tris, out, step):
    """Looking straight in along -`out` over a lattice: for each cell (rows up, columns across), how far in the first
    surface lies from the foremost of all (inf if none), whether it faces the viewer, and the lattice's (across, up) places.
    `out` is a unit vector in (east, height, north)."""
    out = np.asarray(out, float)
    a = np.cross([0.0, 1.0, 0.0], out)
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0.0, 0.0])
    b = np.cross(out, a)
    q = np.stack([tris @ a, tris @ b, tris @ out], axis=-1)
    lo, hi = q.min(axis=(0, 1)), q.max(axis=(0, 1))
    u, v = (np.arange(lo[k] + step / 2, hi[k], step) for k in (0, 1))
    depth, front = np.full((len(v), len(u)), -np.inf), np.zeros((len(v), len(u)), bool)
    twice = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])
    for t, w in zip(q, twice):
        if abs(w) < 1e-10:
            continue
        i = slice(*np.searchsorted(u, [t[:, 0].min(), t[:, 0].max()]))
        j = slice(*np.searchsorted(v, [t[:, 1].min(), t[:, 1].max()]))
        x, y = np.meshgrid(u[i], v[j])
        l1 = ((t[1, 0] - x) * (t[2, 1] - y) - (t[1, 1] - y) * (t[2, 0] - x)) / w
        l2 = ((t[2, 0] - x) * (t[0, 1] - y) - (t[2, 1] - y) * (t[0, 0] - x)) / w
        l3 = 1.0 - l1 - l2
        z = l1 * t[0, 2] + l2 * t[1, 2] + l3 * t[2, 2]
        near = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9) & (z > depth[j, i])
        depth[j, i] = np.where(near, z, depth[j, i])
        front[j, i] = np.where(near, w > 0.0, front[j, i])
    return hi[2] - depth, front, (u, v)


def _house(world, tris):
    """Which of a building's triangles stand on the house itself, not on a fence or gate about it: those over the plan of
    its walls, the upright surfaces that rise well above a fence."""
    import shapely

    mid = tris.mean(axis=1)
    high = mid[:, 1] - world.page_ground()(mid[:, 0], mid[:, 2])[0]
    outline = shapely.MultiPoint(tris[high > 3.0].reshape(-1, 3)[:, [0, 2]]).convex_hull
    return shapely.distance(outline, shapely.points(mid[:, [0, 2]])) <= 0.05


def shack_sealed(world, step=0.05):
    import materials
    from scipy import ndimage as ndi

    tris, attr, normal = world.payload_part("shrieking-shack")
    tris, attr, normal = (v[_house(world, tris)] for v in (tris, attr, normal))
    size = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    upright = np.abs(normal[:, 1]) < 0.1
    turn = np.degrees(np.arctan2(normal[upright, 0], normal[upright, 2])) % 90.0
    way = np.exp(1j * np.radians(4.0 * turn)) @ size[upright]
    on = (math.degrees(math.atan2(way.imag, way.real)) / 4.0) % 90.0
    outs = [np.array([flat(on + k)[0], 0.0, flat(on + k)[1]]) for k in (0.0, 90.0, 180.0, 270.0)] + [
        np.array([0.0, 1.0, 0.0])
    ]
    wide, high = round(0.6 / step), round(0.4 / step)
    ways, largest, by_side = 0, 0.0, []
    for out in outs:
        depth, front, _ = first_faces(tris, out, step)
        met = np.isfinite(depth)
        inside = ndi.binary_fill_holes(met)
        gap = (met & ~front) | (inside & ~met)
        lab, n = ndi.label(gap)
        for k in range(1, n + 1):
            own = lab == k
            largest = max(largest, float(own.sum()) * step * step)
            ways += clear_rectangle(own, wide, high) or clear_rectangle(own, high, wide)
        by_side.append(round(100.0 * float(gap.sum()) / max(int(inside.sum()), 1), 2))
    here = {tuple(a) for a in attr.tolist()}
    open_doors = 0 if tuple(materials.code("door-boarded")) in here else 1
    open_doors += sum(tuple(materials.code(n)) in here for n in P.DOORS if n != "door-boarded")
    return {"ways_in": ways, "open_doors": open_doors, "largest_gap": largest}, {"open_share_by_side": by_side}


# ---------------------------------------------------------------- the station, the pitch and the walls
def station_ground(world, reach=150.0):
    import shapely

    f = G._local(world)
    outline = shapely.MultiPoint(world.payload_part("station")[0].reshape(-1, 3)[:, [0, 2]]).convex_hull
    [door] = P.station_doors(world, True)
    return f, door, np.hypot(f["E"] - door.plan[0], f["N"] - door.plan[1]) <= reach, outline


def station_earth_track(world):
    f, door, near, _ = station_ground(world)
    road, earth = G.on_street(f), f["surface"] == G.EARTH
    outside = door.plan + 1.5 * door.out
    way, _ = G.street_way(world, outside, G.gates(world, 5.0))
    first = G.resampled(way.path, 0.5)[:61]
    about, start = 100.0 * float(earth[road & near].mean()), 100.0 * float(earth[G.texels(f, first)].mean())
    return settled(
        {"earth_about": about, "earth_first_30m": start},
        {
            "road_squares": int((road & near).sum()),
            "way_starts": outside.round(1).tolist(),
            "earth_from": 0.5 * float(np.argmax(earth[G.texels(f, first)])),
        },
        "the road is earth, but less of its start than the owner accepted"
        if about >= 60.0 and 50.0 <= start < limit("station-earth-track-v1", "earth_first_30m")
        else None,
    )


COACH_M, LANE_M = (3.0, 8.0), 6.0


def coaches_on(open_, step, wide=COACH_M[0], long_=COACH_M[1], lane=LANE_M):
    """The most coaches that stand side by side in rows on the open cells of a lattice whose columns run across them, two
    rows to a shared lane: each needs its own place and the lane before it clear."""
    w, n, m = (int(round(v / step)) for v in (wide, long_, lane))
    total = np.pad(np.cumsum(np.cumsum(open_, axis=0), axis=1), ((1, 0), (1, 0)))
    rows, cols = open_.shape

    def full(i, h):
        """For each column, whether the block w wide and h high from row i up is all open."""
        if i < 0 or i + h > rows:
            return np.zeros(max(cols - w + 1, 0), bool)
        return total[i + h, w:] - total[i, w:] - total[i + h, :-w] + total[i, :-w] == w * h

    def row(ok):
        """The most places w wide side by side."""
        count, k = 0, 0
        while k < len(ok):
            if ok[k]:
                count, k = count + 1, k + w
            else:
                k += 1
        return count

    period, best = 2 * n + m, 0
    for start in range(0, -period, -max(1, int(round(1.0 / step)))):
        n_here = 0
        for i in range(start, rows, period):
            alley = full(i + n, m)
            n_here += row(full(i, n) & alley) + row(full(i + n + m, n) & alley)
        best = max(best, n_here)
    return best


def coach_park(world, step=0.5):
    from scipy import ndimage as ndi

    f, door, near, station = station_ground(world)
    texel = _texel(f)
    steep = np.hypot(*np.gradient(f["ground"], texel))
    al = P.alignment(world)
    rails = np.concatenate([al.loop.xz, al.main.xz[al.main.s <= al.portal_s]])
    from scipy.spatial import cKDTree
    import shapely

    clear = (G.on_street(f) | np.isin(f["surface"], GRASS)) & G.open_ground(f) & near & (steep <= 0.05)
    clear &= cKDTree(rails).query(np.column_stack([f["E"].ravel(), f["N"].ravel()]))[0].reshape(clear.shape) > 3.0
    clear &= ~shapely.contains_xy(station, f["E"].ravel(), f["N"].ravel()).reshape(clear.shape)
    lab, _ = ndi.label(clear)
    one, _ = G.nearest_texel(f, clear, door.plan + 1.5 * door.out)
    own = lab == lab[one][0]
    best = (0, 0.0)
    r = np.arange(-160.0, 160.0, step)
    u, v = np.meshgrid(r, r)
    for turn in np.arange(0.0, 180.0, 10.0):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        at = door.plan + np.column_stack([(c * u - s * v).ravel(), (s * u + c * v).ravel()])
        best = max(best, (coaches_on(own[G.texels(f, at)].reshape(u.shape), step), turn))
    area = float(own.sum()) * texel**2
    return {"coaches": best[0], "packed_solid": area / (COACH_M[0] * COACH_M[1]), "ground": area}, {
        "rows_turned": best[1]
    }


def field_paint(world, uv, pix=0.02):
    """How much of each place on the pitch (n, 2; metres along it and across from its middle) the page paints white, as a
    pixel `pix` across sees it: {"edge", "circle", "arcs"}, by frag4.glsl's pitchAlb, its sizes read from there."""
    import re
    from pathlib import Path

    glsl = (Path(__file__).resolve().parents[1] / "src" / "frag4.glsl").read_text(encoding="utf-8")
    line, scoring = (float(re.search(rf"#define {name} ([0-9.]+)", glsl)[1]) for name in ("PAINT_M", "SCORING_M"))
    [(ring, ring_wide)] = re.findall(r"lineShare\(length\(q\) - ([0-9.]+), ([0-9.]+), pix\)", glsl)
    field = np.array(world.data()["meta"]["pitch"]["field"], float)

    def share(d, wide):
        lo, hi = (np.clip(d + k * pix, -0.5 * wide, 0.5 * wide) for k in (-0.5, 0.5))
        return (hi - lo) / pix

    q = np.asarray(uv, float)
    e = q / field
    r = np.hypot(*e.T)
    d = (r - 1.0) * (r + 1e-6) / (np.hypot(*(e / field).T) + 1e-7)
    near = r <= 1.1
    arcs = share(np.hypot(np.abs(q[:, 0]) - field[0], q[:, 1]) - scoring, line) * np.clip(0.5 - d / pix, 0.0, 1.0)
    edge = share(d + 0.5 * line, line)
    return {"edge": edge * near, "circle": share(np.hypot(*q.T) - float(ring), float(ring_wide)), "arcs": arcs * near}


def painted_across(world, name, way, reach, step=0.01):
    """The farthest apart two painted places lie on a straight line through the field's middle, along `way`."""
    s = np.arange(-reach, reach + step, step)
    on = np.flatnonzero(field_paint(world, s[:, None] * np.asarray(way, float))[name] >= 0.5)
    return float(s[on[-1]] - s[on[0]]) if len(on) else 0.0


def pitch_oval(world):
    """The field's boundary line as the page paints it, to its outer edge; and, to compare, the squares of the 2 m layer
    the line covers, which reach up to half a square beyond it."""
    import shapely

    f = G._local(world)
    own = f["surface"] == 6
    pts = np.column_stack([f["E"][own], f["N"][own]])
    half = _texel(f) / 2
    round_ = shapely.buffer(shapely.MultiPoint(pts), half)
    c = np.array(shapely.oriented_envelope(shapely.union_all(round_)).exterior.coords)
    squares = sorted((float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))), reverse=True)
    a, b = (painted_across(world, "edge", way, 110.0) for way in ((1.0, 0.0), (0.0, 1.0)))
    end = a / 2 - painted_across(world, "arcs", (1.0, 0.0), 75.0) / 2
    book = (500 * 0.3048, 180 * 0.3048)
    return {
        "length_off": 100.0 * abs(a / book[0] - 1.0),
        "width_off": 100.0 * abs(b / book[1] - 1.0),
        "length": a,
        "width": b,
    }, {
        "squares": np.round(squares, 1).tolist(),
        "squares_area_share": float(own.sum()) * _texel(f) ** 2 / (math.pi / 4 * a * b),
        "centre_circle": painted_across(world, "circle", (1.0, 0.0), 5.0),
        "scoring_areas_in_from_ends": end,
    }


@functools.lru_cache(maxsize=None)
def boundary_wall(world, least_long=60.0):
    """Places along the school's boundary wall, every metre or so: (in plan, its top above the ground on its two sides)."""
    import mesh_grounds

    tris, attr, _ = world.payload_part("grounds-walls")
    own = tris[np.all(attr == mesh_grounds.WALL_STONE, axis=1)]
    label = P.welded(own, 0.05)
    out = []
    page = world.page_ground()
    for k in np.unique(label):
        pts = filled(own[label == k], 0.5) if (label == k).sum() < 4000 else own[label == k].reshape(-1, 3)
        if np.linalg.norm(np.ptp(pts[:, [0, 2]], axis=0)) < least_long:
            continue
        cell = np.floor(pts[:, [0, 2]]).astype(int)
        key, back = np.unique(cell, axis=0, return_inverse=True)
        top = np.full(len(key), -np.inf)
        np.maximum.at(top, back.ravel(), pts[:, 1])
        out.append(np.column_stack([key + 0.5, top]))
    if not out:
        raise ValueError("no long wall stands in the grounds")
    at = np.concatenate(out)
    ring = np.array([flat(b) for b in range(0, 360, 30)]) * 1.5
    y = np.stack([page(at[:, 0] + d[0], at[:, 1] + d[1])[0] for d in ring], axis=1)
    return at[:, :2], at[:, 2:] - np.column_stack([y.max(axis=1), y.min(axis=1)])


def boundary_wall_climb(world):
    import shapely

    at, high = boundary_wall(world)
    street = G.high_street(world).line
    line = shapely.LineString([np.array(street.interpolate(0.5, normalized=True).coords[0]), G.castle_centre(world)])
    off = shapely.distance(line, shapely.points(at))
    near = off <= 1.5
    if not near.any():
        return {
            "crossings": 0,
            "wall_high": 0.0,
            "wall_high_all_round": float(np.median(high.mean(axis=1))),
            "from_gates": 999.0,
        }, {}
    along = np.array([line.project(shapely.Point(p)) for p in at[near]])
    order = np.argsort(along)
    group = np.concatenate([[0], np.cumsum(np.diff(along[order]) > 10.0)])
    crossings = [float(np.median(high[near][order][group == k].mean(axis=1))) for k in np.unique(group)]
    where = [at[near][order][group == k].mean(axis=0) for k in np.unique(group)]
    k = int(np.argmax(crossings))
    return settled(
        {
            "crossings": len(crossings),
            "wall_high": crossings[k],
            "wall_high_all_round": float(np.median(high.mean(axis=1))),
            "from_gates": math.dist(where[k], G.gates(world, 0.0)),
        },
        {
            "heights_at_crossings": np.round(crossings, 2).tolist(),
            "crossing": where[k].round(1).tolist(),
            "wall_places": len(at),
        },
        "a wall of 2.5 to 3 m: whether that is low enough is the owner's to say" if 2.5 < crossings[k] <= 3.0 else None,
    )


# ---------------------------------------------------------------- walks
def doors_to_forest(world):
    from scipy import ndimage as ndi

    f, start = G._local(world), G.steps_foot(world)
    wood = G.forest(world)[0]
    edge = ndi.binary_dilation(wood, np.ones((3, 3), bool)) & ~wood
    way = G.way(f, start, edge & G.open_ground(f), G.open_ground(f))
    if way is None:
        return settled({"longer_by": 999.0, "grass": 0.0, "walk": 999.0}, {}, "no walk reaches the Forest's edge")
    straight = math.dist(way.line[0], way.line[-1])
    grass = G.share(f, way.path, np.isin(f["surface"], GRASS))
    return settled(
        {"longer_by": 100.0 * (G.length(way.line) / straight - 1.0), "grass": grass, "walk": G.length(way.line)},
        {"ends": way.line[-1].round(1).tolist(), "straight_from_foot": math.dist(start, way.line[-1])},
        LESS_GRASS if 87.0 <= grass < limit("doors-to-forest-v1", "grass") else None,
    )


def dog_round_hut(world, step=0.05, reach=14.0):
    from scipy import ndimage as ndi

    front, back = hut_door(world), hut_door(world, True)
    mid = (front.plan + back.plan) / 2
    n = int(2 * reach / step)
    page = world.page_ground()

    def taken(assets):
        full = np.zeros((n, n), bool)
        for asset in assets:
            tris = world.payload_part(asset)[0]
            near = (np.abs(tris[:, :, [0, 2]].mean(axis=1) - mid) < reach + 1.0).all(axis=1)
            pts = filled(tris[near], step * 0.8)
            high = pts[:, 1] - page(pts[:, 0], pts[:, 2])[0]
            pts = pts[(high > 0.1) & (high < 0.9)]
            ij = np.floor((pts[:, [0, 2]] - mid + reach) / step).astype(int)
            ok = ((ij >= 0) & (ij < n)).all(axis=1)
            full[tuple(ij[ok].T)] = True
        return ndi.distance_transform_edt(~full) * step - step / 2

    cell = lambda p: tuple(np.floor((p - mid + reach) / step).astype(int))  # noqa: E731
    start, end = cell(back.plan + 1.0 * back.out), cell(front.plan + 1.0 * front.out)
    room, bare = taken(("hut", "hut-garden")), taken(("hut",))
    wide = 0.0
    for half in np.arange(0.05, 1.5, 0.05):
        lab, _ = ndi.label(room >= half)
        if lab[start] and lab[start] == lab[end]:
            wide = 2.0 * half
        else:
            break
    way = lattice_walk(room >= 0.3, step, start, end)
    direct = lattice_walk(bare >= 0.3, step, start, end)
    return {
        "way_wide": wide,
        "longer_by": 100.0 * (way / direct - 1.0) if math.isfinite(way) else 999.0,
        "way": min(way, 999.0),
    }, {"straight_round": direct}


# ---------------------------------------------------------------- the hut's pumpkins and the Willow
SHED_M = (2.0, 1.8, 1.2)


def pumpkin_shed(world):
    import materials

    tris, attr, _ = world.payload_part("hut-garden")
    own = tris[np.all(attr == materials.code("pumpkin"), axis=1)]
    label = P.welded(own, 1e-3)
    page, found = world.page_ground(), []
    for k in np.unique(label):
        pts = own[label == k].reshape(-1, 3)
        wide, deep = plan_size(pts[:, [0, 2]])
        mid = pts.mean(axis=0)
        high = float(pts[:, 1].max() - page(mid[:1], mid[2:])[0][0])
        sizes = sorted((wide, deep, high), reverse=True)
        found.append((min(100.0 * s / m for s, m in zip(sizes, SHED_M)), wide, high))
    found.sort(reverse=True)
    return {
        "pumpkins": sum(s >= 75.0 for s, _, _ in found),
        "largest_across": max(w for _, w, _ in found),
        "largest_high": max(h for _, _, h in found),
        "least_share": found[0][0],
    }, {"pumpkins_in_all": len(found), "shares": [round(s) for s, _, _ in found]}


def willow_knot_reach(world, step=0.05):
    import materials
    from scipy import ndimage as ndi

    tris, attr, normal = world.payload_part("willow")
    own = np.all(attr == materials.code("willow-knot"), axis=1)
    pts = tris[own].reshape(-1, 3)
    knot = (pts.min(axis=0) + pts.max(axis=0)) / 2
    axis = np.array(world.data()["meta"]["extras"]["willow"][:2], float)
    page = world.page_ground()
    out = normal[own].mean(axis=0)[[0, 2]]
    out /= np.linalg.norm(out)
    up = float(knot[1] - page(knot[:1], knot[2:])[0][0])
    n = int(6.0 / step)
    full = np.zeros((n, n), bool)
    near = (np.abs(tris[:, :, [0, 2]].mean(axis=1) - knot[[0, 2]]) < 4.0).all(axis=1) & ~own
    wood = filled(tris[near], step * 0.8)
    high = wood[:, 1] - page(wood[:, 0], wood[:, 2])[0]
    wood = wood[(high > 0.02) & (high < 0.35)]
    ij = np.floor((wood[:, [0, 2]] - knot[[0, 2]] + 3.0) / step).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(axis=1)
    full[tuple(ij[ok].T)] = True
    room = ndi.distance_transform_edt(~full) * step
    g = (np.arange(n) + 0.5) * step - 3.0
    e, north = np.meshgrid(g, g, indexing="ij")
    stand = (room >= 0.1) & (np.hypot(e + knot[0] - axis[0], north + knot[2] - axis[1]) > math.dist(knot[[0, 2]], axis))
    off = np.where(stand, np.hypot(e, north), np.inf)
    at, face = spread_over(tris[own], 60)
    ring = np.array(
        [d * flat(b) for d in (1.0, 2.0, 3.0, 4.0) for b in math.degrees(math.atan2(*out)) + np.arange(-60.0, 61.0, 15.0)]
    )
    eyes = np.array(
        [[knot[0] + x, page(np.array([knot[0] + x]), np.array([knot[2] + y]))[0][0] + 0.3, knot[2] + y] for x, y in ring]
    )
    seen = in_view(world, eyes, at, face, off=0.01)[0]
    return {
        "knot_up": up,
        "knot_from_middle": math.dist(knot[[0, 2]], axis),
        "knot_in_view": float(seen.max()),
        "lawn_from_knot": float(off.min()),
    }, {"knot": knot.round(2).tolist(), "best_eye": eyes[int(np.argmax(seen))].round(2).tolist()}


def branch(tris):
    """(length, thickness) of one branch from its surface: along its own axis, and on average, as a tube of that length."""
    pts = tris.reshape(-1, 3)
    rel = pts - pts.mean(axis=0)
    long_ = float(np.ptp(rel @ np.linalg.svd(rel, full_matrices=False)[2][0]))
    skin = float(np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2)
    return long_, skin / (math.pi * long_)


def willow_whips(world):
    import materials

    tris, attr, _ = world.payload_part("willow")
    other = [np.all(attr == materials.code(n), axis=1) for n in ("willow-knot", "willow-root-hole", "willow-leaves")]
    wood = tris[~np.any(other, axis=0)]
    [hole] = P.PARTS["willow/roots/hole"].find(world)
    label = P.welded(wood, 1e-3)
    order = np.argsort(label, kind="stable")
    near, whips, everywhere, above, thin, everywhere_thin = 0, 0, 0, [], [], []
    for own in np.split(wood[order], np.flatnonzero(np.diff(label[order])) + 1):
        pts = own.reshape(-1, 3)
        long_, thick = branch(own)
        slender = 0.0 < thick <= 0.030 + 5e-4 and long_ >= 50.0 * thick
        everywhere += slender
        everywhere_thin.append(thick)
        side = np.maximum(np.maximum(hole.lo[[0, 2]] - pts[:, [0, 2]], pts[:, [0, 2]] - hole.hi[[0, 2]]), 0.0)
        over = (np.hypot(*side.T) <= 1.0) & (pts[:, 1] >= hole.hi[1] - 0.5)
        if over.any() and thick <= 0.1:
            above.append(float(pts[over, 1].min() - hole.hi[1]))
        if (over & (pts[:, 1] <= hole.hi[1] + 2.0)).any():
            near += 1
            thin.append(thick)
            whips += slender
    return {
        "whips": whips,
        "nearest_above": min(above, default=99.0),
        "thinnest": min(thin, default=9.0),
        "whips_in_all": everywhere,
    }, {"branches": int(label.max()) + 1, "wood_by_the_hole": near, "thinnest_branch": min(everywhere_thin)}


# ---------------------------------------------------------------- the Forest's trees
def widest_drawn(world, trees, species="oak", up=1.3):
    """For each tree, the widest trunk any of a species' drawings would give it at chest height: a bound where the page's own
    choice is not certain."""
    kit = world.kit()
    out = np.zeros(len(trees.at))
    for v in range(len(kit["variants"])):
        if kit["variants"][v]["species"] == species:
            out = np.maximum(out, _forced_width(world, trees, v, up))
    return out


def _forced_width(world, trees, k, up):
    kit = world.kit()
    v = kit["variants"][k]
    level = v["levels"][0]
    idx = np.asarray(level["idx"])
    wood = np.asarray(level["pos"], float)[idx[np.asarray(level["attr"])[idx[:, 0], 0] == 0]]
    turn = np.radians(np.arange(0.0, 180.0, 15.0))
    across = np.column_stack([np.cos(turn), np.sin(turn)])
    return np.array(
        [P._width_at(wood, up * v["height"] / h, across) * c / v["crown_r"] for h, c in zip(trees.height, trees.crown)]
    )


def cabin_oak(world):
    door = hut_door(world)
    trees, kinds = grown(world, door.plan - 111.0, door.plan + 111.0)
    near = apart(door.plan, trees.at) <= 110.0
    oaks, unsure = picked(trees, near & (kinds == "oak")), picked(trees, near & (kinds == "") & ~trees.conifer)
    wide = P.trunk_widths(world.kit(), oaks)
    grid = face_grid(door)
    best = (0.0, 999.0, 0.0)
    for k in np.argsort(-wide):
        to = (door.plan - oaks.at[k]) / math.dist(door.plan, oaks.at[k])
        side = np.array([to[1], -to[0]])
        at = np.array([oaks.at[k] + s * (wide[k] / 2 + 0.15) * side - 0.3 * to for s in (-1, 1)])
        eyes = at_height(at, world.page_ground()(at[:, 0], at[:, 1])[0] + 1.5)
        seen = 100.0 * float(T.every(world, eyes, grid)[0].mean(axis=1).max())
        if seen >= 50.0:
            best = (float(wide[k]), math.dist(oaks.at[k], door.plan), seen)
            break
    could = float(widest_drawn(world, unsure).max(initial=0.0))
    return settled(
        {"trunk_wide": best[0], "from_door": best[1], "door_in_view": best[2], "oaks": len(wide)},
        {"widest_of_all": float(wide.max(initial=0.0)), "not_certain": len(unsure.at), "widest_not_certain": could},
        "wide enough for two only one behind the other: that is the owner's to say" if 0.6 <= best[0] < 0.7 else None,
        "an oak whose drawing is not certain could be broad enough" if best[0] < 0.7 <= could else None,
    )


def apart_from(line, at):
    return np.hypot(*(np.asarray(line) - np.asarray(at)).T)


def forest_line(world, name="grawps-clearing"):
    """The walk by the Forest path to the point of it nearest a named clearing, then straight on to it."""
    import shapely
    from tools.canon_measure_forest import _onward_line, _path_line

    p, patch = G.forest_path(world), G.clearing(world, name)
    away = lambda at: patch.distance(shapely.Point(at))  # noqa: E731
    piece = min(p.pieces, key=lambda s: away(s.at))
    line = _path_line(world, piece)
    if len(p.beyond) and away(nearest := min(p.beyond, key=away)) < away(piece.at):
        onward = _onward_line(world)
        line = onward[: 1 + int(np.argmin(apart_from(onward, nearest)))]
    end = np.array(shapely.shortest_line(shapely.Point(line[-1]), patch).coords[-1])
    return np.concatenate([line, end[None]]), G.length(line)


@functools.lru_cache(maxsize=None)
def forest_depth(world):
    """How deep in the Forbidden Forest each square of the page's Forest layer lies, clearings and all, from its outer edge."""
    from scipy import ndimage as ndi

    grid, body = P.forest_body(world)
    return grid, ndi.distance_transform_edt(ndi.binary_fill_holes(body)) * float(grid.texel_size()[0])


def deep_at(world, pts):
    grid, deep = forest_depth(world)
    pts = np.atleast_2d(pts)
    return deep[
        tuple(np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(grid.to_texel(pts[:, 0], pts[:, 1]), deep.shape))
    ]


BRANCH_FROM_M, LOW_WOOD_M = 0.5, 6.0


@functools.lru_cache(maxsize=None)
def wood_of(world, k, step=0.12):
    """Places over all the wood of one of the kit's drawings, no more than `step` apart, in its own frame."""
    level = world.kit()["variants"][k]["levels"][0]
    idx = np.asarray(level["idx"])
    return filled(np.asarray(level["pos"], float)[idx[np.asarray(level["attr"])[idx[:, 0], 0] == T.BARK]], step)


def low_growth(world, trees, picks, k, turn):
    """The places of one tree's wood outside its trunk, in (east, height above its foot, north)."""
    v = world.kit()["variants"][picks[k]]
    wide, tall = trees.crown[k] / v["crown_r"], trees.height[k] / v["height"]
    pts = wood_of(world, int(picks[k]))
    pts = pts[pts[:, 1] * tall < LOW_WOOD_M]
    c, s = math.cos(turn), math.sin(turn)
    out = np.column_stack(
        [(c * pts[:, 0] - s * pts[:, 2]) * wide, pts[:, 1] * tall, (s * pts[:, 0] + c * pts[:, 2]) * wide]
    )
    trunk = max(float(trees.trunk[k]), v["trunk_r"] * wide)
    return out[np.hypot(out[:, 0], out[:, 2]) > 1.25 * trunk + 0.1]  # and past the flare at its foot


def branches_on(world, some, line, low=2.0, high=3.0, half=0.5):
    """For each tree by a straight or bent line: (how far along it, whether a branch reaches into the way under `low`, under
    `high`, whether its drawing is certain). Where it is not, whether any of its class's drawings has wood so low that far
    out from its trunk, whichever way it is turned."""
    import shapely

    route = shapely.LineString(line)
    near = np.flatnonzero(shapely.distance(route, shapely.points(some.trees.at)) <= some.trees.crown * 1.2 + half)
    page, out = world.page_ground(), []

    def reaches(k, which, turn):
        pts = low_growth(world, some.trees, {k: which}, k, turn)
        plan = pts[:, [0, 2]] + some.trees.at[k]
        pts, plan = pts[pts[:, 1] < high + 6.0], plan[pts[:, 1] < high + 6.0]
        own = shapely.distance(route, shapely.points(plan)) <= half
        up = some.base[k] + pts[own, 1] - page(plan[own, 0], plan[own, 1])[0]
        up = up[up >= BRANCH_FROM_M]
        return (up < low).any(), (up < high).any()

    for k in near:
        along = float(route.project(shapely.Point(some.trees.at[k])))
        if some.variant[k] >= 0:
            got = [reaches(k, some.variant[k], some.turn[k])]
        else:
            same = [n for n, v in enumerate(world.kit()["variants"]) if v["conifer"] == some.trees.conifer[k]]
            off = float(shapely.distance(route, shapely.Point(some.trees.at[k]))) - half
            near_line = np.array(route.interpolate(along).coords[0])
            drop = some.base[k] - page(near_line[:1], near_line[1:])[0][0]
            got = []
            for n in same:
                pts = low_growth(world, some.trees, {k: n}, k, 0.0)
                up = pts[np.hypot(pts[:, 0], pts[:, 2]) >= off, 1] + drop
                up = up[up >= BRANCH_FROM_M - 0.5]
                got.append(((up < low + 0.5).any(), (up < high + 0.5).any()))
        out.append((along, *(bool(any(g[n] for g in got)) for n in (0, 1)), some.variant[k] >= 0))
    return out


def most_within(found, flag, stretch=50.0):
    """The most trees flagged within any `stretch` metres of a line."""
    at = np.sort([f[0] for f in found if f[flag]])
    return max((int(np.searchsorted(at, a + stretch, side="right") - k) for k, a in enumerate(at)), default=0)


def forest_low_branches(world, lines=100, deep_m=300.0):
    line, _ = forest_line(world)
    pts = G.resampled(line, 5.0)
    deep = deep_at(world, pts) >= deep_m
    if not deep.any():
        return settled(
            {"on_foot": 0, "riding": 0, "deep_walk": 0.0, "lines_on_foot": 0.0}, {}, "the walk never gets so deep"
        )
    way = pts[int(np.argmax(deep)) :]
    found = branches_on(world, T.stand_about(world, way), way)
    sure = [f for f in found if f[3]]
    on_foot, riding = most_within(sure, 1), most_within(sure, 2)
    could = [most_within(found, k) for k in (1, 2)]
    grid, depth = forest_depth(world)
    e, n = grid.to_world(*np.nonzero(depth >= deep_m + 30.0))
    near = np.maximum(np.abs(e), np.abs(n)) < G.PLANTATIONS_FROM_M / math.sqrt(2.0) - 150.0
    e, n = e[near], n[near]
    pick = np.linspace(0, len(e) - 1, lines).astype(int)
    hits = []
    for i, k in enumerate(pick):
        a = np.array([e[k], n[k]]) - 25.0 * flat(37.0 * i)
        some = T.stand_about(world, np.array([a, a + 50.0 * flat(37.0 * i)]))
        some = some._replace(variant=np.where(some.variant < 0, some.variant.max(), some.variant))  # any one will do here
        by = branches_on(world, some, np.array([a, a + 50.0 * flat(37.0 * i)]))
        hits.append([most_within(by, k) for k in (1, 2)])
    hits = np.array(hits)
    return settled(
        {
            "on_foot": on_foot,
            "riding": riding,
            "deep_walk": 5.0 * float(len(way) - 1),
            "lines_on_foot": 100.0 * float((hits[:, 0] >= 2).mean()),
        },
        {
            "trees_by_the_walk": len(found),
            "if_uncertain_trees_had_them": could,
            "lines_riding": 100.0 * float((hits[:, 1] >= 2).mean()),
            "lines_with_one_on_foot": 100.0 * float((hits[:, 0] >= 1).mean()),
        },
        "trees whose drawing is not certain could make up the number" if min(on_foot, riding) < 2 <= min(could) else None,
    )


def centaur_clearing(world):
    import shapely
    from scipy.spatial import cKDTree

    f, best, each = G._local(world), None, {}
    named = {c["id"] for c in world.data()["meta"]["clearings"]}
    for name in ("centaurs-clearing", "grawps-clearing", "aragogs-hollow"):
        if name not in named:
            continue
        patch = G.clearing(world, name)
        lo, hi = np.array(patch.bounds[:2]) - 26.0, np.array(patch.bounds[2:]) + 26.0
        trees = G.standing_trees(world, lo, hi)
        e, n = (v.ravel() for v in np.meshgrid(np.arange(lo[0], hi[0], 1.0), np.arange(lo[1], hi[1], 1.0)))
        off = shapely.distance(patch, shapely.points(e, n))
        pts = np.column_stack([e, n])
        inside, belt = off == 0.0, (off > 0.0) & (off <= 20.0)
        i = G.texels(f, pts[inside])
        dry = (f["water"][i] <= 0.0) & (f["surface"][i] != 2)
        room = cKDTree(trees.at).query(pts[inside])[0]
        open_ = float((dry & (room >= 1.5)).sum())
        under = np.array([len(k) for k in cKDTree(trees.at).query_ball_point(pts[belt], 6.0)]) > 0
        close = np.flatnonzero(under)
        near = cKDTree(trees.at).query_ball_point(pts[belt][close], 6.0)
        q = pts[belt][close]
        under[close] = [bool((np.linalg.norm(trees.at[k] - p, axis=1) <= trees.crown[k]).any()) for p, k in zip(q, near)]
        outline = np.array(patch.exterior.coords)
        got = (open_, float(deep_at(world, G.resampled(outline, 5.0)).min()), 100.0 * float(under.mean()), name)
        each[name] = [round(v, 1) for v in got[:3]]
        score = min(got[0] / 500.0, got[1] / 300.0, got[2] / 80.0)
        if best is None or score > best[0]:
            best = (score, got)
    open_, deep, canopy, name = best[1]
    return {"open_ground": open_, "depth": deep, "canopy_round": canopy}, {"clearing": name, "each": each}


def oak_party_cover(world):
    from scipy.spatial import cKDTree

    f, p = G._local(world), G.forest_path(world)
    path = np.concatenate([np.column_stack([f["E"][p.mask], f["N"][p.mask]]), p.beyond])
    trees, kinds = grown(world, path.min(axis=0) - 8.0, path.max(axis=0) + 8.0)
    near = np.maximum(cKDTree(path).query(trees.at)[0] - _texel(f) / 2, 0.0) <= 3.0
    oaks = picked(trees, near & (kinds == "oak"))
    wide = P.trunk_widths(world.kit(), oaks)
    leaves = 0.0
    if len(wide):
        k = int(np.argmax(wide))
        v = world.kit()["variants"][P.variants(world.kit(), oaks)[k]]
        leaves = float(v["crown_base"] / v["height"] * oaks.height[k])
    return {
        "trunk_wide": float(wide.max(initial=0.0)),
        "oak_high": float(oaks.height.max(initial=0.0)),
        "oaks": len(wide),
        "low_leaves": leaves,
    }, {
        "not_certain": int((near & (kinds == "") & ~trees.conifer).sum()),
        "tallest_tree_by_path": float(trees.height[near].max(initial=0.0)),
    }


def grawp_pines(world, reach=60.0):
    import shapely

    patch = G.clearing(world, "grawps-clearing")
    lo, hi = np.array(patch.bounds[:2]) - reach, np.array(patch.bounds[2:]) + reach
    trees, kinds = grown(world, lo, hi)
    near = shapely.distance(patch, shapely.points(trees.at)) <= reach
    pine = near & ((kinds == "scots-pine") | ((kinds == "") & trees.conifer))
    high = trees.height[pine]
    return {
        "pines": int(((high >= 5.5) & (high <= 6.7)).sum()),
        "shortest": float(high.min(initial=99.0)),
        "pines_in_all": int(pine.sum()),
    }, {"shortest_tree": float(trees.height[near].min(initial=99.0))}


PROCEDURES = {
    "front-doors-slope-v1": front_doors_slope,
    "courtyard-step-v1": courtyard_step,
    "owlery-bare-windows-v1": owlery_bare_windows,
    "carriage-steps-v1": carriage_steps,
    "teashop-small-v1": teashop_small,
    "high-street-windows-v1": high_street_windows,
    "shack-sealed-v1": shack_sealed,
    "station-earth-track-v1": station_earth_track,
    "coach-park-v1": coach_park,
    "pitch-oval-v1": pitch_oval,
    "boundary-wall-climb-v1": boundary_wall_climb,
    "doors-to-forest-v1": doors_to_forest,
    "dog-round-hut-v1": dog_round_hut,
    "pumpkin-shed-v1": pumpkin_shed,
    "willow-knot-v1": willow_knot_reach,
    "willow-whips-v1": willow_whips,
    "cabin-oak-v1": cabin_oak,
    "forest-low-branches-v1": forest_low_branches,
    "centaur-clearing-v1": centaur_clearing,
    "oak-party-cover-v1": oak_party_cover,
    "grawp-pines-v1": grawp_pines,
}
