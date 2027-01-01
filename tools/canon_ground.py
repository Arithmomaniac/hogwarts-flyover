"""The scene's ground as the measurement procedures read it (tools/canon_measurements.py): its 2 m local layer, walks and
street routes over it, the Forest and the path into it, the trees the page stands, the lake's shore and the skyline."""
import functools
import math
from typing import NamedTuple

import numpy as np

ARRIVE_M = 15.0                     # a walk reaches a greenhouse when it ends this near the house's centre
LAWN, CULTIVATED, SHINGLE = 1, 4, 7     # build_final.py's surface classes
OPEN_CLASSES = (0, 1)                   # meadow and lawn
OPEN_TREES = 0.1                        # tree density (0-1) below which a texel stands clear of trees
WALL_CLEAR_M = 1.42                     # texel centres this near a wall's centre line are closed, so no step crosses one
WALK_GRADE = 0.30
LAWN_GRADE = 0.05
BANK_REACH_M = 4.0                      # a bank: dry lawn or shingle within this of the lake's water
BANK_LOW_M = 1.5


@functools.lru_cache(maxsize=None)
def _local(world):
    """The page's local layer on its own texels: ground and water from page_ground, surface class, tree density, and
    where buildings, walls and hedges stand."""
    import mesh_source as ms
    data = world.data()
    grid = ms.Grid(data["meta"]["local"])
    ii, jj = np.mgrid[0:grid.ny, 0:grid.nx]
    east, north = grid.to_world(ii, jj)
    ground, water, _ = world.page_ground()(east.ravel(), north.ravel())
    a, b = ms.decode(data["tex"]["locA"]), ms.decode(data["tex"]["locB"])
    channel = lambda layer, name: (a if layer == "locA" else b)[..., ms.CHANNELS[layer].index(name)]
    castle = ms.sample(ms.castle_class_sd(data).min(axis=-1), ms.Grid(data["meta"]["castle"]), east.ravel(),
                       north.ravel()).reshape(east.shape)
    return {"grid": grid, "E": east, "N": north, "ground": ground.reshape(east.shape),
            "water": water.reshape(east.shape), "surface": ms.decode(data["tex"]["locN"])[..., 0],
            "trees": channel("locA", "trees") / 255.0, "road": channel("locA", "road") / 255.0,
            "building": ms.sd_bytes(channel("locA", "bsd")) < 1.0,
            "barrier": ((ms.sd_bytes(channel("locB", "wall")) < WALL_CLEAR_M)
                        | (ms.sd_bytes(channel("locA", "hedge")) < WALL_CLEAR_M) | (castle < WALL_CLEAR_M)),
            "blocked": ((ms.sd_bytes(channel("locA", "bsd")) < 1.0) | (ms.sd_bytes(channel("locB", "wall")) < WALL_CLEAR_M)
                        | (ms.sd_bytes(channel("locA", "hedge")) < WALL_CLEAR_M) | (castle < WALL_CLEAR_M))}


def _path_length_in(f, path, mask, np):
    """Metres of a texel path whose steps' midpoints fall in mask."""
    mid = (path[1:] + path[:-1]) / 2
    i, j = (np.rint(v).astype(int) for v in f["grid"].to_texel(mid[:, 0], mid[:, 1]))
    return float(np.hypot(*np.diff(path, axis=0).T)[mask[i, j]].sum())


def _castle_steps_foot(world, np):
    """Just beyond the lowest tread of the main doors' steps (as test_assets_castle finds the doors and steps)."""
    import mesh_castle
    tris, attr, normal = world.payload_part("castle")
    meta = world.data()["meta"]
    at = min(meta["towers"], key=lambda t: math.dist(t[:2], meta["named"]["AT"]))[:2]
    mid = tris.mean(axis=1)
    oak = np.all(attr == (4, mesh_castle.OAK), axis=1) & (np.hypot(mid[:, 0] - at[0], mid[:, 2] - at[1]) < 30.0)
    door = tris[oak].reshape(-1, 3)
    out = normal[oak].mean(axis=0)
    out /= np.linalg.norm(out)
    centre = (door.min(axis=0) + door.max(axis=0)) / 2
    side = np.array([-out[2], 0.0, out[0]])
    rel = mid - centre
    treads = (np.all(attr == (4, mesh_castle.PLAIN), axis=1) & (normal[:, 1] > 0.99) & (np.abs(rel @ side) < 2.0)
              & (rel @ out > 0.0) & (rel @ out < 30.0))
    corners = tris[treads].reshape(-1, 3)
    front = corners[np.argmax((corners - centre) @ out)]
    return front[[0, 2]] + out[[0, 2]] * 1.0


def _patch(f, np):
    """site/vegetable-patch: the largest plot of cultivated beds, closed over its paths as test_site reads it."""
    from scipy import ndimage as ndi
    lab, _ = ndi.label(ndi.binary_closing(f["surface"] == CULTIVATED, iterations=3), np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(np.argmax(sizes)) if sizes.max() > 0 else np.zeros_like(lab, dtype=bool)


def _graph(f, passable, np, cost=None, grade=None):
    """The 8-connected graph of steps between passable texels (given a grade, only where the ground between them is no
    steeper), each weighing its length times its ends' mean cost."""
    from scipy.sparse import coo_matrix
    h, w = passable.shape
    ids = np.arange(h * w).reshape(h, w)
    step = float(f["grid"].texel_size()[0])
    z, ok = f["ground"].ravel(), passable.ravel()
    c = np.ones(h * w) if cost is None else cost.ravel()
    rows, cols, weights = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = ids[:h - di, max(-dj, 0):w - max(dj, 0)].ravel()
        b = ids[di:, max(dj, 0):w - max(-dj, 0)].ravel()
        run = math.hypot(di, dj) * step
        keep = ok[a] & ok[b]
        if grade is not None:
            keep &= np.abs(z[a] - z[b]) <= grade * run
        a, b = a[keep], b[keep]
        wt = run * (c[a] + c[b]) / 2
        rows += [a, b]
        cols += [b, a]
        weights += [wt, wt]
    return coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w,) * 2).tocsr()


def _routes(f, start, passable, np, cost=None, grade=None):
    """Cheapest 8-connected texel paths over the local layer from the passable texel nearest `start`, stepping only
    between passable texels (and, given a grade, only where the ground between them is no steeper): (start id,
    distances, predecessors)."""
    from scipy.sparse.csgraph import dijkstra
    free = np.flatnonzero(passable.ravel())
    source = int(free[np.argmin(np.hypot(f["E"].ravel()[free] - start[0], f["N"].ravel()[free] - start[1]))])
    dist, pred = dijkstra(_graph(f, passable, np, cost, grade), indices=source, return_predecessors=True)
    return source, dist, pred


def _trace(f, source, pred, target, np):
    path = [int(target)]
    while path[-1] != source:
        step = int(pred[path[-1]])
        if step < 0:
            raise ValueError("the target is not reachable from the source")
        path.append(step)
    i, j = np.unravel_index(np.array(path[::-1]), f["E"].shape)
    return np.column_stack([f["E"][i, j], f["N"][i, j]]), (i, j)


def _walk(f, start, end, np):
    """The shortest walk between two points that passes through no building, castle masonry, wall or hedge, and crosses
    water only on a road. It ends on the reachable texel nearest `end` (a greenhouse itself is a building)."""
    passable = ~f["blocked"] & ((f["water"] <= 0.0) | (f["road"] > 0.3))
    source, dist, pred = _routes(f, start, passable, np)
    gap = np.where(np.isfinite(dist), np.hypot(f["E"] - end[0], f["N"] - end[1]).ravel(), np.inf)
    path, _ = _trace(f, source, pred, int(np.argmin(gap)), np)
    return path, float(gap.min())


def _arrived(f, walk, end, np):
    """Whether a walk reaches a building at `end`: it stops within ARRIVE_M of it and the straight line from its last
    step to `end` crosses only open ground or building (no wall, hedge, castle masonry or water)."""
    from scipy import ndimage as ndi
    last = walk[-1]
    if math.dist(last, end) > ARRIVE_M:
        return False
    t = np.linspace(0.0, 1.0, 64)
    i, j = (np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in
            zip(f["grid"].to_texel(last[0] + (end[0] - last[0]) * t, last[1] + (end[1] - last[1]) * t), f["E"].shape))
    lab, _ = ndi.label(f["building"])                    # 4-connected, as footprints are: corner-touching houses differ
    own = lab[i, j][-8:]                                   # the target's own footprint: the building cells at its end
    own = own[own > 0]
    if not len(own):
        return False
    other = f["building"] & (lab != np.bincount(own).argmax())
    return not (other | f["barrier"] | (f["water"] > 0.0))[i, j].any()


# ---------------------------------------------------------------- ways over the ground
EARTH, FOREST_FLOOR = 3, 5              # build_final.py's surface classes: earth or paving, and the woods' floor
ROAD_INK = 0.3                          # road density (0-1) from which a texel is road
STREET_GAP_M = 15.0                     # a street route may leave the mapped streets for no longer a stretch than this
PULL_AHEAD = 40                         # how many texels past the last clear one a way is still pulled straight to


def patch(ground, lo, hi):
    """A 1 m layer of open ground between two corners, for search() and trace(): `ground` gives heights at (east, north)."""
    import mesh_source as ms
    nx, ny = (int(math.ceil(b - a)) for a, b in zip(lo, hi))
    grid = ms.Grid({"nx": nx, "ny": ny, "aff": [[1.0 / nx, 0.0, -lo[0] / nx], [0.0, 1.0 / ny, -lo[1] / ny]]})
    east, north = grid.to_world(*np.mgrid[0:ny, 0:nx])
    return {"grid": grid, "E": east, "N": north, "ground": ground(east.ravel(), north.ravel()).reshape(east.shape)}


def length(path):
    return float(np.hypot(*np.diff(np.asarray(path, float), axis=0).T).sum())


def resampled(path, step):
    """A polyline's points every `step` metres, its end included."""
    path = np.asarray(path, float)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    s = np.append(np.arange(0.0, along[-1], step), along[-1])
    return np.column_stack([np.interp(s, along, path[:, k]) for k in (0, 1)])


def texels(f, pts):
    """The (rows, columns) of the texels nearest world points, clipped to the layer."""
    pts = np.asarray(pts, float)
    return tuple(np.clip(np.rint(v).astype(int), 0, n - 1)
                 for v, n in zip(f["grid"].to_texel(pts[..., 0], pts[..., 1]), f["E"].shape))


def nearest_texel(f, mask, at):
    """(mask of the one texel of `mask` nearest a world point, its distance from it)."""
    if not mask.any():
        raise ValueError("no texel to start from")
    gap = np.where(mask, np.hypot(f["E"] - at[0], f["N"] - at[1]), np.inf)
    k = int(np.argmin(gap))
    one = np.zeros(mask.shape, bool)
    one.flat[k] = True
    return one, float(gap.flat[k])


def search(f, starts, passable, cost=None, grade=None):
    """Cheapest texel paths (_graph) from the nearest of the passable texels in the mask `starts`: (distances,
    predecessors, negative at a start)."""
    from scipy.sparse.csgraph import dijkstra
    at = np.flatnonzero((starts & passable).ravel())
    if not len(at):
        raise ValueError("no passable texel to start from")
    dist, pred, _ = dijkstra(_graph(f, passable, np, cost, grade), indices=at, min_only=True, return_predecessors=True)
    return dist, pred


def trace(f, pred, target):
    """The texel centres (east, north) of the path search() found to a texel id, from its start."""
    path = [int(target)]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    i, j = np.unravel_index(np.array(path[::-1]), f["E"].shape)
    return np.column_stack([f["E"][i, j], f["N"][i, j]])


def pulled(f, path, passable):
    """A texel path pulled straight wherever the straight line stays on passable texels. An 8-connected path is up to
    8% longer than the way it stands for; this one is a way someone could walk, and close to the shortest."""
    path = np.asarray(path, float)

    def clear(a, b):
        t = np.linspace(0.0, 1.0, max(2, int(math.dist(a, b) / 0.5) + 1))[:, None]
        return passable[texels(f, a + (b - a) * t)].all()

    keep, i = [0], 0
    while i < len(path) - 1:
        best, j = i + 1, i + 2
        while j < len(path) and j - best <= PULL_AHEAD:
            if clear(path[i], path[j]):
                best = j
            j += 1
        keep.append(best)
        i = best
    return path[keep]


class Way(NamedTuple):
    path: np.ndarray            # the texel path
    line: np.ndarray            # the same way pulled straight
    gap: float                  # how far short of its end it stops


def way(f, start, end, passable, cost=None, grade=None):
    """The cheapest way over passable texels from a point (or the nearest texel of a mask) to another: it ends on the
    reachable texel nearest `end`. With costs, the line pulled straight keeps to the texels its path chose to within a
    texel, so it does not cut across what the costs avoid."""
    from scipy import ndimage as ndi
    starts = start if isinstance(start, np.ndarray) and start.dtype == bool else nearest_texel(f, passable, start)[0]
    dist, pred = search(f, starts, passable, cost, grade)
    reached = np.isfinite(dist).reshape(passable.shape)
    if isinstance(end, np.ndarray) and end.dtype == bool:
        ends = np.flatnonzero((end & reached).ravel())
        if not len(ends):
            return None
        target, gap = int(ends[np.argmin(dist[ends])]), 0.0
    else:
        one, gap = nearest_texel(f, reached, end)
        target = int(np.flatnonzero(one.ravel())[0])
    path = trace(f, pred, target)
    room = passable
    if cost is not None:
        near = np.zeros(passable.shape, bool)
        near[texels(f, path)] = True
        room = passable & ndi.binary_dilation(near, np.ones((3, 3), bool))
    return Way(path, pulled(f, path, room), gap)


def open_ground(f):
    """Ground to walk on: clear of buildings, castle masonry, walls and hedges, dry but for a road over water, and clear
    of trees but on a road."""
    road = f["road"] > ROAD_INK
    return ~f["blocked"] & ((f["water"] <= 0.0) | road) & ((f["trees"] < OPEN_TREES) | road)


def heights(world, line, step=2.0):
    """The page's ground every `step` metres along a way."""
    pts = resampled(line, step)
    return world.page_ground()(pts[:, 0], pts[:, 1])[0]


def ground_at(world, at):
    return float(world.page_ground()(np.array([at[0]]), np.array([at[1]]))[0][0])


def share(f, path, mask):
    """Percent of a texel path's length on a mask."""
    return 100.0 * _path_length_in(f, path, mask, np) / length(path)


def turns(line, reach=10.0):
    """(degrees of turn, positive to the right, at every metre of a way; the metres): the change from its heading over the
    `reach` metres before to that over the `reach` after."""
    pts, n = resampled(line, 1.0), int(reach)
    if len(pts) <= 2 * n:
        return np.zeros(1), np.zeros(1)
    before, after = pts[n:-n] - pts[:-2 * n], pts[2 * n:] - pts[n:-n]
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    return np.degrees(np.arctan2(-cross, (before * after).sum(axis=1))), np.arange(n, len(pts) - n, dtype=float)


# ---------------------------------------------------------------- places
@functools.lru_cache(maxsize=None)
def village(world):
    import build_meshes
    import mesh_village
    return mesh_village.Village(build_meshes.Scene(world.data(), world.scene()))


@functools.lru_cache(maxsize=None)
def castle_centre(world):
    return np.mean(world.payload_part("castle")[0][:, :, [0, 2]].reshape(-1, 2), axis=0)


@functools.lru_cache(maxsize=None)
def steps_foot(world):
    return _castle_steps_foot(world, np)


@functools.lru_cache(maxsize=None)
def hut_front(world):
    """Half a metre outside the hut's front door."""
    centre, _, depth, front, _, _ = world.hut_frame(*world.payload_part("hut"))
    return centre + front * (depth / 2 + 0.5)


def gates(world, out):
    """The road `out` metres outside the school's gates (inside, if negative)."""
    middle = np.mean(np.asarray(world.data()["meta"]["extras"]["gates"], dtype=float), axis=0)
    away = middle - castle_centre(world)
    return middle + away / np.linalg.norm(away) * out


def clearing(world, name):
    """A named clearing's outline as the build records it (meta.clearings)."""
    from shapely.geometry import Polygon
    [record] = [c for c in world.data()["meta"]["clearings"] if c["id"] == name]
    return Polygon(record["outline"], record.get("islands", ()))


# ---------------------------------------------------------------- Hogsmeade's streets
def front(world, asset):
    """(middle, outward unit normal) of a named building's front, in world (east, north): of its unit that fronts the High
    Street, if any, else its largest."""
    import mesh_village_plan as plan
    units = [u for us in village(world).units.values() for u in us if u.asset == asset]
    if not units:
        raise ValueError(f"no {asset} in the built village")
    u = max(units, key=lambda u: (u.high, u.outline.area))
    a, b = plan.edges(u.outline)[u.front]
    mid, ahead = u.fp.frame.world(np.array([(a + b) / 2, (a + b) / 2 + plan.outward(a, b)]))
    return mid, (ahead - mid) / np.linalg.norm(ahead - mid)


def doorstep(world, asset):
    mid, out = front(world, asset)
    return mid + out


class HighStreet:
    """The High Street's traced centre line, measured down from its castle end."""

    def __init__(self, line, castle):
        from shapely.geometry import LineString, Point
        ends = [math.dist(line.coords[k], castle) for k in (0, -1)]
        self.line = line if ends[0] <= ends[1] else LineString(list(line.coords)[::-1])
        self._point = Point

    def down(self, at):
        """Metres down the street of the point of its line nearest `at`."""
        return float(self.line.project(self._point(at)))

    def nearest(self, at):
        return np.array(self.line.interpolate(self.down(at)).coords[0])

    def side(self, at):
        """Distance from the line, positive on the left going down."""
        s = self.down(at)
        a, b = (np.array(self.line.interpolate(v).coords[0]) for v in (max(0.0, s - 2.0), min(self.line.length, s + 2.0)))
        t, d = b - a, np.asarray(at, float) - self.nearest(at)
        return math.copysign(float(np.linalg.norm(d)), t[0] * d[1] - t[1] * d[0])


@functools.lru_cache(maxsize=None)
def high_street(world):
    return HighStreet(village(world).streets.high, castle_centre(world))


def buildings_before(world, asset):
    """How many of the village's buildings, its own included, stand on the straight line from just outside a named
    building's front to the High Street's centre line."""
    from shapely.geometry import LineString
    mid, out = front(world, asset)
    ahead = LineString([mid + 0.3 * out, high_street(world).nearest(mid)])
    return sum(outline.intersects(ahead) for outline in village(world).outlines.values())


def lawn_across(world):
    """Connected open lawn with a local grade under LAWN_GRADE whose bearing from the castle is more than 90 degrees round
    from the Forest body's (the largest dense stretch of the page's Forest layer): the largest, as (mask, details), or
    (None, details)."""
    import mesh_source as ms
    from scipy import ndimage as ndi
    f = _local(world)
    data = world.data()
    fg = ms.Grid(data["meta"]["forest"])
    lab, _ = ndi.label(ms.decode(data["tex"]["forest"])[..., 0] > 127, np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return None, {"inconclusive": "the page has no dense forest to be opposite"}
    woods = np.array([v.mean() for v in fg.to_world(*np.nonzero(lab == int(np.argmax(sizes))))])
    castle = castle_centre(world)
    details = {"area_m2": 0.0, "forest_centre": woods.tolist(), "castle": castle.tolist()}
    step = float(f["grid"].texel_size()[0])
    lawn = ((f["surface"] == LAWN) & (np.hypot(*np.gradient(f["ground"], step)) < LAWN_GRADE) & (f["trees"] < OPEN_TREES)
            & ~f["blocked"] & (f["water"] <= 0.0))
    lab, n = ndi.label(lawn, np.ones((3, 3), bool))
    area = np.bincount(lab.ravel()) * step * step
    ce, cn = (ndi.mean(f[k], lab, range(1, n + 1)) for k in ("E", "N"))
    away = woods - castle
    off = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(ce - castle[0], cn - castle[1]) - math.atan2(*away))))))
    opposite = np.flatnonzero(off > 90.0)
    if not len(opposite):
        return None, details
    k = opposite[np.argmax(area[1:][opposite])]
    return lab == k + 1, dict(details, area_m2=float(area[k + 1]), centre=[float(ce[k]), float(cn[k])],
                              off_forest_deg=float(off[k]))


def on_street(f):
    return (f["road"] > ROAD_INK) | ((f["surface"] == EARTH) & ~f["blocked"])


def street_way(world, start, end, closed=None):
    """The cheapest way that keeps to the mapped streets and roads, a texel off them costing what one costs the drive's
    path (grounds_grade.OFF_ROAD_COST): (way, longest stretch off the streets between its first and last touch of them).
    `end` is a point, or "high-street" for the first point of the High Street's line it comes to; no way uses the texels
    in the mask `closed`."""
    from grounds_grade import OFF_ROAD_COST
    f = _local(world)
    street = on_street(f)
    passable = street | (~f["blocked"] & (f["water"] <= 0.0))
    if closed is not None:
        passable = passable & ~closed
    if isinstance(end, str):
        line = high_street(world).line
        pts = np.array([line.interpolate(s).coords[0] for s in np.arange(0.0, line.length, 1.0)])
        end = np.zeros(street.shape, bool)
        end[texels(f, pts)] = True
        end &= passable
    found = way(f, start, end, passable, np.where(street, 1.0, OFF_ROAD_COST))
    on = street[texels(f, found.path)]
    if not on.any():
        return found, length(found.path)
    first, last = np.flatnonzero(on)[[0, -1]]
    step = np.concatenate([[0.0], np.hypot(*np.diff(found.path, axis=0).T)])
    longest = run = 0.0
    for k in range(first, last + 1):
        run = 0.0 if on[k] else run + step[k]
        longest = max(longest, run)
    return found, longest


# ---------------------------------------------------------------- the Forest and the path into it
FOREST_CLOSE = 4                        # texels: the Forest closes over gaps up to twice this, so over the path through it
SHELL_M = 4.0                           # the path is cut across every this many metres from its entry
ARM_M = 30.0                            # a branch of the path runs on at least this far
PATH_TEXELS = 8                         # fewer texels of earth than this are a speck, not a path


@functools.lru_cache(maxsize=None)
def forest(world):
    """The Forest on the local layer: its woods closed over the paths through them and carried across the burns that run
    through them (not along a burn that leaves them), of which it is the largest; and how deep inside it each texel lies
    (m)."""
    from scipy import ndimage as ndi
    f = _local(world)
    eight = np.ones((3, 3), bool)

    def closed(mask):
        wide = ndi.binary_closing(np.pad(mask, FOREST_CLOSE, mode="edge"), eight, iterations=FOREST_CLOSE)
        return wide[(slice(FOREST_CLOSE, -FOREST_CLOSE),) * 2]

    wood = (f["surface"] == FOREST_FLOOR) & (f["trees"] >= OPEN_TREES)
    burns = (f["water"] > 0.0) & ~lake_water(world)
    across = np.pad(closed(wood | burns), 2 * FOREST_CLOSE, mode="edge")
    across = ndi.binary_opening(across, eight, iterations=2 * FOREST_CLOSE)[(slice(2 * FOREST_CLOSE, -2 * FOREST_CLOSE),) * 2]
    lab, _ = ndi.label(closed(wood) | across, eight)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    if sizes.max() == 0 or not wood.any():
        raise ValueError("the local layer has no Forest")
    body = lab == int(np.argmax(sizes))
    return body, ndi.distance_transform_edt(body) * float(f["grid"].texel_size()[0])


class Shell(NamedTuple):
    """A piece of a path: its texels between two distances from the entry, in one connected part."""
    d: float
    at: np.ndarray
    texels: np.ndarray
    onward: list


def shells(f, dist):
    """A path's texels, cut across every SHELL_M metres of their distance from its entry (inf off the path): [Shell], in
    order, each with the indices of the pieces it runs on into. A path that divides runs on into two."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ii, jj = np.nonzero(np.isfinite(dist))
    ids = np.full(dist.shape, -1)
    ids[ii, jj] = np.arange(len(ii))
    cut = np.floor(dist[ii, jj] / SHELL_M).astype(int)
    pairs = []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        i, j = ii + di, jj + dj
        ok = (i < dist.shape[0]) & (j >= 0) & (j < dist.shape[1])
        other = ids[i[ok], j[ok]]
        pairs.append(np.column_stack([np.flatnonzero(ok), other])[other >= 0])
    pairs = np.concatenate(pairs)
    same = pairs[cut[pairs[:, 0]] == cut[pairs[:, 1]]]
    n, part = connected_components(coo_matrix((np.ones(len(same)), same.T), shape=(len(ii),) * 2), directed=False)
    order = np.argsort([cut[k] for k in np.unique(part, return_index=True)[1]], kind="stable")
    part = np.argsort(order)[part]                      # pieces numbered by their distance from the entry
    members = np.split(np.argsort(part, kind="stable"), np.cumsum(np.bincount(part, minlength=n))[:-1])
    out = [Shell((cut[m[0]] + 0.5) * SHELL_M, np.array([f["E"][ii[m], jj[m]].mean(), f["N"][ii[m], jj[m]].mean()]),
                 np.column_stack([ii[m], jj[m]]), []) for m in members]
    a, b = pairs.T
    a, b = np.where(cut[a] <= cut[b], a, b), np.where(cut[a] <= cut[b], b, a)
    for p, c in np.unique(np.column_stack([part[a], part[b]])[cut[b] == cut[a] + 1], axis=0):
        out[p].onward.append(int(c))
    return out


def forks(pieces, arm=ARM_M):
    """[(piece, [the piece each branch starts with])] where a path divides into two or more branches that each run at least
    `arm` metres on."""
    reach = [p.d for p in pieces]
    for k in range(len(pieces) - 1, -1, -1):
        reach[k] = max([reach[k]] + [reach[c] for c in pieces[k].onward])
    out = []
    for k, p in enumerate(pieces):
        on = [c for c in p.onward if reach[c] - p.d >= arm]
        if len(on) > 1:
            out.append((k, on))
    return out


class ForestPath(NamedTuple):
    entry: np.ndarray           # its point inside the Forest nearest the hut
    mask: np.ndarray            # its texels inside the Forest, joined to the entry inside it
    dist: np.ndarray            # their distance from the entry along it (inf elsewhere)
    pred: np.ndarray
    pieces: list
    whole: float                # metres of every branch of the network it belongs to, inside the Forest
    beyond: np.ndarray          # its middle line past the local layer, from its farthest end there (meta.forest_path), or empty


def carried_on(f, tracks, entry, gap=STREET_GAP_M):
    """The tracks joined to `entry` (a one-texel mask), carried on in a straight line wherever one of their ends stops
    within `gap` of another: at a ford, or where the drawing breaks."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    eight = np.ones((3, 3), bool)
    tracks = tracks | entry
    lab, _ = ndi.label(tracks, eight)
    joined = lab == lab[entry][0]
    while True:
        rest = np.argwhere(tracks & ~joined)
        ends = [q for q in shells(f, search(f, entry, joined)[0].reshape(joined.shape)) if not q.onward]
        if not len(rest) or not ends:
            return joined
        tips = np.concatenate([q.texels for q in ends])
        d, k = cKDTree(rest).query(tips)
        i = int(np.argmin(d))
        if d[i] * float(f["grid"].texel_size()[0]) > gap:
            return joined
        n = int(np.abs(rest[k[i]] - tips[i]).max()) + 1
        link = np.rint(np.linspace(tips[i], rest[k[i]], n)).astype(int)
        joined = joined | (lab == lab[tuple(rest[k[i]])])
        joined[tuple(link.T)] = True


@functools.lru_cache(maxsize=None)
def forest_path(world):
    """The mapped earth path into the Forest by the hut: the one with a point inside it nearest the hut's front, from that
    point, carried on over short breaks."""
    from scipy import ndimage as ndi
    f = _local(world)
    body, _ = forest(world)
    earth = (on_street(f) & (f["water"] <= 0.0)) | (f["road"] > ROAD_INK)
    eight = np.ones((3, 3), bool)
    lab, _ = ndi.label(earth & body, eight)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    entry, _ = nearest_texel(f, sizes[lab] >= PATH_TEXELS, hut_front(world))
    network = carried_on(f, earth, entry)
    lab, _ = ndi.label(network & body, eight)
    mask = lab == lab[entry][0]
    dist, pred = search(f, entry, mask)
    dist = dist.reshape(mask.shape)
    everywhere = shells(f, search(f, entry, network)[0].reshape(mask.shape))
    inside = sum(SHELL_M for p in everywhere if body[tuple(p.texels.T)].mean() > 0.5)
    i, j = np.argwhere(entry)[0]
    pieces, beyond = shells(f, dist), carried_past(world, dist)
    return ForestPath(np.array([f["E"][i, j], f["N"][i, j]]), mask, dist, pred, pieces,
                      float(inside) + (length(beyond) if len(beyond) else 0.0), beyond)


def carried_past(world, dist, gap=STREET_GAP_M):
    """The stretch of the page's path beyond the local layer's ink (meta.forest_path) that runs on from the ink's nearest
    texel to it, every metre: (n, 2), or none where the two do not meet within `gap`."""
    line = world.data()["meta"].get("forest_path")
    if not line:
        return np.zeros((0, 2))
    f, line = _local(world), resampled(line, 1.0)
    from scipy.spatial import cKDTree
    on = np.isfinite(dist)
    off = cKDTree(np.column_stack([f["E"][on], f["N"][on]])).query(line)[0]
    texel = float(f["grid"].texel_size()[0])
    drawn = np.flatnonzero(off <= texel)
    return line[drawn[-1] + 1:] if len(drawn) and off[min(drawn[-1] + 1, len(line) - 1)] <= gap else np.zeros((0, 2))


# ---------------------------------------------------------------- the trees the page stands
TREE_CELL_M = 7.0
PLANTATIONS_FROM_M = 2500.0            # frag1.glsl vegDensity mixes in the real plantations beyond this
FPATH_CLEAR_M = 3.5                     # frag1.glsl: no tree stands nearer the middle of the path beyond the local layer
TREE_DROP_M, TREE_SHEER = 4.0, 2.5      # frag5.glsl: no tree stands where the ground at its crown's edge falls away


class Trees(NamedTuple):
    at: np.ndarray              # (n, 2) feet
    height: np.ndarray
    crown: np.ndarray           # crown radii
    conifer: np.ndarray = None  # whether each is a conifer

    @property
    def trunk(self):
        """Trunk radii (frag1.glsl treeSD)."""
        return 0.25 + 0.012 * self.height


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hash42(p):
    """frag1.glsl's hash42, in its own float32."""
    f32, fract = np.float32, lambda v: v - np.floor(v)
    p4 = fract(p[:, [0, 1, 0, 1]] * np.array([0.1031, 0.1030, 0.0973, 0.1099], f32)).astype(f32)
    p4 = (p4 + (p4 * (p4[:, [3, 2, 0, 1]] + f32(33.33))).sum(1, dtype=f32)[:, None]).astype(f32)
    return fract((p4[:, [0, 0, 1, 2]] + p4[:, [1, 2, 2, 3]]) * p4[:, [2, 1, 3, 0]]).astype(f32)


def standing_trees(world, lo, hi):
    """The trees the page stands between two corners (east, north), by its shaders' rule (frag1.glsl treeDens, vegDensity
    and treeH, frag5.glsl's level crowns): one in each 7 m cell whose hash falls below the tree density at the cell's
    hashed spot. The density is the local layer's, giving way to the Forest layer's near its edge and beyond it, and is
    read past the payload's own building footprints. The far plantations are not read, so it stops short of them."""
    import mesh_footprint
    import mesh_source as ms
    data = world.data()
    local, wide, tex = ms.Grid(data["meta"]["local"]), ms.Grid(data["meta"]["forest"]), data["tex"]
    if np.hypot(*np.maximum(np.abs(lo), np.abs(hi))) > PLANTATIONS_FROM_M:
        raise ValueError("the page's far plantations are not read here")
    a, forest_layer = ms.decode(tex["locA"]) / 255.0, ms.decode(tex["forest"])[..., 0] / 255.0
    a[..., 3] = mesh_footprint.decoded(world.levelled()["footprint"]) / 255.0
    ground = world.page_ground()
    poi = {p["name"]: np.asarray(p["p"], float) for p in data["meta"]["extras"]["poi"]}
    (x0, z0), (x1, z1) = np.floor(np.asarray(lo, float) / TREE_CELL_M) - 1, np.floor(np.asarray(hi, float) / TREE_CELL_M) + 1
    cz, cx = np.mgrid[z0:z1 + 1, x0:x1 + 1]
    cells = np.stack([cx.ravel(), cz.ravel()], 1).astype(np.float32)
    h = _hash42(cells).astype(np.float64)
    at = (cells + 0.25 + 0.5 * h[:, 1:3]) * TREE_CELL_M
    x, z = at.T
    _, water, share_local = ground(x, z)
    read = lambda layer: ms.sample(layer, local, x, z)
    wood = ms.sample(forest_layer, wide, x, z) * _smooth(0.0, 300.0, ms.inside_m(wide, x, z))
    building = np.where(share_local >= 0.01, read(a[..., 3]) * 25.5 - 12.8, 12.7)
    density = ((wood * (1.0 - share_local) + read(a[..., 1]) * share_local) * (water <= -0.9)
               * (1.0 - read(a[..., 0]) * share_local) * _smooth(0.5, 2.5, building))
    if data["meta"].get("forest_path"):
        from scipy.spatial import cKDTree
        density = density * (cKDTree(resampled(data["meta"]["forest_path"], 0.25)).query(at)[0] >= FPATH_CLEAR_M)
    conifers = np.maximum.reduce([np.full(len(at), 0.12),
                                  1.0 - _smooth(120.0, 230.0, np.hypot(*(at - poi["Hogsmeade station"]).T)),
                                  0.85 * (1.0 - _smooth(260.0, 480.0, np.hypot(*(at - poi["Grawp's clearing"]).T)))])
    conifer, vary = h[:, 3] < conifers, h[:, 3] * 13.7 % 1.0
    height = np.where(conifer, 13.0 + 8.0 * vary, 10.0 + 9.0 * vary) * (0.72 + 0.28 * _smooth(0.1, 0.8, density))
    crown = np.where(conifer, 0.23 * height, 3.0 + 1.9 * (vary * 7.3 % 1.0))
    keep = (h[:, 0] < density) & (at >= np.asarray(lo)).all(axis=1) & (at <= np.asarray(hi)).all(axis=1)
    at, height, crown = at[keep], height[keep], crown[keep]
    turn = np.arange(8) * np.pi / 4
    ring = np.stack([np.cos(turn), np.sin(turn)], 1)
    bed = lambda p: ground(p[..., 0].ravel(), p[..., 1].ravel())[0].reshape(p.shape[:-1])
    foot = bed(at)[:, None]
    mid, edge = (bed(at[:, None, :] + k * crown[:, None, None] * ring) for k in (0.5, 1.0))
    steep = np.maximum(np.abs(mid - foot), np.abs(edge - mid)).max(axis=1)
    level = (np.abs(edge - foot).max(axis=1) <= TREE_DROP_M) | (steep <= TREE_SHEER * 0.5 * crown)
    return Trees(at[level], height[level], crown[level], conifer[keep][level])


# ---------------------------------------------------------------- the lake's shore
def lake_water(world):
    f = _local(world)
    lake = float(world.data()["meta"]["lake"])
    return (f["water"] > 0.0) & (np.abs(f["ground"] + f["water"] - lake) < 0.1)


def shore_depths(world, reach=40.0, step=0.5):
    """(shore points, distances out, water depth at each: (n, k), whether each lies on shingle: (n, k)) along a straight
    way out from every dry texel beside the lake, square to the shore. Shingle is as the page draws it: its class blurred
    over 0.8 texels (template_b.html SHINGLE_BLUR), from the middle of the band over which frag4.glsl's groundAlb fades
    it in."""
    from scipy import ndimage as ndi
    f = _local(world)
    lake, texel = lake_water(world), float(f["grid"].texel_size()[0])
    signed = ndi.gaussian_filter((ndi.distance_transform_edt(lake) - ndi.distance_transform_edt(~lake)) * texel, 2.0)
    gi, gj = np.gradient(signed)
    shore = np.argwhere(ndi.binary_dilation(lake, np.ones((3, 3), bool)) & (f["water"] <= 0.0) & ~f["blocked"])
    g = np.column_stack([gi[tuple(shore.T)], gj[tuple(shore.T)]])
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    s = np.arange(0.0, reach, step)
    ij = shore[:, None, :] + (s / texel)[None, :, None] * g[:, None, :]
    at = np.moveaxis(ij, -1, 0)
    depth = ndi.map_coordinates(f["water"], at, order=1, mode="nearest")
    shingle = ndi.gaussian_filter((f["surface"] == SHINGLE).astype(float), 0.8, truncate=3.75)
    return (np.column_stack([f["E"][tuple(shore.T)], f["N"][tuple(shore.T)]]), s, np.where(depth > 0.0, depth, 0.0),
            ndi.map_coordinates(shingle, at, order=1, mode="nearest") >= 0.4)


# ---------------------------------------------------------------- the skyline
def skyline(ground, eye, bearings, distances, radius=6371008.8):
    """The highest elevation angle (degrees) of the ground between the given distances on each bearing, from an eye (east,
    height, north), dropped for the earth's curve. `ground` gives heights at (east, north)."""
    b, d = np.radians(np.asarray(bearings, float))[:, None], np.asarray(distances, float)[None, :]
    z = ground(eye[0] + np.sin(b) * d, eye[2] + np.cos(b) * d)
    return np.degrees(np.arctan2(z - d ** 2 / (2 * radius) - eye[1], d)).max(axis=1)


def clusters(xz, cell=0.25):
    """Labels of points (n, 2) grouped where they stand within about a cell of each other in plan."""
    from scipy import ndimage as ndi
    k = np.floor((np.asarray(xz, float) - np.min(xz, axis=0)) / cell).astype(int)
    grid = np.zeros(k.max(axis=0) + 1, bool)
    grid[tuple(k.T)] = True
    return ndi.label(grid, np.ones((3, 3), bool))[0][tuple(k.T)] - 1
