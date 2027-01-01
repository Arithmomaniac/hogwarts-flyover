"""Measurement procedures about the Forest: its path, its clearings and the walk round its edge (tools/canon_measurements.py
runs them)."""
import math
from typing import NamedTuple

import numpy as np

from tools import canon_evidence as E
from tools.canon_ground import (OPEN_CLASSES, OPEN_TREES, TREE_CELL_M, _local, clearing, forest,
                                forest_path, forks, hut_front, lake_water, length, open_ground, pulled, resampled,
                                standing_trees, texels, trace, turns, way)

DRAGON_GROUND = (-508.0, -372.0)        # where redo2a-dragon-site-standing-ground's check found its clearing
CLEARING_NEAR_M = 30.0                  # the clearing's largest open circle is centred this near that place...
CLEARING_LEAST_M = 15.0                 # ...and is at least this wide in radius, or the clearing is not there
EDGE_BAND_M, OFF_EDGE_COST = 15.0, 5.0  # walking round the Forest's edge: this near it, or else at this many times the cost
STRIDE_M = 1.0                          # a crown this near the walked line stands beside it
CROWN_GAP_M = 1.0                       # trees whose crowns stand this near each other belong to one clump
BULGE_M2 = (150.0, 5000.0)              # a bulge holds three trees or so at the least, and is no wood of its own
RING_STEP_M = 2.0
LEAVE_EVERY_M = 50.0                    # a way off the path is tried from every this many metres of it
FALL_STRETCH_M, PROFILE_STEP_M = 300.0, 10.0
# a Ford Anglia (ARAGOG_RETURN_MEASUREMENT's basis): room either side of its line and wading depth, and what an ordinary one
# climbs and stands on, which the enchanted one keeps to where it can. Planned within PLAN of the last three, so that the
# way still keeps them once its corners are rounded
CAR_CLEAR_M, CAR_CLIMB, CAR_TILT, CAR_WADE_M, PLAN = 1.1, 1.0 / 3.0, 0.5, 0.25, 0.9
STEEP_COST = 20.0                       # what a metre too steep for an ordinary car costs, against 1
# the car's steps on a 1 m grid, heading by heading. One turns into the next by at most 27 degrees in about 3 m, inside its
# lock (58 degrees in 5 m)
CAR_STEPS = np.array([(3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1),
                      (-3, 0), (-3, -1), (-2, -2), (-1, -3), (0, -3), (1, -3), (2, -2), (3, -1)])
STEER_M = 30.0                          # the way is steered within this of the shortest one on foot
CAR_CORRIDOR_M, CAR_NEAR_M, TURN_REACH_M = 250.0, 10.0, 5.0


def _path_line(world, piece):
    """The way along the Forest path from its entry to a piece of it, pulled straight within the path."""
    f, p = _local(world), forest_path(world)
    ij = piece.texels[np.argmin(np.hypot(f["E"][tuple(piece.texels.T)] - piece.at[0],
                                         f["N"][tuple(piece.texels.T)] - piece.at[1]))]
    return pulled(f, trace(f, p.pred, np.ravel_multi_index(tuple(ij), p.mask.shape)), p.mask)


def _onward_line(world):
    """The way along the Forest path from its entry to the end of the stretch the page draws past the local layer, or None
    where it draws none (canon_ground.carried_past)."""
    p = forest_path(world)
    if not len(p.beyond):
        return None
    start = min(p.pieces, key=lambda s: math.dist(s.at, p.beyond[0]))
    return np.concatenate([_path_line(world, start), p.beyond])


def last_walks(points, outline):
    """Straight distances from points (n, 2) to a clearing's outline."""
    import shapely
    return shapely.distance(outline, shapely.points(np.asarray(points, float)))


def grawp_walk(world):
    f, p = _local(world), forest_path(world)
    from tools.canon_measure_paths import deep_at
    inked = np.column_stack([f["E"][p.mask], f["N"][p.mask]])
    points = np.concatenate([inked, p.beyond])
    walk = last_walks(points, clearing(world, "grawps-clearing"))
    k = int(np.argmin(walk))
    deep = forest(world)[1][p.mask][k] if k < len(inked) else deep_at(world, points[k])[0]
    return ({"shortest_last_walk": float(walk.min()), "longest_last_walk": float(walk.max()), "leaving_depth": float(deep)},
            {"entry": p.entry.tolist(), "nearest_point_of_path": points[k].tolist(),
             "note": "shortest_last_walk is a lower bound: the least from any point of the mapped path, in a straight line. It "
                     "is not the walk in the story, whose start and course the scene does not mark."})


def forest_path_length(world):
    p = forest_path(world)
    lines = [_path_line(world, max(p.pieces, key=lambda s: s.d)), _onward_line(world)]
    far = max((line for line in lines if line is not None), key=length)
    return ({"farthest_along_path": length(far), "whole_path": p.whole},
            {"entry": p.entry.tolist(), "farthest": far[-1].tolist()})


def forest_path_fork(world):
    p = forest_path(world)
    found = forks(p.pieces)
    if not found:
        return ({"forks": 0, "first_fork": max(s.d for s in p.pieces), "arms_apart": 0.0}, {"entry": p.entry.tolist()})
    k, arms = min(found, key=lambda x: p.pieces[x[0]].d)
    here = p.pieces[k]
    ahead = []
    for a in arms:                      # each arm's heading over its first 20 m or so
        s = a
        while p.pieces[s].d - here.d < 20.0 and p.pieces[s].onward:
            s = p.pieces[s].onward[0]
        ahead.append(p.pieces[s].at - here.at)
    bearing = [math.degrees(math.atan2(*v)) for v in ahead]
    apart = max(abs((a - b + 180.0) % 360.0 - 180.0) for a in bearing for b in bearing)
    return ({"forks": len(found), "first_fork": length(_path_line(world, here)), "arms_apart": apart},
            {"entry": p.entry.tolist(), "fork": here.at.tolist(), "arm_bearings": [b % 360.0 for b in bearing]})


def forest_path_stream(world):
    """Running water is any water but the lake's; the path's own ford or bridge over it counts."""
    from scipy.spatial import cKDTree
    f, p = _local(world), forest_path(world)
    lake = lake_water(world)
    running = (f["water"] > 0.0) & ~lake
    if not running.any():
        return {"nearest_stream": 0.0, "along_path": 0.0}, {"inconclusive": "no running water is mapped"}
    water = np.column_stack([f["E"][running], f["N"][running]])
    gap, k = cKDTree(water).query(np.column_stack([f["E"][p.mask], f["N"][p.mask]]))
    i = int(np.argmin(gap))
    return ({"nearest_stream": float(gap[i]), "along_path": float(p.dist[p.mask][i])},
            {"stream": water[k[i]].tolist(), "path": [float(f["E"][p.mask][i]), float(f["N"][p.mask][i])]})


def _forest_layer(world):
    """The page's Forest layer: its grid and whether each 8 m texel is dense Forest (flying-lawn-v1's threshold)."""
    import mesh_source as ms
    data = world.data()
    return ms.Grid(data["meta"]["forest"]), ms.decode(data["tex"]["forest"])[..., 0] > 127


def _dense_at(world, pts, close=0):
    from scipy import ndimage as ndi
    grid, dense = _forest_layer(world)
    if close:
        dense = ndi.binary_closing(dense, np.ones((3, 3), bool), iterations=close)
    i, j = (np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(grid.to_texel(pts[:, 0], pts[:, 1]), dense.shape))
    return dense[i, j]


class CarWay(NamedTuple):
    line: np.ndarray
    trunk: float                # nearest trunk's bark to the line
    turn: float                 # sharpest turn over TURN_REACH_M, degrees
    climb: float                # steepest climb or fall along it, %
    tilt: float                 # steepest ground under it, %
    water: float                # deepest water
    steep: float                # metres of it too steep for an ordinary car


def car_facts(line, ground, trees):
    """What a car meets along a line: CarWay."""
    import shapely
    p = resampled(line, 1.0)
    h, w = ground(*p.T)
    run = np.append(np.ones(len(p) - 2), length(line) - (len(p) - 2))       # along the line, not across its bends
    dx, dz = (ground(p[:, 0] + ex, p[:, 1] + ez)[0] - ground(p[:, 0] - ex, p[:, 1] - ez)[0] for ex, ez in ((1.0, 0.0), (0.0, 1.0)))
    trunk = shapely.distance(shapely.LineString(line), shapely.points(trees.at)) - trees.trunk if len(trees.at) else np.array([np.inf])
    long_enough = run > 0.5                              # the last step can be a sliver
    climb, tilt = np.where(long_enough, np.abs(np.diff(h)) / np.maximum(run, 1e-9), 0.0), np.hypot(dx, dz) / 2.0
    steep = (climb > CAR_CLIMB) | (np.maximum(tilt[1:], tilt[:-1]) > CAR_TILT)
    return CarWay(line, float(trunk.min()), float(np.abs(turns(line, TURN_REACH_M)[0]).max()), float(100.0 * climb.max()),
                  float(100.0 * tilt.max()), max(0.0, float(w.max())), float(run[steep].sum()))


def car_way(ground, closed, trees, start, end, half=CAR_CORRIDOR_M):
    """The shortest way with room for a car, and room to steer it, from start to end within `half` of the straight line, on a
    1 m grid: CarWay, or None. No slope stops it, but it keeps to the gentlest ground it can be steered over, and on that a
    metre too steep for an ordinary car costs STEEP_COST. `ground` gives (height, water depth) at (east, north) and `closed`
    whether something else stands there."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
    from scipy.spatial import cKDTree
    import shapely
    start, end = np.asarray(start, float), np.asarray(end, float)
    lo, hi = np.minimum(start, end) - half, np.maximum(start, end) + half
    x, z = np.meshgrid(np.arange(lo[0], hi[0] + 0.5), np.arange(lo[1], hi[1] + 0.5))
    ii, jj = np.nonzero(shapely.dwithin(shapely.LineString([start, end]), shapely.points(x, z), half))
    px, pz = x[ii, jj], z[ii, jj]
    y, water = ground(px, pz)
    height = np.full(x.shape, np.nan)
    height[ii, jj] = y
    tilt = np.hypot(*np.gradient(height))[ii, jj]               # nan, so closed, at the corridor's edge
    bark = cKDTree(trees.at) if len(trees.at) else None

    def clear(px, pz):
        if bark is None:
            return np.full(len(px), np.inf)
        d, k = bark.query(np.column_stack([px, pz]), k=min(3, len(trees.at)))
        d, k = d.reshape(len(px), -1), k.reshape(len(px), -1)
        return (d - trees.trunk[k]).min(axis=1)

    with np.errstate(invalid="ignore"):         # 0.25 m to spare, so a diagonal step between two such points keeps clear too
        ok = np.isfinite(tilt) & (water <= PLAN * CAR_WADE_M) & (clear(px, pz) >= CAR_CLEAR_M + 0.25) & ~closed(px, pz)
    ids = np.full(x.shape, -1)
    ids[ii[ok], jj[ok]] = np.arange(ok.sum())
    pts, py, steep_there = np.column_stack([px[ok], pz[ok]]), y[ok], tilt[ok] > PLAN * CAR_TILT
    ends = [int(np.argmin(np.hypot(*(pts - p).T))) if len(pts) else 0 for p in (start, end)]
    if not len(pts) or max(math.dist(pts[k], p) for k, p in zip(ends, (start, end))) > CAR_NEAR_M:
        return None
    rows, cols, weights, tilts = [], [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = ids[:ids.shape[0] - di, max(-dj, 0):ids.shape[1] - max(dj, 0)].ravel()
        b = ids[di:, max(dj, 0):ids.shape[1] - max(-dj, 0)].ravel()
        run, keep = math.hypot(di, dj), (a >= 0) & (b >= 0)
        a, b = a[keep], b[keep]
        steep = (np.abs(py[a] - py[b]) > PLAN * CAR_CLIMB * run) | steep_there[a] | steep_there[b]
        rows.append(a)
        cols.append(b)
        weights.append(np.where(steep, STEEP_COST * run, run))
        tilts.append(np.maximum(tilt[ok][a], tilt[ok][b]))
    rows, cols, weights, tilts = (np.concatenate(v) for v in (rows, cols, weights, tilts))
    graph = lambda keep, w: coo_matrix((w[keep], (rows[keep], cols[keep])), shape=(len(pts),) * 2).tocsr()
    everywhere = np.ones(len(rows), bool)
    tree = minimum_spanning_tree(graph(everywhere, tilts + 1e-6))
    gentlest = tree_path(tree, *ends)
    if gentlest is None:
        return None
    lean, most = tilt[ok], float(tilt[ok].max())
    steepest = max(PLAN * CAR_TILT, float(lean[gentlest].max()))                # no way with room there is on gentler ground
    while True:
        on = lean <= steepest + 1e-9
        dist, pred = dijkstra(graph(on[rows] & on[cols], weights), directed=False, indices=ends[0], return_predecessors=True)
        path = [ends[1]]
        while path[-1] != ends[0]:
            path.append(int(pred[path[-1]]))
        near = on & (cKDTree(pts[path]).query(pts)[0] <= STEER_M)
        line = steered(np.append(np.where(near, np.arange(len(pts)), -1), -1)[ids], pts, py, lean, ends, clear)
        if line is not None:
            return car_facts(line, ground, trees)
        if steepest >= most:
            return None
        steepest *= 1.1                                                         # it cannot be steered there: allow a little steeper


def tree_path(tree, a, b):
    """The nodes on the only path between two nodes of a tree or forest, or None."""
    from scipy.sparse.csgraph import breadth_first_order
    _, pred = breadth_first_order(tree, a, directed=False)
    path = [b]
    while path[-1] != a:
        if pred[path[-1]] < 0:
            return None
        path.append(int(pred[path[-1]]))
    return path[::-1]


def steered(ids, pts, height, lean, ends, clear):
    """The cheapest way from one point of a 1 m grid to within 2 m of another in CAR_STEPS, each turning at most to the next
    heading: its points, or None. `ids` numbers the grid's points (-1: no room there); `lean` is the ground's slope at each."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = len(CAR_STEPS)
    i, j = np.nonzero(ids >= 0)
    here = ids[i, j]
    wide = np.pad(ids, 3, constant_values=-1)
    at = lambda dz, dx: wide[i + 3 + dz, j + 3 + dx]
    rows, cols, weights = [], [], []
    for h, (dx, dz) in enumerate(CAR_STEPS):
        run, to = math.hypot(dx, dz), at(dz, dx)
        by = [at(int(round(dz * t)), int(round(dx * t))) for t in (1 / 3, 2 / 3)]
        ok = np.all([v >= 0 for v in (to, *by)], axis=0)
        for t in (1 / 3, 2 / 3):
            ok[ok] = clear(*(pts[here[ok]] + t * np.array([dx, dz])).T) >= CAR_CLEAR_M + 0.1
        a, b, by = here[ok], to[ok], [v[ok] for v in by]
        steep = (np.abs(height[b] - height[a]) > PLAN * CAR_CLIMB * run) | (np.max([lean[v] for v in (a, b, *by)], axis=0) > PLAN * CAR_TILT)
        for before in (h - 1, h, h + 1):
            rows.append(a * n + before % n)
            cols.append(b * n + h)
            weights.append(np.where(steep, STEEP_COST * run, run))
    size = len(pts) * n
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)).tocsr()
    dist, pred, _ = dijkstra(graph, indices=ends[0] * n + np.arange(n), min_only=True, return_predecessors=True)
    short = np.hypot(*(pts[here] - pts[ends[1]]).T)
    arrive = short <= 2.0
    states = (here[arrive][:, None] * n + np.arange(n)).ravel()
    if not len(states) or not np.isfinite(dist[states]).any():
        return None
    path = [int(states[np.argmin(dist[states] + np.repeat(short[arrive], n))])]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return pts[np.array(path[::-1]) // n]


def aragog_return(world):
    """The way with room for the car from the lowest ground in Aragog's hollow, up its side, to where the path by the hut
    enters the Forest."""
    import shapely
    hollow, entry = clearing(world, "aragogs-hollow"), forest_path(world).entry
    page, f = world.page_ground(), _local(world)
    x0, z0, x1, z1 = hollow.bounds
    gx, gz = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, 5.0), np.arange(z0, z1, 5.0)))
    inside = shapely.contains_xy(hollow, gx, gz)
    floor = page(gx[inside], gz[inside])[0]
    k = int(np.argmin(floor))
    start = np.array([gx[inside][k], gz[inside][k]])
    straight = float(hollow.distance(shapely.Point(entry)))

    def closed(x, z):
        i, j = f["grid"].to_texel(x, z)
        near = (i >= 0) & (j >= 0) & (i <= f["E"].shape[0] - 1) & (j <= f["E"].shape[1] - 1)
        return near & f["blocked"][texels(f, np.column_stack([x, z]))]

    margin = CAR_CORRIDOR_M + TREE_CELL_M
    trees = standing_trees(world, np.minimum(start, entry) - margin, np.maximum(start, entry) + margin)
    ground = lambda x, z: page(x, z)[:2]
    found = car_way(ground, closed, trees, start, entry)
    if found is None:
        none = dict.fromkeys(E.MEASUREMENTS[E.ARAGOG_RETURN_MEASUREMENT]["values"], 0.0)
        return dict(none, straight_distance=straight), {"inconclusive": "no way with room for the car was found",
                                                        "start": start.tolist(), "end": entry.tolist()}
    p = resampled(found.line, 1.0)
    in_hollow = shapely.contains_xy(hollow, *p.T)
    leaves = int(np.argmin(in_hollow))
    out, metres, begins = p[leaves], length(found.line), shapely.Point(found.line[0])
    up = car_facts(found.line[:1 + int(np.searchsorted(np.cumsum(np.hypot(*np.diff(found.line, axis=0).T)), leaves))], ground, trees)
    return ({"route_length": metres, "average_speed": metres / 600.0 * 3.6, "straight_distance": straight,
             "climb_out": float(page(out[:1], out[1:])[0][0] - floor[k]),
             "wooded_share": float(100.0 * _dense_at(world, resampled(found.line, PROFILE_STEP_M)).mean()),
             "start_inside_hollow": float(hollow.exterior.distance(begins)) * (1.0 if hollow.contains(begins) else -1.0),
             "nearest_trunk": found.trunk, "sharpest_turn": found.turn, "steepest_climb": found.climb,
             "steepest_tilt": found.tilt, "too_steep_for_an_ordinary_car": found.steep, "deepest_water": found.water},
            {"start": start.tolist(), "end": entry.tolist(), "leaves_hollow_at": out.tolist(), "trees": len(trees.at),
             "metres_in_hollow": leaves, "in_the_hollow": {k: v for k, v in up._asdict().items() if k != "line"},
             "corners": np.round(resampled(found.line, 25.0), 1).tolist()})


def greatest_fall(z, wooded, step=PROFILE_STEP_M, stretch=FALL_STRETCH_M):
    """(greatest fall, its stretch) between two points of a profile at least `stretch` apart with only wooded ground
    between them; (0, 0) where there is none."""
    n, best = int(round(stretch / step)), (0.0, 0.0)
    for i in range(len(z) - n):
        if not wooded[i:i + n + 1].all():
            continue
        end = i + n + 1
        while end < len(z) and wooded[end]:
            end += 1
        k = i + n + int(np.argmin(z[i + n:end]))
        best = max(best, (float(z[i] - z[k]), (k - i) * step))
    return best


def aragog_descent(world):
    """Straight ways to the hollow's rim from every LEAVE_EVERY_M of the Forest path. The Forest is closed over single
    texels' gaps, so one thin texel does not cut a stretch."""
    from shapely.geometry import Point
    hollow, p = clearing(world, "aragogs-hollow"), forest_path(world)
    leave, last = [], -math.inf
    for s in p.pieces:
        if s.d - last >= LEAVE_EVERY_M or s.d == p.pieces[0].d:
            leave.append(s.at)
            last = s.d
    best, start = (0.0, 0.0), p.entry
    for a in leave:
        rim = np.array(hollow.exterior.interpolate(hollow.exterior.project(Point(a))).coords[0])
        line = resampled(np.array([a, rim]), PROFILE_STEP_M)
        found = greatest_fall(world.page_ground()(line[:, 0], line[:, 1])[0], _dense_at(world, line, close=1))
        if found > best:
            best, start = found, a
    return {"greatest_fall": best[0], "stretch": best[1]}, {"leaves_path_at": np.asarray(start).tolist(), "ways": len(leave)}


# ---------------------------------------------------------------- round the Forest's edge to the first task's ground
def edge_walk(world):
    """The walk from the hut round the Forest's edge to the dragons' ground, up to its largest open circle: (its line, that
    circle's centre and radius), or the reason there is none."""
    from scipy import ndimage as ndi
    f = _local(world)
    texel = float(f["grid"].texel_size()[0])
    meadow = (np.isin(f["surface"], OPEN_CLASSES) & (f["trees"] < OPEN_TREES) & ~f["blocked"] & (f["water"] <= 0.0))
    radius = ndi.distance_transform_edt(meadow) * texel
    near = np.hypot(f["E"] - DRAGON_GROUND[0], f["N"] - DRAGON_GROUND[1]) <= CLEARING_NEAR_M
    k = int(np.argmax(np.where(near, radius, 0.0)))
    r = float(radius.flat[k])
    if not near.any() or r < CLEARING_LEAST_M:
        return None, "no open clearing stands at the recorded place"
    centre = np.array([f["E"].flat[k], f["N"].flat[k]])
    from_edge = ndi.distance_transform_edt(~forest(world)[0]) * texel
    cost = np.where(from_edge <= EDGE_BAND_M, 1.0, OFF_EDGE_COST)
    found = way(f, hut_front(world), centre, open_ground(f), cost)
    if found.gap > texel:
        return None, "no walk round the Forest's edge reaches the clearing"
    line = resampled(found.path, 1.0)
    outside = np.hypot(*(line - centre).T) > r
    return (line[:int(np.argmin(outside))] if not outside.all() else line, centre, r), None


def beside(line, trees, stride=STRIDE_M):
    """For each tree, whether its crown reaches within a stride of the walked line, and the line's point nearest it."""
    from scipy.spatial import cKDTree
    d, k = cKDTree(line).query(trees.at)
    return d <= trees.crown + stride, k


def largest_clump(trees, near, forest_trees=None, gap=CROWN_GAP_M):
    """The trees (indices) of the largest clump, crowns within `gap` of each other's, with a tree in `near`; given a mask of
    the Forest's own trees, only a clump that none of them belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(trees.at)
    if not near.any():
        return np.array([], int)
    pairs = cKDTree(trees.at).query_pairs(2 * float(trees.crown.max()) + gap, output_type="ndarray")
    apart = np.hypot(*(trees.at[pairs[:, 0]] - trees.at[pairs[:, 1]]).T) - trees.crown[pairs].sum(axis=1)
    pairs = pairs[apart <= gap]
    _, part = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n)), directed=False)
    allowed = np.setdiff1d(part[near], part[forest_trees] if forest_trees is not None else [])
    if not len(allowed):
        return np.array([], int)
    sizes = np.bincount(part)
    return np.flatnonzero(part == max(allowed, key=lambda c: sizes[c]))


def bordering(line, trees, closed=lambda pts: np.zeros(len(pts), bool), stride=STRIDE_M):
    """Which trees border a walked line and are passed before its end: (their indices, the gap from the line to each one's
    crown, whether each stands on the left). The gap is less than the crown is wide, and nothing stands in it: no other
    crown, nor ground that `closed` says is a wall or a building."""
    import shapely
    from scipy.spatial import cKDTree
    d, k = cKDTree(line).query(trees.at)
    gap = np.maximum(d - trees.crown, 0.0)
    kept, left = [], []
    crowns = shapely.points(trees.at)
    for i in np.flatnonzero((gap < 2 * trees.crown) & (k > 0) & (k <= len(line) - 1 - stride)):
        here, to = line[k[i]], trees.at[i] - line[k[i]]
        if gap[i] > 0.0:
            across = np.array([here, here + to * gap[i] / d[i]])
            others = shapely.distance(shapely.LineString(across), crowns) < trees.crown
            others[i] = False
            if others.any() or closed(resampled(across, 0.5)).any():
                continue
        ahead = line[min(k[i] + 1, len(line) - 1)] - line[k[i] - 1]
        kept.append(int(i))
        left.append(bool(ahead[0] * to[1] - ahead[1] * to[0] > 0.0))
    return np.array(kept, int), gap[kept] if kept else np.array([]), np.array(left, bool)


class Bulge(NamedTuple):
    against_half_circle: float
    area: float
    neck: float
    before_end: float           # metres of the walk left where the bulge ends
    shape: object               # its polygon


def bulges(wood, line, near=EDGE_BAND_M, areas=BULGE_M2):
    """The bulges of a wood (a polygon) that a walked line goes round, keeping within `near` of their whole edge, the most
    distinct first: each is cut off by a straight neck through the wood, and measured against a half circle on that
    neck."""
    import shapely
    from scipy.spatial import cKDTree
    tree, inside, out = cKDTree(line), wood.buffer(0.01), []
    shapely.prepare(inside)
    for ring in [r for g in getattr(wood, "geoms", [wood]) for r in (g.exterior, *g.interiors)]:
        n = max(8, int(ring.length / RING_STEP_M))
        pts = np.array([ring.interpolate(s, normalized=True).coords[0] for s in np.arange(n) / n])
        d, k = tree.query(pts)
        beside = (d <= near) & (k > 0) & (k < len(line) - 1)                     # alongside the walk, not off its ends
        if not beside.any():
            continue
        first = int(np.argmin(beside)) if not beside.all() else 0
        order = np.roll(np.arange(n), -first)                                   # start where the walk is not beside it
        runs = np.split(order, np.flatnonzero(~beside[order]))
        for run in (r[beside[r]] for r in runs):
            if len(run) < 4:
                continue
            for r in (run, run[::-1]):                                          # in the walk's own direction
                p, at = pts[r], k[r]
                cross = np.concatenate([[0.0], np.cumsum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])])
                i, j = np.triu_indices(len(r), 3)
                area = np.abs(cross[j] - cross[i] + p[j, 0] * p[i, 1] - p[i, 0] * p[j, 1]) / 2
                neck = np.hypot(*(p[j] - p[i]).T)
                ratio = area / np.maximum(math.pi * neck ** 2 / 8, 1e-9)
                ok = np.flatnonzero((at[j] > at[i]) & (area >= areas[0]) & (area <= areas[1]) & (ratio > 0.3))
                through = shapely.covers(inside, shapely.linestrings(np.stack([p[i[ok]], p[j[ok]]], axis=1)))   # the wood
                for m in ok[through]:
                    shape = shapely.Polygon(p[i[m]:j[m] + 1])
                    if shape.is_valid:
                        out.append(Bulge(float(ratio[m]), float(area[m]), float(neck[m]), float(len(line) - 1 - at[j[m]]), shape))
    return sorted(out, key=lambda b: -b.against_half_circle)


def outlined(f, mask, lo, hi):
    """A mask's shape between two corners (east, north), as a polygon of whole texels."""
    import shapely
    half = np.asarray(f["grid"].texel_size()) / 2
    part = mask & (f["E"] >= lo[0]) & (f["E"] <= hi[0]) & (f["N"] >= lo[1]) & (f["N"] <= hi[1])
    boxes = []
    for i in np.flatnonzero(part.any(axis=1)):
        on = np.flatnonzero(np.diff(np.concatenate([[False], part[i], [False]])))
        for a, b in on.reshape(-1, 2):
            east, north = sorted((f["E"][i, a], f["E"][i, b - 1])), f["N"][i, a]
            boxes.append(shapely.box(east[0] - half[0], north - half[1], east[1] + half[0], north + half[1]))
    return shapely.union_all(boxes)


def _edge_trees(world, line):
    return standing_trees(world, line.min(axis=0) - 15.0, line.max(axis=0) + 15.0)


def task_trees(world):
    found, why = edge_walk(world)
    if why:
        return {"trees_passed": 0, "trees_on_left": 0, "trees_on_right": 0, "widest_gap": 0.0, "way_in_length": 0.0,
                "clearing_radius": 0.0}, {"inconclusive": why}
    line, centre, r = found
    last = line[-(int(r) + 1):]
    f, trees = _local(world), _edge_trees(world, last)
    kept, gap, left = bordering(last, trees, lambda pts: f["blocked"][texels(f, pts)])
    return ({"trees_passed": len(kept), "trees_on_left": int(left.sum()), "trees_on_right": int((~left).sum()),
             "widest_gap": float(gap.max()) if len(gap) else 0.0, "way_in_length": length(last), "clearing_radius": r},
            {"clearing": centre.tolist(), "way_in_from": last[0].tolist(), "way_in_to": last[-1].tolist(),
             "trees": np.round(trees.at[kept], 1).tolist(), "gaps": np.round(gap, 2).tolist()})


def dragon_clump(world):
    """The most distinct bulge of the Forest's edge the walk goes round, and the largest clump standing apart from it."""
    import shapely
    found, why = edge_walk(world)
    observed = {"bulge_against_half_circle": 0.0, "bulge_area": 0.0, "bulge_neck": 0.0, "trees_in_bulge": 0,
                "bulge_before_clearing": 0.0, "trees_in_clump": 0, "walk_length": 0.0}
    if why:
        return observed, {"inconclusive": why}
    line, centre, _ = found
    f, trees = _local(world), _edge_trees(world, line)
    body = forest(world)[0]
    near, _ = beside(line, trees)
    clump = largest_clump(trees, near, body[texels(f, trees.at)])
    observed.update(trees_in_clump=len(clump), walk_length=length(line))
    extra = {"clearing": centre.tolist(), "clump_at": trees.at[clump].mean(axis=0).tolist() if len(clump) else None}
    wood = outlined(f, body, line.min(axis=0) - 150.0, line.max(axis=0) + 150.0)
    within = lambda b: int(shapely.contains_xy(b.shape, *trees.at.T).sum())
    found = bulges(wood, line)
    if not found:
        return observed, extra
    b = next((b for b in found if within(b) > 3), found[0])
    n = within(b)
    observed.update(bulge_against_half_circle=b.against_half_circle, bulge_area=b.area, bulge_neck=b.neck, trees_in_bulge=n,
                    bulge_before_clearing=b.before_end)
    return observed, dict(extra, bulge_at=list(b.shape.centroid.coords[0]), bulge_outline=np.round(b.shape.exterior.coords, 1).tolist())


PROCEDURES = {E.GRAWP_WALK_MEASUREMENT: grawp_walk, E.TASK_TREES_MEASUREMENT: task_trees,
              E.DRAGON_CLUMP_MEASUREMENT: dragon_clump, E.FOREST_PATH_MEASUREMENT: forest_path_length,
              E.FOREST_FORK_MEASUREMENT: forest_path_fork, E.FOREST_STREAM_MEASUREMENT: forest_path_stream,
              E.ARAGOG_RETURN_MEASUREMENT: aragog_return, E.ARAGOG_DESCENT_MEASUREMENT: aragog_descent}
