"""Re-execute bounded canon measurements against the geometry embedded in the current page.

    python -X utf8 -m tools.canon_measurements

Each procedure measures one requirement's accepted condition (tools/canon_evidence.MEASUREMENTS has its thresholds,
coverage and limitations). The hut check covers only the accepted exterior shell. The route check supplies partial
ground evidence, not proof that a person can walk that route. None changes the requirement or uses a historical result
as an observation.
"""
import argparse
import datetime
import functools
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

from tools import canon, canon_evidence as E, locks
from tools.paths import BUILD, PAGE, ROOT, page_tag, write_atomic

SHIP_REACH_M = 30.0
ROAD_SNAP_M = 8.0                   # the road must pass this near the point just outside the gates
ROAD_GAP_TEXELS = 2                 # a road may break for at most this many texels on each side (about 4 m)
ARRIVE_M = 15.0                     # a walk reaches a greenhouse when it ends this near the house's centre
SHIP_STEP_M = 0.5


def hut_shell(world, np):
    import mesh_grounds
    tris, attr, normal = world.payload_part("hut")
    _, _, _, front, right, floor = world.hut_frame(tris, attr, normal)
    walls = np.all(attr == mesh_grounds.WEATHERBOARD, axis=1)
    heights = tris[:, :, 1] - floor
    sides = walls & (np.abs(normal[:, [0, 2]] @ right) > 0.95)
    gables = walls & (np.abs(normal[:, [0, 2]] @ front) > 0.95)
    return {"ridge_above_floor": float(heights[gables].max()), "eaves_above_floor": float(heights[sides].max())}, {}


def gates_hut_rise(world, np):
    tris, attr, normal = world.payload_part("hut")
    centre, _, depth, front, _, _ = world.hut_frame(tris, attr, normal)
    gate = np.mean(np.asarray(world.data()["meta"]["extras"]["gates"], dtype=float), axis=0)
    hut = centre + front * (depth / 2 + 0.5)
    length = float(np.linalg.norm(hut - gate))
    line = np.linspace(gate, hut, int(np.ceil(length / 4)) + 1)
    ground, water, _ = world.page_ground()(line[:, 0], line[:, 1])
    observed = {"net_rise": float(ground[-1] - ground[0]), "distance": length,
                "lowest_relative_to_gates": float(ground.min() - ground[0]),
                "maximum_water_depth": max(0.0, float(water.max()))}
    return observed, {"start": gate.tolist(), "end": hut.tolist(), "samples": len(line)}


def shack_above_village(world, np):
    """Floors as the village tests take them (mesh_village.floor_level): the highest ground along a building's front."""
    import build_meshes
    import mesh_village as mv
    scene = build_meshes.Scene(world.data(), world.scene())
    village = mv.Village(scene)
    units = [u for cid in sorted(village.units) for u in village.units[cid]]
    (shack,) = [u for u in units if u.asset == "shrieking-shack"]
    floor = {id(u): mv.floor_level(scene, u) for u in units}
    others = [floor[id(u)] for u in units if u is not shack]
    inn = [floor[id(u)] for u in units if u.asset == "three-broomsticks"]
    if not inn:
        raise ValueError("no Three Broomsticks in the built village")
    observed = {"above_highest_other_building": floor[id(shack)] - max(others),
                "above_three_broomsticks": floor[id(shack)] - max(inn)}
    return observed, {"buildings": len(units)}


def ship_plank_gap(world, np):
    """The hull within 1 m of the lake surface against the page's ground: the nearest sample with no water over it."""
    import mesh_transport
    from scipy.spatial import cKDTree
    lake = float(world.data()["meta"]["lake"])
    tris, attr, _ = world.payload_part("ship")
    hull = tris[np.all(attr == mesh_transport.HULL, axis=1)].reshape(-1, 3)
    waterline = hull[(hull[:, 1] >= lake - 0.2) & (hull[:, 1] <= lake + 1.0)]
    lo, hi = waterline[:, [0, 2]].min(axis=0) - SHIP_REACH_M, waterline[:, [0, 2]].max(axis=0) + SHIP_REACH_M
    gx, gz = np.meshgrid(np.arange(lo[0], hi[0], SHIP_STEP_M), np.arange(lo[1], hi[1], SHIP_STEP_M))
    ground, water, _ = world.page_ground()(gx.ravel(), gz.ravel())
    dry = (water <= 0.0) & (ground > lake)
    if not dry.any():
        raise ValueError(f"no dry ground within {SHIP_REACH_M} m of the hull")
    dry_xz = np.column_stack([gx.ravel()[dry], gz.ravel()[dry]])
    gap, k = cKDTree(dry_xz).query(waterline[:, [0, 2]])
    i = int(np.argmin(gap))
    near = hull[np.hypot(*(hull[:, [0, 2]] - waterline[i, [0, 2]]).T) <= 3.0]
    top = float(near[:, 1].max())
    land = float(ground[dry][k[i]])
    observed = {"gap_to_dry_ground": float(gap[i]), "deck_above_lake": top - lake,
                "plank_length": float(np.hypot(gap[i], top - land))}
    return observed, {"start": waterline[i].tolist(), "end": [float(dry_xz[k[i], 0]), land, float(dry_xz[k[i], 1])]}


KINGS_CROSS_LAT_LON = (51.5320, -0.1233)
EARTH_RADIUS_M = 6371008.8
LAWN, CULTIVATED, SHINGLE = 1, 4, 7     # build_final.py's surface classes
OPEN_CLASSES = (0, 1)                   # meadow and lawn
OPEN_TREES = 0.1                        # tree density (0-1) below which a texel stands clear of trees
WALL_CLEAR_M = 1.42                     # texel centres this near a wall's centre line are closed, so no step crosses one
WALK_GRADE = 0.30
BANK_REACH_M = 4.0                      # a bank: dry lawn or shingle within this of the lake's water
BANK_LOW_M = 1.5
RING_M = (170.0, 196.0)
LAWN_GRADE = 0.05
LAWN_M2 = 1600.0


@functools.lru_cache(maxsize=None)
def _local(world):
    """The page's local layer on its own texels: ground and water from page_ground, surface class, tree density, and
    where buildings, walls and hedges stand."""
    import numpy as np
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


def _routes(f, start, passable, np, cost=None, grade=None):
    """Cheapest 8-connected texel paths over the local layer from the passable texel nearest `start`, stepping only
    between passable texels (and, given a grade, only where the ground between them is no steeper): (start id,
    distances, predecessors)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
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
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(h * w,) * 2)
    free = np.flatnonzero(ok)
    source = int(free[np.argmin(np.hypot(f["E"].ravel()[free] - start[0], f["N"].ravel()[free] - start[1]))])
    dist, pred = dijkstra(graph.tocsr(), indices=source, return_predecessors=True)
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

def london_bearing(world, np):
    """The initial great-circle course from King's Cross to the site's castle, as its northward lead over the east-west
    component (both scaled by the distance): positive exactly when the course is within 45 degrees of due north."""
    lat0, lon0 = map(math.radians, KINGS_CROSS_LAT_LON)
    lat1, lon1 = map(math.radians, world.data()["meta"]["extras"]["castle_ll"])
    dlon = lon1 - lon0
    a = math.sin((lat1 - lat0) / 2) ** 2 + math.cos(lat0) * math.cos(lat1) * math.sin(dlon / 2) ** 2
    distance = 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))
    bearing = math.atan2(math.sin(dlon) * math.cos(lat1),
                         math.cos(lat0) * math.sin(lat1) - math.sin(lat0) * math.cos(lat1) * math.cos(dlon))
    return ({"distance": distance, "north_lead": distance * (math.cos(bearing) - abs(math.sin(bearing)))},
            {"bearing_deg": math.degrees(bearing) % 360.0})


def vegetable_hollow(world, np):
    """How deep rain stands over the vegetable patch (a priority flood of the page's ground, drained by the lake and
    every watercourse), and how far the mapped walk from the castle doors to the nearest northern greenhouse runs on
    it."""
    import common
    f = _local(world)
    patch = _patch(f, np)
    if not patch.any():
        return ({"median_depth_over_patch": 0.0, "deepest_over_patch": 0.0, "walk_on_patch": 0.0, "walk_length": 0.0},
                {"inconclusive": "no vegetable patch is mapped"})
    ii, jj = np.nonzero(patch)
    box = (slice(max(0, ii.min() - 60), ii.max() + 61), slice(max(0, jj.min() - 60), jj.max() + 61))
    pond = common.fill(f["ground"][box], f["water"][box] > 0.0) - f["ground"][box]
    depth = pond[patch[box]]
    doors = _castle_steps_foot(world, np)
    houses = np.array([c["at"] for a in world.scene()["assets"] if a["id"] == "greenhouses-north"
                       for c in a["components"]], dtype=float).reshape(-1, 2)
    if not len(houses):
        return ({"median_depth_over_patch": float(np.median(depth)), "deepest_over_patch": float(depth.max()),
                 "walk_on_patch": 0.0, "walk_length": 0.0}, {"inconclusive": "no northern greenhouse is mapped"})
    house = houses[np.argmin(np.hypot(*(houses - doors).T))]
    walk, gap = _walk(f, doors, house, np)
    inconclusive = None if _arrived(f, walk, house, np) else f"the walk does not reach the greenhouse ({gap:.1f} m short)"
    observed = {"median_depth_over_patch": float(np.median(depth)), "deepest_over_patch": float(depth.max()),
                "walk_on_patch": _path_length_in(f, walk, patch, np),
                "walk_length": float(np.hypot(*np.diff(walk, axis=0).T).sum())}
    return observed, {"start": doors.tolist(), "end": walk[-1].tolist(), "greenhouse": house.tolist(),
                      "end_short_of_greenhouse": gap, **({"inconclusive": inconclusive} if inconclusive else {}), "patch_m2": float(patch.sum() * np.prod(f["grid"].texel_size()))}


def greenhouse_approaches(world, np):
    """The mapped walks from the castle doors and from the hut's front to the nearest greenhouse of each group, and how
    far the walk to the group it crosses most runs over the vegetable patch."""
    f = _local(world)
    patch = _patch(f, np)
    tris, attr, normal = world.payload_part("hut")
    centre, _, depth, front, _, _ = world.hut_frame(tris, attr, normal)
    starts = {"castle": _castle_steps_foot(world, np), "cabin": centre + front * (depth / 2 + 0.5)}
    groups = {a["id"]: np.array([c["at"] for c in a["components"]], dtype=float).reshape(-1, 2)
              for a in world.scene()["assets"] if a["id"] in ("greenhouses-north", "greenhouses-5b")}
    groups = {gid: houses for gid, houses in groups.items() if len(houses)}
    observed, extra = {}, {}
    for name, start in starts.items():
        crossed = {}
        for gid, houses in groups.items():
            house = houses[np.argmin(np.hypot(*(houses - start).T))]
            walk, gap = _walk(f, start, house, np)
            crossed[gid] = (_path_length_in(f, walk, patch, np), _arrived(f, walk, house, np))
            extra[f"{name}_to_{gid}"] = {"on_patch": crossed[gid][0], "end_short_of_greenhouse": gap,
                                         "length": float(np.hypot(*np.diff(walk, axis=0).T).sum())}
        arrived = [v[0] for v in crossed.values() if v[1]]
        observed[f"{name}_walk_on_patch"] = max(arrived, default=0.0)
        if not arrived:
            extra["inconclusive"] = f"no walk from the {name} reaches a greenhouse"
    if not patch.any():
        extra["inconclusive"] = "no vegetable patch is mapped"
    return observed, extra


def castle_descent(world, np):
    """Walks from the foot of the main doors' steps over open ground (no building, wall, hedge, water or trees), no
    step between neighbouring texels steeper than WALK_GRADE, to dry lawn beside the lake: the lowest such bank
    reached, and the shortest walk to it."""
    from scipy import ndimage as ndi
    f = _local(world)
    lake = float(world.data()["meta"]["lake"])
    wet = f["water"] > 0.0
    lake_water = wet & (np.abs(f["ground"] + f["water"] - lake) < 0.1)
    if not lake_water.any():
        return ({"bank_above_lake": 0.0, "lawn_lead": 0.0, "walk_length": 0.0, "net_descent": 0.0, "greatest_climb": 0.0},
                {"inconclusive": "the local layer has no lake water"})
    lawn = f["surface"] == LAWN
    passable = ~f["blocked"] & ~wet & (f["trees"] < OPEN_TREES)
    foot = _castle_steps_foot(world, np)
    source, dist, pred = _routes(f, foot, passable, np, grade=WALK_GRADE)
    bank = (passable & np.isin(f["surface"], (LAWN, SHINGLE))
            & (ndi.distance_transform_edt(~lake_water) * f["grid"].texel_size()[0] <= BANK_REACH_M)).ravel()
    bank &= np.isfinite(dist)
    if not bank.any():
        return ({"bank_above_lake": 0.0, "lawn_lead": 0.0, "walk_length": 0.0, "net_descent": 0.0, "greatest_climb": 0.0},
                {"inconclusive": "no bank beside the lake is reachable from the castle steps"})
    height = np.where(bank, f["ground"].ravel() - lake, np.inf)
    low = np.flatnonzero(height <= max(BANK_LOW_M, height.min()))
    target = low[np.argmin(dist[low])]
    pts, (i, j) = _trace(f, source, pred, target, np)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    on = lawn[i, j]
    lawn_m = float(seg[on[1:] & on[:-1]].sum())
    z = f["ground"][i, j]
    observed = {"bank_above_lake": float(height[target]), "lawn_lead": 2 * lawn_m - float(seg.sum()),
                "walk_length": float(seg.sum()), "net_descent": float(z[0] - z[-1]),
                "greatest_climb": float(np.max(z - np.minimum.accumulate(z)))}
    return observed, {"start": foot.tolist(), "end": pts[-1].tolist(), "reachable_banks": int(bank.sum()),
                      "lowest_reachable_bank": float(height.min())}


def hut_open_ring(world, np):
    """Open ground (meadow or lawn, clear of trees, buildings, walls and water) in the rings 170-196 m from the hut's
    front door, as its share of the rings carried round the 183 m mid-ring."""
    f = _local(world)
    tris, attr, normal = world.payload_part("hut")
    centre, _, depth, front, _, _ = world.hut_frame(tris, attr, normal)
    door = centre + front * depth / 2
    radius = np.hypot(f["E"] - door[0], f["N"] - door[1])
    ring = (radius >= RING_M[0]) & (radius <= RING_M[1])
    open_ground = (np.isin(f["surface"], OPEN_CLASSES) & (f["trees"] < OPEN_TREES) & ~f["blocked"]
                   & (f["water"] <= 0.0))
    share = float(open_ground[ring].mean())
    mid = 2 * math.pi * sum(RING_M) / 2
    return ({"open_on_mid_ring": share * mid},
            {"door": door.tolist(), "texels": int(ring.sum()), "open_share": share, "mid_ring": mid})


def flying_lawn(world, np):
    """Connected open lawn with a local grade under LAWN_GRADE whose bearing from the castle differs from the Forest
    body's (the largest dense stretch of the page's forest layer) by more than 90 degrees: the largest, as the side of a
    square of its area."""
    import mesh_source as ms
    from scipy import ndimage as ndi
    f = _local(world)
    data = world.data()
    fg = ms.Grid(data["meta"]["forest"])
    dense = ms.decode(data["tex"]["forest"])[..., 0] > 127
    lab, _ = ndi.label(dense, np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return {"largest_side": 0.0}, {"inconclusive": "the page has no dense forest to be opposite"}
    fi, fj = np.nonzero(lab == int(np.argmax(sizes)))
    forest = np.array([v.mean() for v in fg.to_world(fi, fj)])
    castle = np.mean(np.asarray(world.payload_part("castle")[0])[:, :, [0, 2]].reshape(-1, 2), axis=0)
    step = float(f["grid"].texel_size()[0])
    grade = np.hypot(*np.gradient(f["ground"], step))
    lawn = ((f["surface"] == LAWN) & (grade < LAWN_GRADE) & (f["trees"] < OPEN_TREES) & ~f["blocked"]
            & (f["water"] <= 0.0))
    lab, n = ndi.label(lawn, np.ones((3, 3), bool))
    area = np.bincount(lab.ravel()) * step * step
    ce = ndi.mean(f["E"], lab, range(1, n + 1))
    cn = ndi.mean(f["N"], lab, range(1, n + 1))
    away = forest - castle
    off = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(ce - castle[0], cn - castle[1])
                                                     - math.atan2(away[0], away[1]))))))
    opposite = np.flatnonzero(off > 90.0)
    if not len(opposite):
        return ({"largest_side": 0.0}, {"area_m2": 0.0, "forest_centre": forest.tolist(), "castle": castle.tolist()})
    k = opposite[np.argmax(area[1:][opposite])]
    return ({"largest_side": float(math.sqrt(area[k + 1]))},
            {"area_m2": float(area[k + 1]), "centre": [float(ce[k]), float(cn[k])], "off_forest_deg": float(off[k]),
             "forest_centre": forest.tolist(), "castle": castle.tolist()})


def village_road_climb(world, np):
    """The mapped road from where it leaves the High Street (the High Street point the cheapest road-keeping path from
    the gates reaches first) to just outside the gates, its ground every 2 m; and the castle platform against the
    highest ground along the High Street."""
    import build_meshes
    import grounds_grade
    import mesh_village as mv
    f = _local(world)
    village = mv.Village(build_meshes.Scene(world.data(), world.scene()))
    high = village.streets.high
    gates = np.mean(np.asarray(world.data()["meta"]["extras"]["gates"], dtype=float), axis=0)
    castle = np.mean(world.payload_part("castle")[0][:, :, [0, 2]].reshape(-1, 2), axis=0)
    outside = gates + (gates - castle) / np.linalg.norm(gates - castle) * 5.0
    from scipy import ndimage as ndi
    road_mask = f["road"] > 0.3
    corridor = ndi.binary_dilation(road_mask, iterations=ROAD_GAP_TEXELS)   # bridges raster breaks, not open fields
    cost = np.where(road_mask, 1.0, grounds_grade.OFF_ROAD_COST)
    passable = corridor & (~f["blocked"] | road_mask)
    free = np.flatnonzero(passable)
    if not len(free) or np.hypot(f["E"].ravel()[free] - outside[0], f["N"].ravel()[free] - outside[1]).min() > ROAD_SNAP_M:
        zero = {"highest_above_junction": 0.0, "gates_above_junction": 0.0, "total_ascent": 0.0,
                "lowest_relative_to_junction": 0.0, "platform_above_high_street": 0.0}
        return zero, {"inconclusive": "no road starts at the gates"}
    source, dist, pred = _routes(f, outside, passable, np, cost)
    t = np.linspace(0.0, 1.0, 32)
    si, sj = np.unravel_index(source, f["E"].shape)
    li, lj = (np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(f["grid"].to_texel(
        outside[0] + (f["E"][si, sj] - outside[0]) * t, outside[1] + (f["N"][si, sj] - outside[1]) * t), f["E"].shape))
    if ((f["blocked"] | (f["water"] > 0.0)) & ~road_mask)[li, lj].any():
        zero = {"highest_above_junction": 0.0, "gates_above_junction": 0.0, "total_ascent": 0.0,
                "lowest_relative_to_junction": 0.0, "platform_above_high_street": 0.0}
        return zero, {"inconclusive": "something blocks the way from the gates to the road"}
    hs = np.arange(0.0, high.length, 2.0)
    street = np.array([[p.x, p.y] for p in high.interpolate(hs)])
    ti = np.ravel_multi_index(tuple(np.rint(v).astype(int) for v in f["grid"].to_texel(*street.T)), f["E"].shape)
    if not np.isfinite(dist[ti]).any():
        zero = {"highest_above_junction": 0.0, "gates_above_junction": 0.0, "total_ascent": 0.0,
                "lowest_relative_to_junction": 0.0, "platform_above_high_street": 0.0}
        return zero, {"inconclusive": "no road-keeping path joins the gates to the High Street"}
    road, _ = _trace(f, source, pred, ti[np.argmin(dist[ti])], np)
    road = road[::-1]
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(road, axis=0).T))])
    s = np.append(np.arange(0.0, along[-1], 2.0), along[-1])
    page = world.page_ground()
    z, _, _ = page(np.interp(s, along, road[:, 0]), np.interp(s, along, road[:, 1]))
    hz, _, _ = page(street[:, 0], street[:, 1])
    observed = {"highest_above_junction": float(z.max() - z[0]), "gates_above_junction": float(z[-1] - z[0]),
                "total_ascent": float(np.clip(np.diff(z), 0, None).sum()),
                "lowest_relative_to_junction": float(z.min() - z[0]),
                "platform_above_high_street": float(world.levels()["platform"] - hz.max())}
    return observed, {"start": road[0].tolist(), "end": road[-1].tolist(), "samples": len(s),
                      "road_length": float(along[-1])}

PROCEDURES = {E.HUT_MEASUREMENT: hut_shell, E.RISE_MEASUREMENT: gates_hut_rise,
              E.SHACK_MEASUREMENT: shack_above_village, E.SHIP_MEASUREMENT: ship_plank_gap,
              E.LONDON_MEASUREMENT: london_bearing, E.HOLLOW_MEASUREMENT: vegetable_hollow,
              E.APPROACH_MEASUREMENT: greenhouse_approaches, E.DESCENT_MEASUREMENT: castle_descent,
              E.RING_MEASUREMENT: hut_open_ring, E.LAWN_MEASUREMENT: flying_lawn,
              E.ROAD_MEASUREMENT: village_road_climb}


def measure():
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world
    import numpy as np

    if world.SHIFT_M:
        raise ValueError("Published measurements must use the page's actual datum, not a shifted test world")
    inputs = E.measurement_inputs(ROOT)
    if not all(inputs.values()):
        raise ValueError("Missing measurement inputs: " + ", ".join(k for k, v in inputs.items() if not v))
    page_hash = page_tag()
    page = PAGE.read_text(encoding="utf-8")
    for name in ("data", "meshes"):
        payload = (BUILD / f"{name}.js").read_text(encoding="utf-8").strip()
        if not payload or payload not in page:
            raise ValueError(f"build/{name}.js is not the geometry embedded in the current page; rebuild first")
    rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
    records = {}
    for procedure, run in PROCEDURES.items():
        policy = E.MEASUREMENTS[procedure]
        row = rows[policy["row"]]
        if E.measurement_key(row) != policy["requirement_key"]:
            raise ValueError(f"{row['id']}: requirement changed; review this procedure before requalifying it")
        observed, extra = run(world, np)
        record = {"version": E.MEASUREMENT_VERSION, "procedure": procedure, "row": row["id"],
                  "requirement_key": E.measurement_key(row), "page_hash": page_hash, "inputs": inputs,
                  "observed": observed, "units": "m",
                  "executed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "runtime": {"python": platform.python_version(),
                              "packages": {name: importlib.metadata.version(name)
                                           for name in ("numpy", "scipy", "shapely", "wasmtime")}}}
        record.update(extra)
        E.measurement_state(row, record, page_hash, inputs)
        records[row["id"]] = record
    if inputs != E.measurement_inputs(ROOT) or page_hash != page_tag():
        raise ValueError("Scene or procedure inputs changed during measurement; no records were published")
    return {"version": E.MEASUREMENT_VERSION, "rows": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=BUILD / "canon" / "measurements.json")
    args = parser.parse_args(argv)
    with locks.heavy("measuring canon residuals"):
        result = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    for rid, record in result["rows"].items():
        print(rid, record["observed"])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
