"""Canon measurements of the named parts' own sizes and places, of the ways to and between them, and of the trees by
species. Their conditions are in canon_part_policies.py and the parts' names in canon_parts.py. Each returns (observed
values, details) for the decoded world."""

import functools
import math
from typing import NamedTuple

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools.canon_part_policies import limit
from tools.canon_measure_views import bearing, flat, forest_edge, hut_door, main_door, settled

NEARLY_M = 5.0  # a walk arrives when it ends this near its end


# ---------------------------------------------------------------- the castle
def hall_window_by_steps(world, sill=1.5, off=2.0, walk=30.0):
    f, foot = G._local(world), G.steps_foot(world)
    hall = P.mass(world, "great-hall")
    lit = P.lit_panes(world)
    up = np.array([p.sill for p in lit]) - P.ground_below(world, lit)
    from_hall = np.maximum(hall.off([p.plan for p in lit]), 0.0)
    straight = np.array([math.dist(p.plan, foot) for p in lit])
    near = [k for k in np.flatnonzero((up <= sill) & (from_hall <= off) & (straight <= walk))]
    walks = {}
    for k in near or [int(np.argmin(from_hall + 1000.0 * (up > sill) + 1000.0 * (straight > walk)))]:
        found = G.way(f, foot, lit[k].plan + 1.2 * lit[k].out, G.open_ground(f))
        walks[k] = G.length(found.line) + found.gap
    good = [k for k in near if walks[k] <= walk]
    k = min(good or walks, key=walks.get)
    own = P.in_wing(world, "great-hall")
    by_steps = int(np.argmin(straight + 1000.0 * (up > sill)))
    return (
        {
            "windows": len(good),
            "shortest_walk": float(walks[k]),
            "lowest_sill": float(up[k]),
            "from_hall": float(from_hall[k]),
            "steps_window_from_hall": float(from_hall[by_steps]),
            "hall_sill": float((np.array([p.sill for p in own]) - P.ground_below(world, own)).min()),
        },
        {"window": lit[k].at.round(2).tolist(), "by_steps": lit[by_steps].at.round(2).tolist()},
    )


def owlery_top_room(world):
    room = P.top_storeys(P.in_tower(world, "west-tower"), 1)
    d = P.deck(world, "west-tower")
    sill = min(p.sill for p in room)
    lower = 100.0 * float(np.mean([p.sill < sill for p in P.panes(world)]))
    return settled(
        {
            "roof_above_windows": d.floor - max(p.hi[1] for p in room),
            "windows_lower": lower,
            "sill_above_ground": sill - G.ground_at(world, d.at + (d.radius + 1.0) * room[0].out),
            "windows": len(room),
        },
        {},
        "between half and three quarters of the castle's windows are lower: \"high\" is the owner's to say"
        if 50.0 <= lower < 75.0
        else None,
    )


def wall_tops(world, name, cls, cell=2.0):
    """The height of a wing's outer walls round it: their highest stone in every `cell` metres of plan."""
    import mesh_castle

    tris, attr, normal = world.payload_part("castle")
    mid = tris.mean(axis=1)[:, [0, 2]]
    code = mesh_castle.REAL_AUX + mesh_castle.CASTLE_CLASSES.index(cls)
    own = np.all(attr == (4, code), axis=1) & (np.abs(normal[:, 1]) < 0.1) & (np.abs(P.mass(world, name).off(mid)) < 1.0)
    if not own.any():
        raise ValueError(f"no walls round {name}")
    at, top = np.floor(mid[own] / cell).astype(int), tris[own][:, :, 1].max(axis=1)
    _, where = np.unique(at, axis=0, return_inverse=True)
    out = np.full(where.max() + 1, -np.inf)
    np.maximum.at(out, where.ravel(), top)
    return out


def hospital_wing_rise(world):
    threshold = main_door(world).sill
    tops = wall_tops(world, "hospital-wing", "range")
    return (
        {
            "walls_above_threshold": float(np.percentile(tops, 10)) - threshold,
            "upper_windows": sum(p.sill - threshold >= P.STOREY_M for p in P.in_wing(world, "hospital-wing")),
        },
        {"lowest": float(tops.min() - threshold), "median": float(np.median(tops) - threshold)},
    )


def on_the_right(pts, at, ahead):
    """The percent of points in plan that lie to the right of the line from `at` straight ahead."""
    right = np.array([ahead[1], -ahead[0]])
    return 100.0 * float(np.mean((np.asarray(pts) - at) @ right > 0.0))


def great_hall_right(world):
    hall, block, door = P.mass(world, "great-hall"), P.mass(world, "main-doors"), main_door(world)
    i, j = np.nonzero(hall.outline < 0.0)
    pts = np.column_stack(hall.grid.to_world(i, j))
    return (
        {
            "hall_on_right": on_the_right(pts, door.plan, -door.out),
            "gap_to_entrance": float(max(block.off(pts).min(), 0.0)),
        },
        {"way_in_heads": bearing(-door.out), "hall_from_door": (pts.mean(axis=0) - door.plan).round(1).tolist()},
    )


def astronomy_foot(world):
    import mesh_castle
    import mesh_source as ms

    tris = P.tower_tris(world, "astronomy-tower").reshape(-1, 3)
    _, at, r = P.tower_circle(world, "astronomy-tower")
    stem = r / mesh_castle.OVERHANG * mesh_castle.COLUMN
    ground = world.page_ground()(*(at + (stem + 0.3) * np.array([flat(t) for t in range(0, 360, 5)])).T)[0]
    f = G._local(world)
    walls = ms.sample(
        ms.castle_class_sd(world.data()).min(axis=-1),
        ms.Grid(world.data()["meta"]["castle"]),
        f["E"].ravel(),
        f["N"].ravel(),
    )
    grass = (
        np.isin(f["surface"], G.OPEN_CLASSES) & (walls.reshape(f["E"].shape) > 0.0) & (f["water"] <= 0.0) & ~f["building"]
    )
    far = np.where(grass, np.hypot(f["E"] - at[0], f["N"] - at[1]), np.inf)
    k = np.unravel_index(int(np.argmin(far)), far.shape)
    there = np.array([f["E"][k], f["N"][k]])
    knee = lambda p: np.array([p[0], G.ground_at(world, p) + 0.5, p[1]])  # noqa: E731
    between = S.solid(world, "castle").crossed(knee(at + (stem + 0.1) * flat(bearing(there - at))), knee(there))
    return (
        {
            "foot_above_ground": float(tris[:, 1].min() - ground.min()),
            "grass_from_foot": float(max(far[k] - stem - _texel(f) / 2, 0.0)),
        },
        {"grass": there.round(1).tolist(), "wall_between": between},
    )


def _texel(f):
    return float(f["grid"].texel_size()[0])


# ---------------------------------------------------------------- the Willow and the harbour
def open_run(clear, middle):
    """How many of a row of samples round its middle one are clear without a break."""
    if not clear[middle]:
        return 0
    lo = hi = middle
    while lo > 0 and clear[lo - 1]:
        lo -= 1
    while hi < len(clear) - 1 and clear[hi + 1]:
        hi += 1
    return hi - lo + 1


def gap_out(world):
    """The way the gap in the Willow's roots faces, in plan, as the build turns it."""
    import mesh_willow

    turn = mesh_willow.gap_bearing(world.data()["meta"])
    return np.array([math.cos(turn), math.sin(turn)])


def willow_gap(world, step=0.05):
    import materials

    tris, attr, _ = world.payload_part("willow")
    dark, leaves = (np.all(attr == materials.code(n), axis=1) for n in ("willow-root-hole", "willow-leaves"))
    wood, within = S.Solid(tris[~dark & ~leaves], 1.0), S.Solid(tris[dark], 1.0)
    [hole] = P.PARTS["willow/roots/hole"].find(world)
    axis = np.array(world.data()["meta"]["extras"]["willow"][:2], float)
    out = gap_out(world)
    side = np.array([out[1], -out[0]])
    end = float((hole.plan - axis) @ out)

    def clear(o, up):
        """Whether a line in from 4 m out meets the dark of the hole before any root or trunk."""
        a, b = axis + 4.0 * out + o * side, axis + o * side
        y = G.ground_at(world, axis + (end + 0.3) * out + o * side) + up
        a, b = np.array([a[0], y, a[1]]), np.array([b[0], y, b[1]])
        return within.first(a, b) < wood.first(a, b)

    across = np.arange(-1.6, 1.6 + step / 2, step)
    ups = np.arange(0.1, 3.0, step)
    wide, high = [clear(o, 0.3) for o in across], [clear(0.0, u) for u in ups]
    return {"open_width": step * open_run(wide, len(wide) // 2), "open_height": step * open_run(high, 4)}, {
        "faces": bearing(out),
        "open": [round(float(o), 2) for o, w in zip(across, wide) if w][::4],
    }


def harbour_headroom(world):
    import materials

    [mouth] = P.PARTS["grounds/harbour-mouth/opening"].find(world)
    lake = float(world.data()["meta"]["lake"])
    into, side = -mouth.out, np.array([mouth.out[1], -mouth.out[0]])
    tris, attr, _ = world.payload_part("harbour-mouth")
    ivy = tris[np.all(attr == materials.code("ivy"), axis=1)].reshape(-1, 3)
    a, w = (ivy[:, [0, 2]] - mouth.plan) @ into, (ivy[:, [0, 2]] - mouth.plan) @ side
    low = [
        float(ivy[own, 1].min()) - lake
        for lo in np.arange(-1.0, 1.0, 0.25)
        if (own := (w >= lo) & (w < lo + 0.25) & (np.abs(a) < 3.0)).any()
    ]
    if not low:
        raise ValueError("no ivy hangs over the harbour's opening")
    rock = tris[np.all(attr == materials.code("harbour-rock"), axis=1)]
    under = []
    for d in np.arange(1.0, 5.01, 0.5):
        for o in np.arange(-1.0, 1.01, 0.25):
            y = world.surface_heights(rock, *(mouth.plan + d * into + o * side)) - lake
            under += [float(y[y > 0.3].min())] if (y > 0.3).any() else []
    return {"ivy_above_water": max(low), "vault_above_water": min(under), "opening_width": mouth.width}, {
        "ivy": np.round(low, 2).tolist(),
        "vault_highest": max(under),
    }


# ---------------------------------------------------------------- the village, the station and the ways in
def road_out(world, towards, out=250.0):
    """Where the roads that leave the village cross a line `out` metres from the High Street, and of those the one nearest
    a bearing from a place: (point, how far off that bearing)."""
    import shapely
    from scipy import ndimage as ndi

    f = G._local(world)
    line = G.high_street(world).line
    far = shapely.distance(line, shapely.points(f["E"].ravel(), f["N"].ravel())).reshape(f["E"].shape)
    lab, n = ndi.label(G.on_street(f) & (np.abs(far - out) <= 2.0 * _texel(f)), np.ones((3, 3), bool))
    at = np.array([[f["E"][lab == k].mean(), f["N"][lab == k].mean()] for k in range(1, n + 1)])
    start, goal = towards
    off = [abs((bearing(p - start) - bearing(goal - start) + 180.0) % 360.0 - 180.0) for p in at]
    k = int(np.argmin(off))
    return at[k], off[k], at


def dervish_mountain_way(world):
    import shapely
    from tools.canon_measure_village import _route, front_edges

    inn = G.doorstep(world, "three-broomsticks")
    cave = np.array(next(p["p"] for p in world.data()["meta"]["extras"]["poi"] if p["name"] == "Sirius's cave"), float)
    end, off, roads = road_out(world, (inn, cave))
    line, why = _route(world, inn, end)
    pts = G.resampled(line, 1.0)
    front = shapely.union_all(
        [shapely.LineString(ends) for asset, _, ends, _ in front_edges(world) if asset == "dervish-and-banges"]
    )
    far = shapely.distance(front, shapely.points(pts))
    k = int(np.argmin(far))
    return settled(
        {
            "from_front": float(far[k]),
            "way_before": float(k),
            "way_after": float(len(pts) - 1 - k),
            "leaves_off_bearing": float(off),
        },
        {
            "road_out": end.round(1).tolist(),
            "roads_out": np.round(roads, 0).tolist(),
            "way": np.round(line, 0)[::3].tolist(),
        },
        why,
    )


class LakeWay(NamedTuple):
    path: np.ndarray  # the build's own path from the platform
    line: np.ndarray  # the walk on from its end over open ground to the lake's bank
    short: float  # how far short of the bank that walk stops
    from_water: float  # the path's end from the water
    shut: bool  # whether a hedge, wall or building stands straight between those two


@functools.lru_cache(maxsize=None)
def lake_way(world):
    from scipy import ndimage as ndi

    f, wet = G._local(world), G.lake_water(world)
    path = P.lake_walk(world)
    end = path[-1]
    bank = (ndi.distance_transform_edt(~wet) * _texel(f) <= G.BANK_REACH_M) & (f["water"] <= 0.0) & G.open_ground(f)
    found = G.way(f, end, bank, G.open_ground(f))
    far = np.where(wet, np.hypot(f["E"] - end[0], f["N"] - end[1]), np.inf)
    k = np.unravel_index(int(np.argmin(far)), far.shape)
    straight = G.texels(f, G.resampled(np.array([end, [f["E"][k], f["N"][k]]]), 0.5))
    return LakeWay(
        path,
        end[None] if found is None else found.line,
        999.0 if found is None else 0.0,
        float(far[k]),
        bool(f["blocked"][straight].any()),
    )


def station_exits(world):
    al, way = P.alignment(world), lake_way(world)
    f = G._local(world)
    o, along, _ = al.frame
    lo, hi = al.platform
    s = float((al.path.xz[0] - o) @ along)
    [door] = P.station_doors(world, True)
    outside = door.plan + 1.5 * door.out
    found, _ = G.street_way(world, outside, G.gates(world, 5.0))
    road = np.zeros(f["E"].shape, bool)
    road[G.texels(f, found.path[G.on_street(f)[G.texels(f, found.path)]])] = True
    reach = G.way(f, outside, road, G.open_ground(f)) if road.any() else None
    return (
        {
            "lake_way_from_end": 100.0 * max(min(s - lo, hi - s), 0.0) / (hi - lo),
            "lake_way_short": way.short,
            "path_end_from_water": way.from_water,
            "beyond_path": G.length(way.line),
            "platform_doors": len(P.station_doors(world, False)),
            "road_way_short": 999.0 if reach is None else reach.gap,
            "road_way": 0.0 if reach is None else G.length(reach.line),
            "exits_apart": math.dist(al.path.xz[0], door.plan),
        },
        {
            "lake_way_starts": al.path.xz[0].round(1).tolist(),
            "bank": way.line[-1].round(1).tolist(),
            "road_door": door.plan.round(1).tolist(),
            "shut_off_from_water": way.shut,
        },
    )


def front_coach(world):
    import mesh_transport

    standing = [v for v in mesh_transport.consist(P.alignment(world)) if v.kind in ("coach", "van")]
    built = [k for k, _ in P.vehicles(world) if k in ("coach", "van")]
    if built != [v.kind for v in standing]:
        raise ValueError("the train is not as the build lists it")
    first, last = min(v.s0 for v in standing), max(v.s1 for v in standing)
    k = max(k for k, v in enumerate(standing) if v.kind == "coach")
    middle = (standing[k].s0 + standing[k].s1) / 2
    return (
        {
            "coaches": built.count("coach"),
            "front_coach_from_end": 100.0 * (last - middle) / (last - first),
            "vans_ahead": len(standing) - 1 - k,
        },
        {"order": built},
    )


def grounds_entrances(world, float_m=0.5):
    """The gates, by the road to the main steps; and the first-years' way: platform, lake, harbour."""
    from scipy import ndimage as ndi

    f, way = G._local(world), lake_way(world)
    by_road = G.way(f, G.gates(world, 5.0), G.steps_foot(world), G.on_street(f) | G.open_ground(f))
    road = by_road.gap <= NEARLY_M
    [mouth] = P.PARTS["grounds/harbour-mouth/opening"].find(world)
    lab, _ = ndi.label(G.lake_water(world) & (f["water"] >= float_m), np.ones((3, 3), bool))
    far = lambda at: np.where(lab > 0, np.hypot(f["E"] - at[0], f["N"] - at[1]), np.inf)  # noqa: E731
    a, b = far(way.line[-1]), far(mouth.plan + 3.0 * mouth.out)
    i, j = (np.unravel_index(int(np.argmin(d)), d.shape) for d in (a, b))
    lake = bool(way.short <= NEARLY_M and lab[i] == lab[j] and a[i] <= 15.0 and b[j] <= NEARLY_M)
    return (
        {
            "entrances": int(road) + int(lake),
            "gates_way": G.length(by_road.line),
            "lake_way": G.length(way.path) + G.length(way.line),
            "beyond_path": G.length(way.line),
            "harbour_water": float(f["water"][j]),
        },
        {
            "gates": bool(road),
            "lake": lake,
            "boats_from_bank": float(a[i]),
            "boats_to_mouth": float(b[j]),
            "gates_way_short": by_road.gap,
            "shut_off_from_water": way.shut,
        },
    )


# ---------------------------------------------------------------- the trees by species
@functools.lru_cache(maxsize=None)
def _grown(world, box):
    trees = G.standing_trees(world, np.array(box[:2]), np.array(box[2:]))
    return trees, P.species(world.kit(), trees)


def grown(world, lo, hi):
    """(the trees the page stands between two corners, their species as it draws them close up)."""
    return _grown(world, (*np.asarray(lo, float).tolist(), *np.asarray(hi, float).tolist()))


def picked(trees, own):
    return G.Trees(*(v[own] for v in trees))


def beside_path(line, at, half, reach=5.0, along=10.0):
    """For each point of a path every metre: which trunks stand beside it on the left, and which on the right: within
    `reach` of its edge, and `along` metres either way along it."""
    pts = G.resampled(line, 1.0)
    way = np.gradient(pts, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    rel = at[None] - pts[:, None]
    ahead = (rel * way[:, None]).sum(axis=2)
    left = way[:, None, 0] * rel[..., 1] - way[:, None, 1] * rel[..., 0]
    near = np.abs(ahead) <= along
    return near & (left > 0) & (left <= half + reach), near & (left < 0) & (-left <= half + reach)


def pines_lake_walk(world):
    import railway

    line = P.lake_walk(world)
    trees, kinds = grown(world, line.min(axis=0) - 20.0, line.max(axis=0) + 20.0)
    left, right = beside_path(line, trees.at, railway.PATH_HALF_M)
    either = left.any(axis=1) | right.any(axis=1)
    if not either.any():
        return {"both_sides": 0.0, "either_side": 0.0, "pines_left": 0.0, "pines_right": 0.0, "wooded_stretch": 0.0}, {}
    first, last = np.flatnonzero(either)[[0, -1]]
    on = slice(first, last + 1)
    both = 100.0 * float((left.any(axis=1) & right.any(axis=1))[on].mean())
    some = 100.0 * float(either[on].mean())
    pines = [
        100.0 * float(np.mean(kinds[side.any(axis=0)] == "scots-pine")) if side.any() else 0.0 for side in (left, right)
    ]
    asked = [limit("pines-lake-walk-v1", m) for m in ("both_sides", "pines_left", "pines_right")]
    enough = all(v >= least for v, least in zip((both, *pines), asked))
    return settled(
        {
            "both_sides": both,
            "either_side": some,
            "pines_left": pines[0],
            "pines_right": pines[1],
            "wooded_stretch": float(last - first),
        },
        {"trees": int((left | right).any(axis=0).sum()), "walk": G.length(line), "wooded_from": int(first)},
        "trees and pines stand beside most of the way, but not as thickly as when the owner accepted them"
        if not enough and some >= 50.0 and max(pines) > 0
        else None,
    )


def into_forest(world):
    """(the place where the Forest's edge comes nearest the hut, the trees within 900 m of it that stand in the Forest, their
    species)."""
    edge, _ = forest_edge(world)
    at = edge[np.argmin(np.hypot(*(edge - hut_door(world).plan).T))]
    trees, kinds = grown(world, at - 900.0, at + 900.0)
    own = (np.hypot(*(trees.at - at).T) <= 900.0) & P.in_forest(world, trees.at)
    return at, picked(trees, own), kinds[own]


def close_together(at, within):
    from scipy.spatial import cKDTree

    return np.array(sorted(cKDTree(at).query_pairs(within)), int).reshape(-1, 2) if len(at) > 1 else np.zeros((0, 2), int)


def yew_pair(world):
    at, trees, kinds = into_forest(world)
    own = (kinds == "yew") & (np.hypot(*(trees.at - at).T) >= 600.0)
    yews = picked(trees, own)
    wide = P.trunk_widths(world.kit(), yews)
    near, pairs = close_together(yews.at, 5.0), close_together(yews.at, 10.0)
    good = near[(wide[near] >= 0.6).all(axis=1)] if len(near) else near
    old = pairs[(wide[pairs] >= 0.6).all(axis=1)] if len(pairs) else pairs
    apart = min((math.dist(yews.at[a], yews.at[b]) for a, b in old), default=999.0)
    return settled(
        {
            "pairs": len(good),
            "pairs_any_girth": len(near),
            "pairs_within_10_m": len(pairs),
            "yews": len(yews.at),
            "closest_old_pair": apart,
            "thickest": float(wide.max()) if len(wide) else 0.0,
        },
        {"first_pair": yews.at[good[0]].round(1).tolist() if len(good) else None, "edge": at.round(1).tolist()},
        f"the closest two old yews stand {apart:.1f} m apart, farther than the owner accepted"
        if len(old) and apart > limit("yew-pair-v1", "closest_old_pair")
        else None,
    )


@functools.lru_cache(maxsize=None)
def _lake_squares(world):
    from scipy.spatial import cKDTree

    f, wet = G._local(world), G.lake_water(world)
    return cKDTree(np.column_stack([f["E"][wet], f["N"][wet]]))


def _shore_distance(world, at):
    return np.maximum(_lake_squares(world).query(at)[0] - _texel(G._local(world)) / 2, 0.0)


def lake_edge_beech(world):
    from scipy.spatial import cKDTree

    f, wet = G._local(world), G.lake_water(world)
    lo, hi = (np.array([fn(f["E"][wet]), fn(f["N"][wet])]) for fn in (np.min, np.max))
    trees, kinds = grown(world, lo - 15.0, hi + 15.0)
    grass = (f["surface"] == G.LAWN) & (f["water"] <= 0.0)
    to_grass = cKDTree(np.column_stack([f["E"][grass], f["N"][grass]])).query(trees.at)[0]
    beech, water = kinds == "beech", _shore_distance(world, trees.at)
    good = beech & (water <= 5.0) & (to_grass <= 5.0) & (trees.crown >= 3.0)
    return (
        {
            "beeches": int(good.sum()),
            "widest_crown": float(trees.crown[good].max()) if good.any() else 0.0,
            "beeches_within_10_m": int((beech & (water <= 10.0)).sum()),
        },
        {"places": trees.at[good][:6].round(1).tolist()},
    )


def bare_circles(outline, trunks, step=0.5):
    """(points inside an outline, how far each lies from the nearest trunk or the outline): the trunk-free circles on it."""
    import shapely
    from scipy.spatial import cKDTree

    x0, y0, x1, y1 = outline.bounds
    e, n = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    pts = np.column_stack([e.ravel(), n.ravel()])
    pts = pts[shapely.contains_xy(outline, *pts.T)]
    room = shapely.distance(outline.exterior, shapely.points(pts))
    return pts, np.minimum(room, cKDTree(trunks).query(pts)[0]) if len(trunks) else room


BARE_M, PINE_TALL_M, PINE_NEAR_M = 5.0, 20.0, 3.0


def grawp_place(world):
    import shapely
    from scipy.spatial import cKDTree

    patch = G.clearing(world, "grawps-clearing")
    lo, hi = np.array(patch.bounds[:2]), np.array(patch.bounds[2:])
    trees, kinds = grown(world, lo - 35.0, hi + 35.0)
    off = shapely.distance(patch, shapely.points(trees.at))
    pts, room = bare_circles(patch, trees.at)
    core = pts[room >= BARE_M / 2]  # the middles of bare patches wide enough
    from_core = cKDTree(core).query(trees.at)[0] - BARE_M / 2 if len(core) else np.full(len(trees.at), np.inf)
    pine = kinds == "scots-pine"
    tall, near = pine & (trees.height >= PINE_TALL_M) & (from_core <= PINE_NEAR_M), pine & (off <= 30.0)
    e, n = np.meshgrid(np.arange(lo[0] - 60.0, hi[0] + 60.0, 2.0), np.arange(lo[1] - 60.0, hi[1] + 60.0, 2.0))
    wet = world.page_ground()(e.ravel(), n.ravel())[1] > 0.0
    to_wet = shapely.distance(patch, shapely.points(e.ravel()[wet], n.ravel()[wet])).min() if wet.any() else 60.0
    f, path = G._local(world), G.forest_path(world)
    inked = np.column_stack([f["E"][path.mask], f["N"][path.mask]])
    from_path = shapely.distance(patch, shapely.points(np.concatenate([inked, path.beyond]))).min()
    beside = trees.height[pine & (from_core <= PINE_NEAR_M)]
    return settled(
        {
            "from_hut": float(patch.distance(shapely.Point(hut_door(world).plan))),
            "wet_ground": float(to_wet),
            "trees_inside": int((off == 0.0).sum()),
            "bare_width": 2.0 * float(room.max()),
            "from_path": float(from_path),
            "tallest_beside": float(beside.max(initial=0.0)),
            "tall_pines": int(tall.sum()),
            "pines_near": int(near.sum()),
            "tallest_near": float(trees.height[near].max(initial=0.0)),
        },
        {"pines_beside_patch": len(beside)},
        f"the tallest pine beside the bare patch is {beside.max(initial=0.0):.1f} m, shorter than the owner accepted"
        if near.any() and beside.max(initial=0.0) < limit("grawp-place-v1", "tallest_beside")
        else None,
    )


def clearing_beech(world):
    import shapely

    good, near, tallest, places = 0, 0, 0.0, []
    for name in ("grawps-clearing", "aragogs-hollow"):
        patch = G.clearing(world, name)
        trees, kinds = grown(world, np.array(patch.bounds[:2]) - 12.0, np.array(patch.bounds[2:]) + 12.0)
        over = (
            (kinds == "beech")
            & (shapely.distance(patch, shapely.points(trees.at)) <= trees.crown)
            & ~shapely.contains_xy(patch, *trees.at.T)
        )
        tall = over & (trees.height >= 15.0)
        good, near = good + int(tall.sum()), near + int(over.sum())
        tallest = max(tallest, float(trees.height[tall].max(initial=0.0)))
        places += [[name, *t] for t in trees.at[tall].round(1).tolist()]
    return {"beeches": good, "tallest": tallest, "beeches_near": near}, {"places": places[:6]}


def tall_oaks(world):
    _, trees, kinds = into_forest(world)
    own = (kinds == "oak") & (trees.height >= 10.0)
    return {"oaks": int(own.sum()), "tallest": float(trees.height[own].max(initial=0.0))}, {"trees": len(kinds)}


def lawn_oak(world):
    from scipy.spatial import cKDTree

    f = G._local(world)
    lawn, details = G.lawn_across(world)
    if lawn is None:
        return {"oaks": 0, "widest_crown": 0.0, "oaks_within_10_m": 0}, details
    pts = np.column_stack([f["E"][lawn], f["N"][lawn]])
    trees, kinds = grown(world, pts.min(axis=0) - 12.0, pts.max(axis=0) + 12.0)
    off = np.maximum(cKDTree(pts).query(trees.at)[0] - _texel(f) / 2, 0.0)
    oak = (kinds == "oak") & (2.0 * trees.crown >= 4.0)
    good = oak & (off <= 5.0)
    near = int((oak & (off <= 10.0)).sum())
    return settled(
        {
            "oaks": int(good.sum()),
            "widest_crown": 2.0 * float(trees.crown[good].max(initial=0.0)),
            "oaks_within_10_m": near,
        },
        {"places": trees.at[good][:6].round(1).tolist(), "lawn_centre": details.get("centre")},
        "the nearest oak stands 5 to 10 m off the lawn" if not good.any() and near else None,
    )


def oak_cover(world):
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from tools.canon_measure_forest import edge_walk

    found, why = edge_walk(world)
    if why:
        return settled(
            {"oaks": 0, "thickest": 0.0, "thickest_at_ground": 0.0, "drawn_from_afar": 0.0, "tall_oaks": 0}, {}, why
        )
    line = found[0]
    f = G._local(world)
    wood = G.forest(world)[0]
    edge = wood & ~ndi.binary_erosion(wood, np.ones((3, 3), bool))
    trees, kinds = grown(world, line.min(axis=0) - 160.0, line.max(axis=0) + 160.0)
    to_edge = cKDTree(np.column_stack([f["E"][edge], f["N"][edge]])).query(trees.at)[0]
    own = (kinds == "oak") & (trees.height >= 10.0) & (to_edge <= 10.0) & (cKDTree(line).query(trees.at)[0] <= 150.0)
    oaks = picked(trees, own)
    wide = P.trunk_widths(world.kit(), oaks)
    good = wide >= 0.6
    thickest = float(wide.max(initial=0.0))
    return settled(
        {
            "oaks": int(good.sum()),
            "thickest": thickest,
            "thickest_at_ground": float(P.trunk_widths(world.kit(), oaks, 0.0).max(initial=0.0)),
            "drawn_from_afar": float((2.0 * oaks.trunk).max(initial=0.0)),
            "tall_oaks": int(own.sum()),
        },
        {"places": oaks.at[good][:6].round(1).tolist()},
        "the thickest hides only a man standing side-on" if not good.any() and thickest >= 0.45 else None,
    )


PROCEDURES = {
    "hall-window-by-steps-v1": hall_window_by_steps,
    "owlery-top-room-v1": owlery_top_room,
    "hospital-wing-rise-v1": hospital_wing_rise,
    "great-hall-right-v1": great_hall_right,
    "astronomy-foot-v1": astronomy_foot,
    "willow-gap-v1": willow_gap,
    "harbour-headroom-v1": harbour_headroom,
    "dervish-mountain-way-v1": dervish_mountain_way,
    "station-exits-v1": station_exits,
    "front-coach-v1": front_coach,
    "grounds-entrances-v1": grounds_entrances,
    "pines-lake-walk-v1": pines_lake_walk,
    "yew-pair-v1": yew_pair,
    "lake-edge-beech-v1": lake_edge_beech,
    "grawp-place-v1": grawp_place,
    "clearing-beech-v1": clearing_beech,
    "tall-oaks-v1": tall_oaks,
    "lawn-oak-v1": lawn_oak,
    "oak-cover-v1": oak_cover,
}
