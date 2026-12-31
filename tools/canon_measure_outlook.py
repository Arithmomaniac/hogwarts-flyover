"""Canon measurements of outlooks: from the castle, its lawn and the air, along the High Street, from the drive, the hut and
the Forest's edge. Their conditions are in canon_open_policies.py, and how lines pass the page's trees is in canon_trees.py.
Each returns (observed values, details) for the decoded world."""

import functools
import math

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools import canon_trees as T
from tools.canon_measure_parts import _shore_distance, _texel, gap_out, grown, picked
from tools.canon_measure_shore import (
    TREES_DISAGREE,
    apart,
    banks,
    in_view,
    lake_squares,
    levels,
    people,
    rounds_of_castle,
    spread_over,
    thinned,
    walks,
)
from tools.canon_measure_views import (
    CHEST_UP_M,
    EYE_M,
    at_height,
    bearing,
    body,
    eyes_of,
    face_grid,
    facing,
    flat,
    main_door,
    on_ground,
    settled,
    upper,
    willow_crown,
)
from tools.canon_open_policies import limit
from tools.canon_sight import BLOCKED, CLEAR, UNSURE


def turned(a, b):
    """The angle between two bearings, or many of them, in degrees."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def walls_between(world, eyes, targets, look=None, **kw):
    """canon_sight.between without the trees, for many lines at once."""
    e, t = np.repeat(np.arange(len(eyes)), len(targets)), np.tile(np.arange(len(targets)), len(eyes))
    ahead = np.ones(len(e), bool) if look is None else ((targets[t] - eyes[e])[:, [0, 2]] * look[e]).sum(axis=1) > 0.05
    out = np.full(len(e), BLOCKED)
    out[ahead] = T.past_walls(world, eyes[e][ahead], targets[t][ahead], **kw)
    return out.reshape(len(eyes), len(targets))


def window_eyes(windows):
    """The middle of each window's glass and its corners: (places, the way each looks, which window)."""
    eyes, look, which = eyes_of(windows)
    keep = np.isin(np.tile(np.arange(9), len(windows)), (0, 2, 4, 6, 8))
    return eyes[keep], look[keep], which[keep]


# ---------------------------------------------------------------- from the castle
@functools.lru_cache(maxsize=None)
def lake_middle(world):
    """The lake's point farthest from any shore, and how far that is."""
    from scipy import ndimage as ndi

    f, wet = G._local(world), lake_squares(world)
    far = ndi.distance_transform_edt(np.pad(wet, 1))[1:-1, 1:-1] * _texel(f)
    k = np.unravel_index(int(np.argmax(far)), far.shape)
    return np.array([f["E"][k], f["N"][k]]), float(far[k])


def lawn_top_lake_middle(world):
    f, door, foot = G._local(world), main_door(world), G.steps_foot(world)
    middle, from_shore = lake_middle(world)
    disc = np.concatenate(
        [middle[None]]
        + [middle + r * np.array([flat(b) for b in range(0, 360, 360 // n)]) for r, n in ((2.5, 8), (4.8, 12))]
    )
    targets = at_height(disc, levels(world)["lake"] + 0.05)
    grass = np.isin(f["surface"], G.OPEN_CLASSES) & ~f["blocked"] & (f["water"] <= 0.0) & (f["trees"] < G.OPEN_TREES)
    rel = np.stack([f["E"] - foot[0], f["N"] - foot[1]], axis=-1)
    out, side = rel @ door.out, np.abs(rel @ np.array([door.out[1], -door.out[0]]))
    drop = f["ground"] - G.ground_at(world, foot)

    def tried(mask, step):
        pts = np.column_stack([f["E"][mask], f["N"][mask]])
        pts = pts[thinned(pts, step)]
        lo, hi = T.every(world, on_ground(world, pts, EYE_M), targets)
        ok = lambda s: np.where(s[:, 0] >= 0.5, 100.0 * s.mean(axis=1), np.minimum(100.0 * s.mean(axis=1), 49.0))  # noqa: E731
        return pts, ok(lo), ok(hi)

    top = grass & (out >= 3.0) & (out <= 75.0) & (side <= 75.0) & (drop >= -3.0)
    pts, lo, hi = tried(top, 4.0)
    wide = grass & (out >= -20.0) & (out <= 150.0) & (side <= 250.0) & ~top & (drop >= -12.0)
    other, seen, _ = tried(wide, 10.0)
    off = np.abs((other - foot) @ np.array([door.out[1], -door.out[0]]))
    return settled(
        {
            "middle_in_view": float(lo.max()),
            "if_trees_allow": float(hi.max()),
            "places": len(pts),
            "nearest_view": float(off[seen >= 50.0].min()) if (seen >= 50.0).any() else 999.0,
        },
        {
            "lake_middle": middle.round(1).tolist(),
            "middle_from_shore": from_shore,
            "if_there_were_no_trees": 100.0
            * float((walls_between(world, on_ground(world, pts, EYE_M), targets) != BLOCKED).mean(axis=1).max()),
            "nearest_place_with_view": other[seen >= 50.0][np.argmin(off[seen >= 50.0])].round(1).tolist()
            if (seen >= 50.0).any()
            else None,
        },
        TREES_DISAGREE if lo.max() < 50.0 <= hi.max() else None,
    )


def ship_topsail(world):
    import materials

    tris, attr, _ = world.payload_part("ship")
    canvas = np.all(attr == materials.code("sail"), axis=1)
    label = np.full(len(tris), -1)
    label[canvas] = P.welded(tris[canvas], 1e-3)
    top = max(np.unique(label[canvas]), key=lambda k: float(tris[label == k][:, :, 1].mean()))
    sail = label == top
    at, face = spread_over(tris[sail], 20)
    rest = S.Solid(tris[~sail])
    windows = facing(upper(world), at.mean(axis=0)[[0, 2]], 0.05)
    eyes, look, which = window_eyes(windows)
    quick = walls_between(world, eyes, at[::7], look) != BLOCKED
    some = np.unique(which[quick.any(axis=1)])
    best, best_maybe, good = 0.0, 0.0, 0
    for k in some:
        lo, hi = in_view(world, eyes[which == k], at, face, extra=(rest,))
        best, best_maybe = max(best, float(lo.max())), max(best_maybe, float(hi.max()))
        good += lo.max() >= 50.0
    return settled(
        {"sail_in_view": best, "if_trees_allow": best_maybe, "windows": int(good)},
        {
            "sail_above_water": float(at[:, 1].mean() - levels(world)["lake"]),
            "windows_tried": len(windows),
            "windows_with_some_view": len(some),
            "sail": at.mean(axis=0).round(1).tolist(),
        },
        "only part of the sail shows: whether that is enough is the owner's to say"
        if 10.0 <= best < 50.0 and best_maybe < 50.0
        else TREES_DISAGREE
        if best < 50.0 <= best_maybe
        else None,
    )


BEARD_UP_M, EVENING_SUN_DEG = 1.45, 15.0


def beard_evening_sun(world):
    door, treads = main_door(world), P.treads(world)
    side = np.array([door.out[1], -door.out[0]])
    spots, step = [], []
    for k, t in enumerate(treads):
        plan = door.plan + side * ((t.plan - door.plan) @ side) + door.out * ((t.plan - door.plan) @ door.out)
        for o in (-1.0, 0.0, 1.0):
            spots.append([*(plan + o * side), t.at[1] + BEARD_UP_M])
            step.append(k)
    spots, step = np.array(spots)[:, [0, 2, 1]], np.array(step)
    windows = P.PARTS["grounds/hut-front/windows"].find(world)
    eyes, look, _ = eyes_of(windows)
    lo, _ = T.every(world, eyes, spots, look)
    shown = (lo >= T.THROUGH).any(axis=0)
    lit, maybe, high = [], [], []
    for _, az, up in S.day(world, (1994, 6, 6), 16.0, 22.0):
        if up > EVENING_SUN_DEG or up < 0.0 or az < 180.0 or not shown.any():
            continue
        state = np.full(len(spots), BLOCKED)
        state[shown] = S.to_sky(world, spots[shown], az, up)
        lit.append(set(step[state == CLEAR].tolist()))
        maybe.append(bool((state >= UNSURE).any()))
        high.append(up)
    good = [k for k, s in enumerate(lit) if s]
    return settled(
        {
            "minutes": len(good),
            "sun_height": high[good[len(good) // 2]] if good else 0.0,
            "steps_lit": len(set().union(*lit)) if good else 0,
        },
        {
            "beards_in_view": int(shown.sum()),
            "beards_tried": len(spots),
            "windows": len(windows),
            "lowest_sun": min((high[k] for k in good), default=None),
        },
        "trees may keep the sun off the steps" if not good and any(maybe) else None,
    )


AIR_UP_M = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0)


def castle_silhouette_air(world):
    f, wet = G._local(world), lake_squares(world)
    castle, lake = G.castle_centre(world), levels(world)["lake"]
    water = np.column_stack([f["E"][wet], f["N"][wet]])
    water = water[thinned(water, 200.0)]
    away = apart(castle, water)
    water = water[(away >= 100.0) & (away <= 1500.0)]
    towers = []
    for name, tris, turret in rounds_of_castle(world):
        if not turret:
            pts = tris.reshape(-1, 3)
            plan = (pts[:, [0, 2]].min(axis=0) + pts[:, [0, 2]].max(axis=0)) / 2
            towers.append((name, plan, float(np.ptp(pts[:, [0, 2]], axis=0).max()) / 2, float(pts[:, 1].max())))
    base = levels(world)["platform"]
    some = T.stand(world, (*(castle - 1000.0).tolist(), *(castle + 1000.0).tolist()))
    best, highest = (0, 0.0, 0.0, None, None), 0.0
    for up in AIR_UP_M:
        for p in water:
            eye = np.array([p[0], lake + up, p[1]])
            names = [name for name, plan, r, top in towers if against_sky(world, eye, plan, r, base, top, some)]
            if len(names) >= 2:
                highest = max(highest, up)
            if len(names) > best[0]:
                best = (len(names), math.dist(castle, p), up, names, p.round(0).tolist())
    return {"towers": best[0], "from_castle": best[1], "above_water": best[2], "highest_place": highest}, {
        "which": best[3],
        "place": best[4],
        "places_tried": len(water) * len(AIR_UP_M),
    }


def against_sky(world, eye, plan, r, base, top, some=None, levels=10):
    """Whether a tower stands against open sky from an eye over at least half of what shows of it, its top included."""
    far = math.dist(plan, eye[[0, 2]])
    az = bearing(plan - eye[[0, 2]])
    if far <= r + 1.0 or math.degrees(math.atan2(top - eye[1], far)) <= S.horizon(world, eye, az).angle:
        return False
    y = np.linspace(base, top - 0.3, levels)
    tilt = (y - eye[1]) / (far - r - 0.3)
    front = np.column_stack(
        [np.full(levels, plan[0] - (r + 0.3) * flat(az)[0]), y, np.full(levels, plan[1] - (r + 0.3) * flat(az)[1])]
    )
    beyond = np.column_stack(
        [
            np.full(levels, plan[0] + (r + 0.5) * flat(az)[0]),
            eye[1] + (far + r + 0.5) * tilt,
            np.full(levels, plan[1] + (r + 0.5) * flat(az)[1]),
        ]
    )
    if T.to_sky(world, beyond[-1:], az, math.degrees(math.atan(tilt[-1])), some)[0] < T.THROUGH:
        return False
    shown = T.open_share(world, eye, front)[0] >= 0.5
    if not shown[-1]:
        return False
    sky = np.zeros(levels, bool)
    sky[shown] = T.to_sky(world, beyond[shown], az, np.degrees(np.arctan(tilt[shown])), some) >= T.THROUGH
    return bool(sky[-1] and sky.sum() >= shown.sum() / 2)


def crown_side(at, base, height, crown, eye, n=40):
    """Places over the side of a broadleaved crown that faces an eye, as the page draws it from afar."""
    k = np.arange(n) + 0.5
    y, turn = 1.0 - 2.0 * k / n, np.pi * (1.0 + 5.0**0.5) * k
    r = np.sqrt(1.0 - y * y)
    ball = np.column_stack([r * np.cos(turn), y, r * np.sin(turn)])
    pts = np.array([at[0], base + 0.64 * height, at[1]]) + ball * [crown, 0.36 * height, crown]
    normal = ball / [crown, 0.36 * height, crown]
    return pts[((eye - pts) * normal).sum(axis=1) > 0.0]


def dormitory_beech(world):
    windows = P.in_tower(world, "gryffindor-tower")
    middle = P.tower_circle(world, "gryffindor-tower")[1]
    trees, kinds = grown(world, middle - 610.0, middle + 610.0)
    water = _shore_distance(world, trees.at)
    own = (kinds == "beech") & (water <= 15.0) & (apart(middle, trees.at) <= 600.0)
    trees, water = picked(trees, own), water[own]
    base = world.page_ground()(trees.at[:, 0], trees.at[:, 1])[0]
    eyes, look, which = window_eyes(windows)
    found = []
    for k in np.flatnonzero(trees.height >= 11.0):
        to = trees.at[k] - eyes[:, [0, 2]]
        ahead = (to * look).sum(axis=1) >= 0.5 * np.linalg.norm(to, axis=1)
        top = np.array([trees.at[k][0], base[k] + 0.8 * trees.height[k], trees.at[k][1]])
        if not ahead.any():
            continue
        ahead[ahead] = T.past_walls(world, eyes[ahead], np.tile(top, (int(ahead.sum()), 1))) != BLOCKED
        shares = [(0.0, 0.0)]
        for eye in eyes[ahead]:
            pts = crown_side(trees.at[k], base[k], trees.height[k], trees.crown[k], eye)
            lo, hi = T.open_share(world, eye, pts, but=[trees.at[k]])
            shares.append((100.0 * float(lo.mean()), 100.0 * float(hi.mean())))
        found.append(
            (
                max(s[0] for s in shares),
                max(s[1] for s in shares),
                float(water[k]),
                float(trees.height[k]),
                trees.at[k].round(1).tolist(),
            )
        )
    good = [v for v in found if v[0] >= 50.0 and v[2] <= 10.0]
    best = max(good or [v for v in found if v[2] <= 10.0] or [(0.0, 0.0, 999.0, 0.0, None)])
    wider = [v for v in found if v[0] >= 50.0 and v[2] > 10.0]
    return settled(
        {
            "beeches": len(good),
            "crown_in_view": best[0],
            "beech_high": best[3],
            "beech_from_water": best[2],
            "tallest_near_shore": max((v[3] for v in found if v[0] > 0.0), default=0.0),
        },
        {"beech": best[4], "beeches_tried": len(found), "windows": len(windows), "beeches_near_shore": len(trees.at)},
        "the only such beech stands 10 to 15 m from the water" if not good and wider else None,
        TREES_DISAGREE if not good and not wider and any(v[1] >= 50.0 and v[2] <= 10.0 for v in found) else None,
    )


# ---------------------------------------------------------------- the High Street
def street_places(world, step, sides=(0.0,)):
    """Places along the High Street's middle, and so far to either side of it, that no building stands on: (in plan, the way
    down the street there)."""
    line, f = G.high_street(world).line, G._local(world)
    out = []
    for s in np.arange(2.0, line.length - 2.0, step):
        at, on = (np.array(line.interpolate(v).coords[0]) for v in (s, s + 1.0))
        way = (on - at) / np.linalg.norm(on - at)
        out += [(at + o * np.array([way[1], -way[0]]), way) for o in sides]
    at, way = (np.array(v) for v in zip(*out))
    free = ~f["building"][G.texels(f, at)]
    return at[free], way[free]


RIDER_M = 3.0  # Hagrid's eyes, as the register has them for this walk
PROUD_M = 0.35  # a door or window is looked for this far out from its own face, clear of the recess it is set in


def inn_from_high_street(world):
    mid, out = G.front(world, "hogs-head")
    tris, _, normal = world.payload_part("hogs-head")
    fronts = (normal[:, [0, 2]] @ out > 0.9) & (np.abs((tris.mean(axis=1)[:, [0, 2]] - mid) @ out) < 1.5)
    at, face = spread_over(tris[fronts], 60)
    features = [*P.shop_doors(world, "hogs-head"), *P.shop_sign(world, "hogs-head"), *P.front_windows(world, "hogs-head")]
    features = [p for p in features if p.out @ out > 0.7]
    places, _ = street_places(world, 2.0, (-2.0, 0.0, 2.0))
    places = places[((places - mid) @ out > 0.0) & (apart(mid, places) <= 250.0)]
    eyes = on_ground(world, places, EYE_M)
    lo, hi = in_view(world, eyes, at, face)
    whole_ = np.zeros(len(eyes), int)
    for k in np.flatnonzero(lo >= 5.0):
        whole_[k] = sum((T.every(world, eyes[k], face_grid(p, 3, 3, PROUD_M))[0] >= T.THROUGH).all() for p in features)
    k = int(np.lexsort([lo, np.minimum(whole_, 1) * (lo >= 10.0)])[-1])
    return settled(
        {"front_in_view": float(lo[k]), "features_in_view": int(whole_[k]), "from_inn": math.dist(places[k], mid)},
        {
            "place": places[k].round(1).tolist(),
            "most_in_view": float(lo.max()),
            "places_with_a_glimpse": int(((lo >= 10.0) & (whole_ > 0)).sum()),
            "places_tried": len(eyes),
        },
        TREES_DISAGREE if lo.max() < 10.0 <= hi.max() else None,
    )


def street_skyline(world):
    import shapely

    street = G.high_street(world)
    fronts = [G.front(world, a) for a in P.SHOP_NAMES if a not in ("puddifoots", "hogs-head")]
    fronts = [(m, o) for m, o in fronts if abs(street.side(m)) <= 15.0]
    places, _ = street_places(world, 5.0)
    gate = G.gates(world, 5.0)
    rows = []
    for at in places:
        eye = on_ground(world, at, EYE_M)[0]
        shops = [
            bearing(m - at)
            for m, o in fronts
            if math.dist(m, at) <= 60.0
            and (at - m) @ o > 0.0
            and T.past_walls(world, eye, on_ground(world, m + 0.2 * o, 2.0))[0] == CLEAR
        ]
        if not shops:
            continue
        az = np.arange(0.0, 360.0, 1.0)
        near = np.min([turned(az, b) for b in shops], axis=0) <= 60.0
        hills = [(a, S.horizon(world, eye, a)) for a in az[near]]
        hills = [(a, h) for a, h in hills if h.angle >= 3.0]
        if not hills:
            continue
        ends = np.array(
            [
                eye
                + min(0.98 * h.distance, 600.0)
                * np.array([flat(a)[0], math.tan(math.radians(h.angle - 0.1)), flat(a)[1]])
                for a, h in hills
            ]
        )
        lo, hi = T.open_share(world, eye, ends)
        rows.append(
            (
                at,
                float((lo >= 0.5).sum()),
                float((hi >= 0.5).sum()),
                max((h.angle for (a, h), s in zip(hills, lo) if s >= 0.5), default=0.0),
            )
        )
    best = None
    line = street.line
    ends = [np.array(line.interpolate(s, normalized=True).coords[0]) for s in (0.0, 1.0)]
    way, _ = G.street_way(world, max(ends, key=lambda p: math.dist(p, gate)), gate)
    turn, where = G.turns(way.line, 15.0)
    along = shapely.LineString(way.line)
    for at, sure, maybe, high in rows:
        ahead = where - 15.0 - along.project(shapely.Point(at))
        near = np.flatnonzero((np.abs(turn) >= 30.0) & (ahead >= 0.0) & (ahead <= 100.0))
        sharp = float(np.abs(turn[near]).max()) if len(near) else float(np.abs(turn[ahead >= 0.0]).max(initial=0.0))
        got = (
            len(near) > 0 and sure >= 10.0,
            sure,
            maybe,
            sharp,
            float(ahead[near[0]]) if len(near) else 999.0,
            high,
            at,
        )
        if best is None or got[:2] > best[:2]:
            best = got
    if best is None:
        return {"skyline_wide": 0.0, "bend": 0.0, "bend_ahead": 999.0, "skyline_high": 0.0}, {"shops": len(fronts)}
    _, sure, maybe, bend, ahead, high, at = best
    return settled(
        {"skyline_wide": sure, "bend": bend, "bend_ahead": ahead, "skyline_high": high},
        {
            "place": at.round(1).tolist(),
            "down_the_street": street.down(at),
            "places_with_skyline": sum(r[1] >= 10.0 for r in rows),
            "if_trees_allow": maybe,
            "shops": len(fronts),
        },
        TREES_DISAGREE if sure < 10.0 <= maybe else None,
    )


# ---------------------------------------------------------------- the stadium
@functools.lru_cache(maxsize=None)
def stands(world):
    """The stadium's stands and hoops: (their outline in plan, the height of the stands' top, all their triangles)."""
    import shapely

    tris = world.payload_part("pitch")[0]
    layout = _pitch_layout(world)
    mid = tris.mean(axis=1)
    ground = world.page_ground()(mid[:, 0], mid[:, 2])[0]
    u = np.abs((mid[:, [0, 2]] - layout[0]) @ layout[1])
    v = np.abs((mid[:, [0, 2]] - layout[0]) @ np.array([-layout[1][1], layout[1][0]]))
    ring = (u / layout[2]) ** 2 + (v / layout[3]) ** 2
    near = ring <= 1.35
    outline = shapely.MultiPoint(tris[near].reshape(-1, 3)[:, [0, 2]]).convex_hull
    high = mid[:, 1] - ground
    seats = near & (ring >= 0.7)
    return outline, float(np.percentile(mid[seats][:, 1], 99.5)), tris[near & (high > 0.3)]


def _pitch_layout(world):
    """(the pitch's middle, the way it runs, its stands' half-length and half-width) from its playing surface."""
    f = G._local(world)
    own = f["surface"] == 6
    pts = np.column_stack([f["E"][own], f["N"][own]])
    mid = pts.mean(axis=0)
    axis = np.linalg.svd(pts - mid, full_matrices=False)[2][0]
    rel = pts - mid
    return (
        mid,
        axis,
        float(np.abs(rel @ axis).max()) + 10.0,
        float(np.abs(rel @ np.array([-axis[1], axis[0]])).max()) + 10.0,
    )


def stadium_from_drive(world):
    import shapely

    outline, top, _ = stands(world)
    way, _ = G.street_way(world, G.gates(world, -5.0), G.steps_foot(world))
    pts = G.resampled(way.line, 2.0)
    mid, axis, half_u, half_v = _pitch_layout(world)
    across = np.array([-axis[1], axis[0]])
    turn = np.radians(np.arange(0.0, 360.0, 15.0))
    air = mid + 0.92 * (np.cos(turn)[:, None] * half_u * axis + np.sin(turn)[:, None] * half_v * across)
    who = np.concatenate([at_height(air, top + 5.0 + d) for d in (-0.4, 0.4)])
    eyes = on_ground(world, pts, EYE_M)
    states = T.states(*T.every(world, eyes, who)).reshape(len(eyes), 2, len(air)).min(axis=1)
    sure, maybe = (states == CLEAR).sum(axis=1), (states >= UNSURE).sum(axis=1)
    off = shapely.distance(outline, shapely.points(pts))
    nearest = float(off.min())
    return settled(
        {"passes_at": nearest, "walk_in_view": 2.0 * float((sure >= 2).sum()), "players_in_view": int(sure.max())},
        {
            "drive": G.length(way.line),
            "nearest_at": pts[int(np.argmin(off))].round(1).tolist(),
            "in_view_from": [float(off[sure >= 2].min()), float(off[sure >= 2].max())] if (sure >= 2).any() else None,
            "if_trees_allow": 2.0 * float((maybe >= 2).sum()),
        },
        "the drive passes within the register's 250 m of the stands, but not as near as the owner accepted"
        if limit("stadium-from-drive-v1", "passes_at") < nearest <= 250.0
        else None,
        TREES_DISAGREE if not (sure >= 2).any() and (maybe >= 2).any() else None,
    )


def stadium_under_edge_trees(world):
    from scipy.spatial import cKDTree

    f, (_, deep) = G._local(world), G.forest(world)
    hut = G.hut_front(world)
    inside = (
        (deep > 0.0)
        & (deep <= 5.0)
        & (np.hypot(f["E"] - hut[0], f["N"] - hut[1]) <= 250.0)
        & ~f["blocked"]
        & (f["water"] <= 0.0)
    )
    pts = np.column_stack([f["E"][inside], f["N"][inside]])
    trees = G.standing_trees(world, pts.min(axis=0) - 8.0, pts.max(axis=0) + 8.0)
    by = cKDTree(trees.at)
    ok = np.array(
        [
            any(math.dist(p, trees.at[k]) <= trees.crown[k] for k in near)
            and all(math.dist(p, trees.at[k]) > trees.trunk[k] + 0.3 for k in near)
            for p, near in zip(pts, by.query_ball_point(pts, 6.0))
        ]
    )
    pts = pts[ok]
    at, face = spread_over(stands(world)[2], 60)
    lo, hi = in_view(world, on_ground(world, pts, EYE_M), at, face, "pitch")
    k = int(np.argmax(lo))
    high = in_view(world, on_ground(world, pts, RIDER_M), at, face, "pitch")
    hoops = np.array([p.at + [0.0, p.height / 2 + 0.05, 0.0] for p in P.PARTS["grounds/hoops/goals"].find(world)])
    tops = [T.every(world, on_ground(world, pts, up), hoops)[0] >= 0.5 for up in (EYE_M, RIDER_M)]
    return settled(
        {
            "stadium_in_view": float(lo[k]),
            "if_trees_allow": float(hi.max()),
            "from_3_m_up": float(high[0].max()),
            "hoops_in_view": int(tops[0].sum(axis=1).max()),
            "from_hut": math.dist(pts[k], hut),
            "places": len(pts),
        },
        {
            "place": pts[k].round(1).tolist(),
            "places_with_a_tenth": int((lo >= 10.0).sum()),
            "places_with_a_hoop": int(tops[0].any(axis=1).sum()),
            "hoops_from_3_m_up": int(tops[1].sum(axis=1).max()),
        },
        "only part of the stadium shows, or only to someone as tall as Hagrid: whether that is enough is the owner's to say"
        if lo[k] < 50.0 and (lo[k] >= 10.0 or high[0].max() >= 10.0)
        else TREES_DISAGREE
        if lo[k] < 10.0 and hi.max() >= 50.0
        else None,
    )


# ---------------------------------------------------------------- the hut
def patch_detour(world):
    import materials

    f = G._local(world)
    beds = G._patch(f, np)
    steps, hut = walks(world, "steps"), walks(world, "hut")
    both = np.where(beds | _beside(beds), steps + hut, np.inf)
    direct = float(hut[G.nearest_texel(f, np.isfinite(hut), G.steps_foot(world))[0]][0])
    by = np.column_stack([f["E"][beds], f["N"][beds]])
    tris, attr, _ = world.payload_part("grounds-walls")
    stone = tris[np.all(attr == materials.code("grounds-rubble"), axis=1)]
    mid = stone.mean(axis=1)[:, [0, 2]]
    from scipy.spatial import cKDTree

    stone = stone[cKDTree(by).query(mid)[0] <= 6.0]
    pts = stone.reshape(-1, 3)
    cell, back = np.unique(np.floor(pts[:, [0, 2]]), axis=0, return_inverse=True)
    top = np.full(len(cell), -np.inf)
    np.maximum.at(top, back.ravel(), pts[:, 1])
    ring = np.array([flat(b) for b in range(0, 360, 45)]) * 1.5
    page = world.page_ground()
    about = np.stack([page(cell[:, 0] + 0.5 + d[0], cell[:, 1] + 0.5 + d[1])[0] for d in ring], axis=1)
    high = top - np.median(about, axis=1)
    high = high[high > 0.3]
    windows = P.PARTS["grounds/hut-front/windows"].find(world)
    places = np.concatenate([by[thinned(by, 6.0)], *[c[None] + 0.5 + ring[::2] for c in cell[thinned(cell, 6.0)]]])
    places = places[page(places[:, 0], places[:, 1])[1] <= 0.0]
    eyes, best = on_ground(world, places, EYE_M), (0.0, 0.0, 999.0)
    for p in windows:
        ahead = (places - p.plan) @ p.out > 0.0
        if ahead.any():
            lo, hi = (100.0 * s.mean(axis=1) for s in T.every(world, eyes[ahead], face_grid(p, 4, 5)))
            k = int(np.argmax(lo))
            best = max(best, (float(lo[k]), float(hi.max()), math.dist(places[ahead][k], p.plan)))
    return settled(
        {
            "extra_walk": float(both.min()) - direct,
            "wall_high": float(np.median(high)) if len(high) else 0.0,
            "window_in_view": best[0],
            "from_window": best[2],
        },
        {
            "direct": direct,
            "wall_places": len(high),
            "wall_low_and_high": np.percentile(high, [5, 95]).round(2).tolist() if len(high) else None,
            "places": len(places),
        },
        TREES_DISAGREE if best[0] < 50.0 <= best[1] else None,
    )


def _beside(mask):
    from scipy import ndimage as ndi

    return ndi.binary_dilation(mask, np.ones((3, 3), bool))


def outside_lake_view(world):
    import shapely

    f = G._local(world)
    tris = world.payload_part("hut")[0]
    outline = shapely.MultiPoint(tris.reshape(-1, 3)[:, [0, 2]]).convex_hull
    hut = np.array(outline.centroid.coords[0])
    shore = banks(world)[0]
    shore = shore[apart(hut, shore) <= 400.0]
    shore = shore[thinned(shore, 5.0)]
    e, n = np.meshgrid(np.arange(-12.0, 12.5, 1.5), np.arange(-12.0, 12.5, 1.5))
    pts = hut + np.column_stack([e.ravel(), n.ravel()])
    off = shapely.distance(outline, shapely.points(pts))
    pts = pts[(off > 0.3) & (off <= 3.0) & (f["water"][G.texels(f, pts)] <= 0.0)]
    feet = on_ground(world, shore)
    outside = people(world, on_ground(world, pts, EYE_M), feet)
    bare = walls_between(
        world,
        np.concatenate([on_ground(world, pts, EYE_M), eyes_of(P.PARTS["grounds/hut-front/windows"].find(world))[0]]),
        feet + [0.0, CHEST_UP_M[0], 0.0],
        through=("hut",),
    )
    windows = [p for p in P.PARTS["grounds/hut-front/windows"].find(world)] + _other_windows(world)
    eyes, look, _ = eyes_of(windows)
    inside = people(world, eyes, feet, facing=look)
    share = lambda s, least: 100.0 * float((s >= least).mean(axis=1).max(initial=0.0))  # noqa: E731
    out, win = share(outside, CLEAR), share(inside, CLEAR)
    could = share(outside, UNSURE) - win
    return settled(
        {"gain": out - win, "outside": out, "window": win},
        {
            "if_there_were_no_trees": 100.0 * float((bare != BLOCKED).mean(axis=1).max()),
            "shore_places": len(shore),
            "outside_places": len(pts),
            "windows": len(windows),
            "outside_if_trees_allow": share(outside, UNSURE),
            "nearest_shore": float(apart(hut, shore).min()) if len(shore) else None,
        },
        TREES_DISAGREE if out - win < 10.0 <= could else None,
    )


def _other_windows(world):
    """The hut's windows that are not in its front."""
    import mesh_grounds

    front = P.PARTS["grounds/hut-front/windows"].find(world)
    every = [p for p in P.pieces(world, "hut", (mesh_grounds.GLASS,), True) if p.width > 0.2 and p.height > 0.2]
    return [p for p in every if min(math.dist(p.at, q.at) for q in front) > 0.3 and np.linalg.norm(p.out) > 0.5]


# ---------------------------------------------------------------- screened places by the Forest
OBSERVER_M, OBSERVER_TO_M, FAN_DEG = 40.0, 160.0, np.arange(-90.0, 91.0, 10.0)


@functools.lru_cache(maxsize=None)
def margin(world, step=7.0, deep_m=20.0):
    """Places to stand inside the Forest's edge, clear of every trunk: (in plan, the way out of the Forest from each)."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    f, (_, deep) = G._local(world), G.forest(world)
    own = (deep > 0.0) & (deep <= deep_m) & ~f["blocked"] & (f["water"] <= 0.0)
    out_e = ndi.gaussian_filter(np.minimum(deep, 40.0), 4.0)
    gi, gj = np.gradient(out_e)
    ground = f["grid"].to_world(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    i_way, j_way = (np.array([ground[0][k] - ground[0][0], ground[1][k] - ground[1][0]]) for k in (1, 2))
    way = -(gi[own][:, None] * i_way + gj[own][:, None] * j_way)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    pts = np.column_stack([f["E"][own], f["N"][own]])
    keep = thinned(pts, step)
    pts, way = pts[keep], way[keep]
    trees = G.standing_trees(world, pts.min(axis=0) - 8.0, pts.max(axis=0) + 8.0)
    d, k = cKDTree(trees.at).query(pts)
    ok = d > trees.trunk[k] + 0.35
    return pts[ok], way[ok]


def bearings_closed(world, foot, way):
    """The percent of the bearings out of the Forest on which someone on the nearest open ground at least OBSERVER_M off
    does not see the upper body of someone standing at a place; None where under half of them come to open ground at all."""
    f = G._local(world)
    out = np.arange(OBSERVER_M, OBSERVER_TO_M, 5.0)
    at = foot + out[None, :, None] * np.array([flat(bearing(way) + b) for b in FAN_DEG])[:, None]
    ij = G.texels(f, at)
    open_ = G.open_ground(f)[ij] & ~G.forest(world)[0][ij]
    some = open_.any(axis=1)
    if some.mean() < 0.5:
        return None
    from_ = at[some, np.argmax(open_[some], axis=1)]
    who = body(on_ground(world, foot)[0], CHEST_UP_M)
    shown = T.every(world, on_ground(world, from_, EYE_M), who)[1].mean(axis=1)
    return 100.0 * float((shown < 0.5).mean())


def near_side(crown, middle, eye):
    own = ((crown - middle)[:, [0, 2]] * (eye - middle)[[0, 2]]).sum(axis=1) >= 0.0
    return crown[own]


def shown_of(world, foot, pts, **kw):
    """The (least, most) percent of some places in view from someone standing at a place; if a sixth of them show that it is
    well short of half, only those are asked for."""
    eye = on_ground(world, foot, EYE_M)[0]
    for some in (pts[::6], pts):
        lo, hi = (100.0 * float(s.mean()) for s in T.open_share(world, eye, some, **kw))
        if lo < 25.0:
            break
    return lo, hi


@functools.lru_cache(maxsize=None)
def _willow_points(world):
    return willow_crown(world, 2.5)


@functools.lru_cache(maxsize=None)
def willow_shown(world, at):
    """The (least, most) percent of the near side of the Willow's crown in view from someone standing at a place."""
    crown, middle = _willow_points(world)
    foot = np.array(at)
    return shown_of(world, foot, near_side(crown, middle, np.array([foot[0], 0.0, foot[1]])), through=("willow",))


def screened(world, places, ways, views, least=50.0, closed=75.0):
    """The places from which each of some views shows at least half, and how screened each is: (how many are both, the best
    one's details, how many have the views, the most of each view from any place that has the ones before it). `views` is
    [(name, function of a place giving (least, most) percent)]."""
    good, best, seen, most = [], None, 0, [0.0] * len(views)
    for foot, way in zip(places, ways):
        got = []
        for _, view in views:
            lo, _ = view(foot)
            most[len(got)] = max(most[len(got)], lo)
            got.append(lo)
            if lo < least:
                break
        if len(got) < len(views) or min(got) < least:
            continue
        seen += 1
        shut = bearings_closed(world, foot, way)
        if shut is None:
            continue
        if best is None or (shut, min(got)) > (best[0], min(best[1])):
            best = (shut, got, foot)
        if shut >= closed:
            good.append(foot)
    return good, best, seen, most


def screened_views(world, middle, reach, views, marks, *more, **kw):
    """screened() over the Forest's margin within `reach` of a place. `marks` are places on the first view: where the ground
    or a building hides most of them (`kw` as canon_sight.sight has it), the rest is not asked for."""
    pts, way = margin(world)
    near = np.zeros(len(pts), bool)
    for m, r in ((middle, reach), *more):
        near |= apart(m, pts) <= r
    tried = int(near.sum())
    over = walls_between(world, on_ground(world, pts[near], EYE_M), marks, **kw) != BLOCKED
    near[near] = over.mean(axis=1) >= 0.3
    good, best, seen, most = screened(world, pts[near], way[near], views)
    details = {
        "places_tried": tried,
        "places_with_the_view": seen,
        "most_in_view": dict(zip([n for n, _ in views], np.round(most, 1).tolist())),
        "place": None if best is None else best[2].round(1).tolist(),
    }
    return good, best or (0.0, [0.0] * len(views), None), details


def _willow_at(world):
    return np.array(world.data()["meta"]["extras"]["willow"][:2], float)


def screened_willow_view(world):
    willow = _willow_at(world)
    good, best, details = screened_views(
        world,
        willow,
        300.0,
        [("willow", lambda p: willow_shown(world, tuple(p)))],
        _willow_points(world)[0][::20],
        (G.hut_front(world), 300.0),
        through=("willow",),
    )
    return settled(
        {
            "places": len(good),
            "bearings_closed": best[0],
            "willow_in_view": best[1][0],
            "from_willow": 999.0 if best[2] is None else math.dist(best[2], willow),
        },
        details,
        f"{details['places_with_the_view']} places among the edge's trees see the Willow, but none is as well hidden as the owner accepted"
        if 0.0 < best[0] < limit("screened-willow-view-v1", "bearings_closed")
        else None,
    )


def hole_mouth(world, step=0.12):
    """Places over the mouth of the hole at the Willow's roots, as the build cuts it, that show from straight ahead of it;
    and the tree's own wood in front of them."""
    import materials
    import mesh_willow as W

    willow, out = _willow_at(world), gap_out(world)
    side = np.array([out[1], -out[0]])
    rim = willow + W.MOUTH_RIM_M * out
    middle = G.ground_at(world, rim) + W.MOUTH_M
    tris, attr, _ = world.payload_part("willow")
    rest = S.Solid(tris[~np.all(attr == materials.code("willow-root-hole"), axis=1)], 1.0)
    o, up = (
        v.ravel()
        for v in np.meshgrid(
            np.arange(-W.MOUTH_W / 2, W.MOUTH_W / 2 + 0.01, step), np.arange(-W.MOUTH_H / 2, W.MOUTH_H / 2 + 0.01, step)
        )
    )
    own = (2 * o / W.MOUTH_W) ** 2 + (2 * up / W.MOUTH_H) ** 2 <= 1.0
    pts = at_height(rim + o[own, None] * side, middle + up[own])
    ahead = at_height(willow + 8.0 * out, G.ground_at(world, willow + 8.0 * out) + EYE_M)[0]
    shows = ~T.crossed(rest, np.tile(ahead, (len(pts), 1)), pts) & (
        pts[:, 1] > world.page_ground()(pts[:, 0], pts[:, 2])[0]
    )
    return pts[shows], rest


def willow_gap_screened(world):
    willow, out = _willow_at(world), gap_out(world)
    spots, rest = hole_mouth(world)

    def view(foot):
        if (foot - willow) @ out < 0.0:
            return 0.0, 0.0
        return shown_of(world, foot, spots, through=("willow",), extra=(rest,))

    good, best, details = screened_views(world, willow, 300.0, [("hole", view)], spots[::4], through=("willow",))
    return (
        {
            "places": len(good),
            "bearings_closed": best[0],
            "hole_in_view": best[1][0],
            "from_willow": 999.0 if best[2] is None else math.dist(best[2], willow),
        },
        {**details, "hole_faces": bearing(out), "mouth_places": len(spots)},
    )


def hideout_steps_willow(world):
    door = main_door(world)
    treads = [
        np.array(
            [
                [x, t.at[1] + 0.02, z]
                for x in np.linspace(t.lo[0], t.hi[0], 6)[1:-1]
                for z in np.linspace(t.lo[2], t.hi[2], 6)[1:-1]
            ]
        )
        for t in P.treads(world)
    ]
    pts = np.concatenate(treads)
    side = np.abs((pts[:, [0, 2]] - door.plan) @ np.array([door.out[1], -door.out[0]]))
    pts = pts[side <= door.width / 2 + 1.0]

    good, best, details = screened_views(
        world,
        door.plan,
        600.0,
        [("steps", lambda p: shown_of(world, p, pts)), ("willow", lambda p: willow_shown(world, tuple(p)))],
        pts[::12],
    )
    return (
        {"places": len(good), "bearings_closed": best[0], "steps_in_view": best[1][0], "willow_in_view": best[1][1]},
        details,
    )


PROCEDURES = {
    "lawn-top-lake-middle-v1": lawn_top_lake_middle,
    "ship-topsail-v1": ship_topsail,
    "beard-evening-sun-v1": beard_evening_sun,
    "castle-silhouette-air-v1": castle_silhouette_air,
    "dormitory-beech-v1": dormitory_beech,
    "inn-from-high-street-v1": inn_from_high_street,
    "street-skyline-v1": street_skyline,
    "stadium-from-drive-v1": stadium_from_drive,
    "stadium-under-edge-trees-v1": stadium_under_edge_trees,
    "patch-detour-v1": patch_detour,
    "outside-lake-view-v1": outside_lake_view,
    "screened-willow-view-v1": screened_willow_view,
    "willow-gap-screened-v1": willow_gap_screened,
    "hideout-steps-willow-v1": hideout_steps_willow,
}
