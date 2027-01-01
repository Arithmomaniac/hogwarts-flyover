"""Canon measurements of what can be seen from the castle's windows and towers, the hut, the gates and the village, and of
the sun through doors and windows. Their conditions are in canon_part_policies.py, the parts' names in canon_parts.py, and
what CLEAR, UNSURE and BLOCKED mean in canon_sight.py. Each returns (observed values, details) for the decoded world."""

import functools
import math

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools.canon_sight import BLOCKED, CLEAR, UNSURE

UPPER_SILL_M = 5.0  # an upper window's sill is at least this high above the ground outside
CHEST_UP_M = np.array([1.15, 1.35, 1.55, 1.70])  # someone 1.75 m tall, from the chest up
HAGRID_UP_M = np.array([2.3, 2.7, 3.1, 3.4])  # ...and someone 3.5 m tall
EYE_M = 1.6
BST_H = 1.0
LOW_SUN_DEG = 5.0


# ---------------------------------------------------------------- shared
def at_height(xz, y):
    xz = np.atleast_2d(np.asarray(xz, float))
    return np.column_stack([xz[:, 0], np.broadcast_to(y, len(xz)), xz[:, 1]])


def on_ground(world, xz, up=0.0):
    xz = np.atleast_2d(np.asarray(xz, float))
    return at_height(xz, world.page_ground()(xz[:, 0], xz[:, 1])[0] + up)


def body(foot, heights):
    """A person's points above where they stand: (heights, 3)."""
    return np.asarray(foot, float) + np.outer(heights, [0.0, 1.0, 0.0])


def whole(states):
    """Of the points of one thing (last axis), CLEAR if all are, BLOCKED if any is, else UNSURE."""
    return np.min(states, axis=-1)


def percent(states, at_least=CLEAR):
    return 100.0 * np.mean(np.asarray(states) >= at_least, axis=-1)


def bearing(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360.0


def flat(azimuth):
    return np.array([math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))])


def settled(observed, extra, *reasons):
    reasons = [r for r in reasons if r]
    return observed, {**extra, **({"inconclusive": "; ".join(reasons)} if reasons else {})}


def hidden_by_trees(clear, possible, need):
    """The reason a share settles nothing: too little is certainly clear, and enough might be if trees' rounds let it by."""
    return "trees may hide it: only a picture of the page can tell" if clear < need <= possible else None


def face_grid(piece, across=3, up=5, off=0.1, inset=0.1):
    """Points over a door or window's face, `off` metres out from it."""
    side = np.array([piece.out[1], 0.0, -piece.out[0]])
    return np.array(
        [
            piece.at
            + np.array([piece.out[0], 0.0, piece.out[1]]) * off
            + u * (piece.width / 2 - inset) * side
            + v * (piece.height / 2 - inset) * np.array([0.0, 1.0, 0.0])
            for v in np.linspace(-1, 1, up)
            for u in np.linspace(-1, 1, across)
        ]
    )


def eyes_of(windows, across=3, up=3):
    """(every place on the windows' glass, the way each looks, which window it is on)."""
    each = [S.glass_eyes(p, across, up) for p in windows]
    n = [len(e) for e in each]
    return np.concatenate(each), np.repeat([p.out for p in windows], n, axis=0), np.repeat(np.arange(len(windows)), n)


def facing(windows, at, least=0.3):
    """The windows that look towards a place in plan."""
    way = np.asarray(at, float) - np.array([p.plan for p in windows])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return [p for p, c in zip(windows, (way * np.array([p.out for p in windows])).sum(axis=1)) if c > least]


def spread(some, n):
    """At most n of a list, evenly from first to last."""
    return some if len(some) <= n else [some[int(k)] for k in np.linspace(0, len(some) - 1, n)]


@functools.lru_cache(maxsize=None)
def upper(world):
    """The castle's upper windows, those nearest its corners first to last by bearing, so that a spread of them is all round."""
    some = P.panes(world)
    high = [p for p, g in zip(some, P.ground_below(world, some)) if p.sill - g >= UPPER_SILL_M]
    return sorted(high, key=lambda p: (round(bearing(p.plan - G.castle_centre(world)) / 5.0), p.sill, p.plan[0]))


@functools.lru_cache(maxsize=None)
def hut_door(world, back=False):
    front = world.hut_frame(*world.payload_part("hut"))[3] * (-1.0 if back else 1.0)
    at = world.hut_frame(*world.payload_part("hut"))[0]
    return max((p for p in P.hut_doors(world) if p.out @ front > 0.95), key=lambda p: (p.plan - at) @ front)


def tower_eyes(world, name, off, up, step=5.0):
    """Eyes round a tower's parapet: `off` metres out from its edge (negative: in from it), at the height `up`."""
    d = P.deck(world, name)
    turn = np.arange(0.0, 360.0, step)
    return at_height(d.at + (d.radius + off) * np.array([flat(t) for t in turn]), up(d))


def main_door(world):
    return P.main_doors(world)[0]


def along_face(piece):
    return np.array([piece.out[1], -piece.out[0]])


# ---------------------------------------------------------------- Gryffindor Tower
def _gryffindor(world):
    return P.in_tower(world, "gryffindor-tower")


def dormitory_hut_door(world):
    windows = _gryffindor(world)
    eyes, look, which = eyes_of(windows)
    states = S.between(world, eyes, face_grid(hut_door(world)), look)
    clear, possible = percent(states), percent(states, UNSURE)
    stopped = sum((states[which == k] == BLOCKED).all() for k in range(len(windows)))
    return settled(
        {
            "doorway_in_view": float(clear.max()),
            "doorway_if_trees_allow": float(possible.max()),
            "windows_stopped": int(stopped),
        },
        {"windows_tried": len(windows), "door": hut_door(world).at.tolist()},
        hidden_by_trees(clear.max(), possible.max(), 50.0),
    )


def forest_edge(world):
    """The open ground along the Forest's edge near the hut: (n, 2) points within 20 m of its nearest to the hut, and how
    far that lies from the hut's outline."""
    import shapely
    from scipy import ndimage as ndi

    f = G._local(world)
    wood = G.forest(world)[0]
    edge = ndi.binary_dilation(wood, np.ones((3, 3), bool)) & ~wood & ~f["blocked"] & (f["water"] <= 0.0)
    pts = np.column_stack([f["E"][edge], f["N"][edge]])
    hut = shapely.MultiPoint(world.payload_part("hut")[0].reshape(-1, 3)[:, [0, 2]]).convex_hull
    far = shapely.distance(hut, shapely.points(pts))
    k = int(np.argmin(far))
    return pts[np.hypot(*(pts - pts[k]).T) <= 20.0], float(far[k])


def dormitory_forest_edge(world):
    from scipy.spatial import cKDTree

    edge, off = forest_edge(world)
    f = G._local(world)
    about = S.trees_about(world, edge)
    lo, hi = edge.min(axis=0) - 15.0, edge.max(axis=0) + 15.0
    near = (
        (f["E"] > lo[0])
        & (f["E"] < hi[0])
        & (f["N"] > lo[1])
        & (f["N"] < hi[1])
        & ~f["blocked"]
        & (f["water"] <= 0.0)
        & ~G.forest(world)[0]
    )
    open_ = np.column_stack([f["E"][near], f["N"][near]])
    clear_of = (
        np.hypot(open_[:, None, 0] - about.at[None, :, 0], open_[:, None, 1] - about.at[None, :, 1]) - about.radius
    ).min(axis=1)
    open_ = open_[clear_of >= 1.0]  # a metre out from every tree
    stand = np.unique(open_[cKDTree(open_).query(edge)[1]], axis=0)
    windows = _gryffindor(world)
    eyes, look, _ = eyes_of(windows)
    targets = np.concatenate([body(p, HAGRID_UP_M) for p in on_ground(world, stand)])
    seen = whole(S.between(world, eyes, targets, look).reshape(len(eyes), len(stand), -1))
    clear, possible = percent(seen), percent(seen, UNSURE)
    return settled(
        {"edge_in_view": float(clear.max()), "edge_if_trees_allow": float(possible.max()), "edge_from_hut": off},
        {"places": np.round(stand, 1).tolist()},
        hidden_by_trees(clear.max(), possible.max(), 100.0 / 3),
    )


def willow_crown(world, cell=1.5):
    """Points over the Willow's leaves and limbs above its lowest third, one for each cube of space; and its middle."""
    tris, attr, _ = world.payload_part("willow")
    mid = tris.mean(axis=1)
    base = float(mid[:, 1].min())
    crown = mid[mid[:, 1] > base + (float(mid[:, 1].max()) - base) / 3]
    _, first = np.unique(np.floor(crown / cell).astype(int), axis=0, return_index=True)
    return crown[first], crown.mean(axis=0)


def dormitory_willow(world):
    crown, middle = willow_crown(world)
    windows = facing(_gryffindor(world), middle[[0, 2]], 0.05)
    eyes, look, which = eyes_of(windows, 2, 2)
    states = S.between(world, eyes, crown, look, through=("willow",))
    near = ((crown - middle)[None, :, [0, 2]] * (eyes[:, None] - middle)[..., [0, 2]]).sum(axis=2) >= 0.0
    share = lambda least: np.array([100.0 * np.mean(s[n] >= least) for s, n in zip(states, near)])  # noqa: E731
    clear, possible = share(CLEAR), share(UNSURE)
    k = int(np.argmax(clear))
    return settled(
        {"crown_in_view": float(clear.max()), "crown_if_trees_allow": float(possible.max())},
        {"best_window": windows[which[k]].at.round(2).tolist(), "crown_points": len(crown)},
        hidden_by_trees(clear.max(), possible.max(), 50.0),
    )


BED_EYE_M, BED_SILL_M, BED_OFF_M = 0.55, 1.2, 5.5


def dormitory_bed_sky(world):
    shares, maybe = [], []
    for p in P.turret_windows(world):
        eyes = S.glass_eyes(p, 3, 5, 0.05)
        up = np.degrees(np.arctan2(BED_SILL_M + eyes[:, 1] - p.sill - BED_EYE_M, BED_OFF_M))
        states = S.to_sky(world, eyes, bearing(p.out), up)
        shares.append(float(percent(states)))
        maybe.append(float(percent(states, UNSURE)))
    best = max(shares)
    why = "only some of the glass shows clear sky" if best < 50.0 and max(maybe) > 0.0 else None
    return settled(
        {"sky_through_glass": best, "windows": sum(s >= 50.0 for s in shares)},
        {"by_window": np.round(shares).tolist()},
        why,
    )


# ---------------------------------------------------------------- the sun
def sun_over_hills(world, eye, date, first, last, step_min=1):
    """[(time, bearing, height of the sun's middle, its height above the bare hills there)] while any of it shows, from an eye."""
    out = []
    for when, az, up in S.day(world, date, first, last, step_min):
        if up > -1.0:
            over = up - S.horizon(world, eye, az).angle
            if over > -S.SUN_HALF_DEG:
                out.append((when, az, up, over))
    return out


def office(world):
    return P.top_storeys(P.in_tower(world, "heads-tower"), 2)


def _seen_low(world, windows, sky, limb):
    """For each moment of a sky, which windows certainly see the sun (its middle, raised by `limb`), and which may."""
    eyes, look, which = eyes_of(windows)
    out = []
    for _, az, up, over in sky:
        ahead = look @ flat(az) > 0.05
        state = np.full(len(eyes), BLOCKED)
        if ahead.any():
            state[ahead] = S.to_sky(world, eyes[ahead], az, up + limb)
        out.append((set(which[state == CLEAR].tolist()), set(which[state >= UNSURE].tolist())))
    return out


def office_sunset(world):
    windows = office(world)
    eye = np.mean([p.at for p in windows], axis=0)
    sky = [s for s in sun_over_hills(world, eye, (1997, 6, 3), 17.0, 23.0, 2) if s[3] >= 0.0 and s[1] > 180.0]
    seen = _seen_low(world, windows, sky, 0.0)
    clear = [k for k, (sure, _) in enumerate(seen) if sure]
    maybe = [k for k, (_, some) in enumerate(seen) if some]
    k = min(clear or maybe or range(len(sky)), key=lambda k: sky[k][3])
    observed = {"sun_above_hills": sky[k][3] if clear else 90.0, "windows": len(seen[k][0]), "sun_bearing": sky[k][1]}
    unsure = maybe and min(sky[k][3] for k in maybe) <= LOW_SUN_DEG
    return settled(
        observed,
        {"at": sky[k][0].isoformat(), "windows_tried": len(windows), "hills": S.horizon(world, eye, sky[k][1])._asdict()},
        "trees may hide it: only a picture of the page can tell"
        if observed["sun_above_hills"] > LOW_SUN_DEG and unsure
        else None,
    )


def office_sunrise_ridge(world):
    windows = office(world)
    eye = np.mean([p.at for p in windows], axis=0)
    sky = [s for s in sun_over_hills(world, eye, (1996, 6, 18), 2.0, 8.0) if s[1] < 180.0 and s[3] < 10.0]
    start = (
        sky[0][0].hour * 60 + sky[0][0].minute
    ) / 60.0  # its edge clears the ridge in about five minutes: every six seconds
    sky = [s for s in sun_over_hills(world, eye, (1996, 6, 18), start - 0.05, start + 0.1, 0.1) if s[1] < 180.0] + sky[6:]
    seen = _seen_low(world, windows, sky, 0.9 * S.SUN_HALF_DEG)
    clear = [k for k, (sure, _) in enumerate(seen) if sure]
    maybe = [k for k, (_, some) in enumerate(seen) if some]
    k = min(clear or maybe or range(len(sky)), key=lambda k: sky[k][3])
    ridge = S.horizon(world, eye, sky[k][1])
    base = G.ground_at(world, P.deck(world, "west-tower").at)
    observed = {
        "sun_above_ridge": sky[k][3] if clear else 90.0,
        "ridge_above_castle": ridge.height - base,
        "sun_bearing": sky[k][1],
        "windows": len(seen[k][0]),
    }
    unsure = maybe and min(sky[k][3] for k in maybe) <= 0.0
    return settled(
        observed,
        {"at": sky[k][0].isoformat(), "ridge": ridge._asdict(), "windows_tried": len(windows)},
        "trees may hide it: only a picture of the page can tell"
        if observed["sun_above_ridge"] > 0.0 and unsure
        else None,
    )


FACE_UP_M = (1.4, 1.6, 1.8)


def hall_early_sun(world, wait_min=60, off_wall=1.0):
    """The first minute in which the sun's middle lights a face in the Hall through one of its windows."""
    hall, windows = P.mass(world, "great-hall"), P.in_wing(world, "great-hall")
    floor = main_door(world).sill
    middle = np.mean([p.plan for p in windows], axis=0)
    sky = sun_over_hills(world, np.array([middle[0], floor + EYE_M, middle[1]]), (1998, 5, 2), 3.0, 11.0)
    first = sky[0][0]
    for when, az, up, _ in sky:
        d = flat(az)
        for p in windows:
            if p.out @ d < 0.05 or up <= 0.0:
                continue
            glass = S.glass_eyes(p, 5, 9, 0.1)
            for face in FACE_UP_M:
                run = (glass[:, 1] - floor - face) / math.tan(math.radians(up))
                way = glass[:, None, [0, 2]] - np.linspace(0.0, 1.0, 12)[None, :, None] * run[:, None, None] * d
                off = hall.off(way.reshape(-1, 2)).reshape(way.shape[:2])
                inside = (run > 0) & (off[:, 1:] < 0.0).all(axis=1) & (off[:, -1] <= -off_wall)
                if inside.any() and (S.to_sky(world, glass[inside], az, up) == CLEAR).any():
                    late = (when - first).total_seconds() / 60.0
                    return settled(
                        {
                            "minutes_after_first_sun": late,
                            "sun_height_then": up,
                            "sun_bearing_then": az,
                            "sill_above_floor": p.sill - floor,
                        },
                        {
                            "first_sun": first.isoformat(),
                            "at": when.isoformat(),
                            "window": p.at.round(2).tolist(),
                            "faces": np.round((way[:, -1])[inside][:3], 1).tolist(),
                        },
                        f'the first light on a face comes {late:.0f} minutes after the sun: "soon" is the owner\'s to say'
                        if 13.0 < late <= wait_min
                        else None,
                    )
    return {
        "minutes_after_first_sun": 999.0,
        "sun_height_then": 90.0,
        "sun_bearing_then": 180.0,
        "sill_above_floor": min(p.sill for p in windows) - floor,
    }, {"first_sun": first.isoformat()}


@functools.lru_cache(maxsize=None)
def castle_doors_open(world):
    """The castle without its main doors' leaves, their straps and the light between them."""
    import mesh_castle as C

    door = main_door(world)
    tris, attr, _ = world.payload_part("castle")
    rel = tris.mean(axis=1) - door.at
    leaf = np.any([np.all(attr == (4, a), axis=1) for a in (C.OAK, C.IRON, *C.GLASS_PANES)], axis=0)
    way = rel[:, [0, 2]] @ door.out
    return S.Solid(
        tris[
            ~(
                leaf
                & (np.abs(way) < 0.5)
                & (np.abs(rel[:, [0, 2]] @ along_face(door)) < door.width / 2 + 0.3)
                & (np.abs(rel[:, 1]) < door.height / 2 + 0.3)
            )
        ]
    )


def floor_inside(door, deep=(1.0, 2.0, 3.0)):
    """Places on the floor behind a door's threshold, across its width."""
    side = along_face(door)
    return at_height(
        [door.plan - d * door.out + u * (door.width / 2 - 0.3) * side for d in deep for u in np.linspace(-1, 1, 5)],
        door.sill + 0.05,
    )


def main_doors_evening_sun(world):
    door = main_door(world)
    eyes = floor_inside(door)
    sky = [s for s in sun_over_hills(world, door.at, (1997, 6, 3), 17.0, 23.0) if s[3] <= LOW_SUN_DEG and s[1] > 180.0]
    lit, maybe = [], 0
    for _, az, up, _ in sky:
        if door.out @ flat(az) > 0.05 and up > 0.0:
            states = S.to_sky(world, eyes, az, up, ("castle",), (castle_doors_open(world),))
            lit += [az] if (states == CLEAR).any() else []
            maybe += (states >= UNSURE).any()
    return settled(
        {
            "minutes": len(lit),
            "sun_bearing": float(np.median(lit)) if lit else sky[len(sky) // 2][1],
            "doors_face": bearing(door.out),
        },
        {"low_sun_minutes": len(sky), "bearings": [round(s[1], 1) for s in (sky[0], sky[-1])]},
        "trees may hide it: only a picture of the page can tell" if not lit and maybe else None,
    )


def inn_door(world):
    """The Hog's Head's front door."""
    mid, out = G.front(world, "hogs-head")
    return min((p for p in P.shop_doors(world, "hogs-head") if p.out @ out > 0.9), key=lambda p: math.dist(p.plan, mid))


def hogs_head_morning_sun(world):
    door = inn_door(world)
    ahead = np.array([door.out[0], 0.0, door.out[1]]) * 0.05
    eyes = np.array([door.at * [1, 0, 1] + [0.0, door.sill + up, 0.0] + ahead for up in (0.1, 1.0)])
    sky = sun_over_hills(world, door.at, (1995, 10, 5), 4.0, 12.0 - BST_H)
    lit, maybe = [], 0
    for when, az, up, _ in sky:
        if door.out @ flat(az) > 0.05 and up > 0.0:
            state = S.to_sky(world, eyes, az, up).min()
            lit += [when.hour + when.minute / 60.0 + BST_H] if state == CLEAR else []
            maybe += state >= UNSURE
    return settled(
        {"minutes": len(lit), "first": lit[0] if lit else 0.0, "door_faces": bearing(door.out)},
        {"sunrise": sky[0][0].isoformat(), "last": lit[-1] if lit else None},
        "trees may hide it: only a picture of the page can tell" if not lit and maybe else None,
    )


# ---------------------------------------------------------------- the castle's upper windows
def _boundary(world):
    """{bearing: how far out the boundary wall stands from the castle's middle}, where one does."""
    pts = world.payload_part("grounds-walls")[0].mean(axis=1)[:, [0, 2]] - G.castle_centre(world)
    far, turn = np.hypot(*pts.T), np.degrees(np.arctan2(*pts.T)) % 360.0
    return {
        b: float(far[own].max())
        for b in range(0, 360, 10)
        if (own := np.abs((turn - b + 180.0) % 360.0 - 180.0) < 2.0).any() and far[own].max() > 200.0
    }


def window_flyer(world):
    wall, centre = _boundary(world), G.castle_centre(world)
    seen, tried, bearings = set(), set(), 0
    for b, far in wall.items():
        targets = np.concatenate([on_ground(world, centre + share * far * flat(b), 40.0) for share in (0.65, 0.8, 0.95)])
        some = spread(facing(upper(world), targets[1, [0, 2]], 0.6), 12)
        if not some:
            continue
        eyes, look, which = eyes_of(some, 1, 1)
        good = (S.between(world, eyes, targets, look) == CLEAR).all(axis=1)
        tried |= {id(p) for p in some}
        seen |= {id(some[k]) for k in which[good]}
        bearings += bool(good.any())
    return {"windows": len(seen), "windows_tried": len(tried), "bearings": bearings}, {"wall_bearings": len(wall)}


def window_tree_below(world, most=60):
    import mesh_source as ms

    grid = ms.Grid(world.data()["meta"]["castle"])
    csd = ms.castle_class_sd(world.data()).min(axis=-1)
    box = np.array([p.plan for p in P.panes(world)])
    trees = G.standing_trees(world, box.min(axis=0) - 200.0, box.max(axis=0) + 200.0)
    far = np.hypot(*(trees.at[:, None] - box[None, ::7]).transpose(2, 0, 1)).min(axis=1)
    clear_of = ms.sample(csd, grid, *trees.at.T)
    own = np.flatnonzero((far >= 15.0) & (far <= 200.0) & (clear_of > 1.0))
    foot = world.page_ground()(*trees.at.T)[0]
    seen, tried, steepest, maybe = set(), set(), 0.0, False
    for t in spread(list(own[np.argsort(far[own])]), most):
        some = spread([p for p in facing(upper(world), trees.at[t], 0.5) if p.sill > foot[t] + 2.0], 10)
        for p in some:
            tried.add(id(p))
            way = (p.plan - trees.at[t]) / math.dist(p.plan, trees.at[t])
            crown = at_height(trees.at[t], foot[t] + 0.6 * trees.height[t])[0]
            side = crown + (p.at - crown) * (trees.crown[t] + 0.05) / math.dist(
                p.plan, trees.at[t]
            )  # where the look into the crown enters it
            beside = on_ground(world, trees.at[t] + (trees.crown[t] + 0.5) * way)[0]
            targets = np.concatenate([[side, beside + [0.0, 0.1, 0.0]], body(beside, CHEST_UP_M)])
            down = np.degrees(np.arctan2(p.at[1] - targets[:, 1], np.hypot(*(targets[:, [0, 2]] - p.plan).T)))
            if (down <= 0.0).any():
                continue
            state = S.between(world, p.at, targets, [p.out]).min()
            maybe |= state == UNSURE
            if state == CLEAR:
                seen.add(id(p))
                steepest = max(steepest, float(down[1]))
    return settled(
        {"windows": len(seen), "windows_tried": len(tried), "steepest": steepest},
        {"trees_near": len(own)},
        "trees may hide them: only a picture of the page can tell" if not seen and maybe else None,
    )


def rows_of_windows(windows, gap=6.0):
    """Windows in rows: on one wall and storey, each at most `gap` metres from the next."""
    walls = {}
    for p in windows:
        side = along_face(p)
        walls.setdefault((round(bearing(p.out) / 4.0), round(float(p.plan @ p.out)), round(p.sill * 2)), []).append(
            (float(p.plan @ side), p)
        )
    out = []
    for own in walls.values():
        own.sort(key=lambda e: e[0])
        run = [own[0]]
        for a, b in zip(own[:-1], own[1:]):
            if b[0] - a[0] > gap:
                out.append([p for _, p in run])
                run = []
            run.append(b)
        out.append([p for _, p in run])
    return [r for r in out if len(r) >= 2]


OVER_PITCH_M = 15.0


def lake_places(world, step=10.0):
    """Places on the lake seen from the castle's middle: its water nearest 300 m out on every bearing that has some."""
    f, wet = G._local(world), G.lake_water(world)
    water = np.column_stack([f["E"][wet], f["N"][wet]])
    way = water - G.castle_centre(world)
    turn, far = np.degrees(np.arctan2(*way.T)) % 360.0, np.hypot(*way.T)
    own = [np.flatnonzero((np.abs(turn - b) < step / 2) & (far > 60.0)) for b in np.arange(step / 2, 360.0, step)]
    return [water[k[np.argmin(np.abs(far[k] - 300.0))]] for k in own if len(k)]


def corridor_pitch_lake(world):
    pitch = at_height(world.data()["meta"]["pitch"]["c"], world.data()["meta"]["pitch"]["level"] + OVER_PITCH_M)
    lake = at_height(lake_places(world), float(world.data()["meta"]["lake"]) + 0.05)
    rows = [
        r
        for r in rows_of_windows(upper(world))
        if facing(r, pitch[0, [0, 2]], 0.05) and any(facing(r, at[[0, 2]], 0.05) for at in lake)
    ]

    def best(row, places):
        """Whether some window of a row has both a place and the sky over it in view."""
        found = BLOCKED
        for at in places:
            some = facing(row, at[[0, 2]], 0.05)
            if some and found < CLEAR:
                there = S.between(world, [p.at for p in some], at, [p.out for p in some])[:, 0]
                if there.max() == BLOCKED:
                    continue
                az = np.array([bearing(at[[0, 2]] - p.plan) for p in some])
                up = [S.horizon(world, p.at, a).angle + 1.0 for p, a in zip(some, az)]
                found = max(found, int(np.minimum(there, S.to_sky(world, [p.at for p in some], az, up)).max()))
        return found

    both, maybe = [], False
    for r in rows:
        state = best(r, pitch)
        state = min(state, best(r, lake)) if state > BLOCKED else state
        maybe |= state == UNSURE
        if state == CLEAR:
            both.append(r)
    longest = max(both, key=len, default=[])
    return settled(
        {"windows_in_row": len(longest), "rows": len(both), "rows_tried": len(rows)},
        {"longest_row": [longest[k].at.round(1).tolist() for k in (0, -1)] if longest else []},
        "trees may hide it: only a picture of the page can tell" if not both and maybe else None,
    )


def window_lake_south(world, most=150):
    f, wet = G._local(world), G.lake_water(world)
    lake = float(world.data()["meta"]["lake"])
    water = np.column_stack([f["E"][wet], f["N"][wet]])
    some = spread(
        [
            p
            for p in sorted(P.panes(world), key=lambda p: (round(p.sill), p.plan[0]))
            if -p.out[1] > math.cos(math.radians(75.0))
        ],
        most,
    )
    seen, maybe, nearest = 0, False, math.inf
    for p in some:
        way = water - p.plan
        far = np.hypot(*way.T)
        own = np.flatnonzero(
            (far < 1200.0) & (-way[:, 1] / np.maximum(far, 1e-9) > math.cos(math.radians(30.0))) & (way @ p.out > 1.0)
        )
        if not len(own):
            continue
        own = np.array(spread(list(own[np.argsort(far[own])]), 12))
        state = S.between(world, p.at, at_height(water[own], lake + 0.05), [p.out])[0]
        maybe |= (state == UNSURE).any()
        if (state == CLEAR).any():
            seen += 1
            nearest = min(nearest, float(far[own][state == CLEAR].min()))
    return settled(
        {"windows": seen, "windows_tried": len(some), "nearest_water": nearest if seen else 0.0},
        {},
        "trees may hide it: only a picture of the page can tell" if not seen and maybe else None,
    )


def window_pitch_player(world, most=200):
    pitch = world.data()["meta"]["pitch"]
    along = flat(pitch["brg"])
    stand = np.array(pitch["c"], float) + np.outer([0.0, 55.0, -55.0], along)
    some = spread(facing(upper(world), pitch["c"], 0.5), most)
    eyes, look, _ = eyes_of(some, 1, 1)
    targets = np.concatenate([body(p, CHEST_UP_M) for p in on_ground(world, stand)])
    states = whole(S.between(world, eyes, targets, look).reshape(len(eyes), len(stand), -1))
    good = (states == CLEAR).any(axis=1)
    far = min(
        (math.dist(p.plan, stand[k]) for p, s in zip(some, states) for k in np.flatnonzero(s == CLEAR)), default=0.0
    )
    return settled(
        {"windows": int(good.sum()), "windows_tried": len(some), "distance": float(far)},
        {},
        "trees may hide them: only a picture of the page can tell"
        if not good.any() and (states == UNSURE).any()
        else None,
    )


CLIMB_WIDE_M, CLIMB_HIGH_M = 0.6, 0.9
AIR_WIDE_M, AIR_HIGH_M, AIR_DEEP_M = 6.0, 3.0, 3.0
WALL_FACE_M = 0.9  # the castle's glass lies at most this far behind its walls' face and string courses


def open_air(world, p):
    """Whether the block of air outside a window, about its sill, holds no stone, ground or tree."""
    out, side = np.array([p.out[0], 0.0, p.out[1]]), np.array([p.out[1], 0.0, -p.out[0]])
    base = np.array([p.at[0], p.sill, p.at[2]]) + WALL_FACE_M * out
    us, vs, ds = (
        np.arange(lo, lo + n + 0.01, 0.5)
        for lo, n in ((-AIR_WIDE_M / 2, AIR_WIDE_M), (-AIR_HIGH_M / 2, AIR_HIGH_M), (0.0, AIR_DEEP_M))
    )
    a = [base + u * side + [0, v, 0] for u in us for v in vs] + [
        base + d * out + us[0] * side + [0, v, 0] for d in ds for v in vs
    ]
    b = [base + u * side + [0, v, 0] + AIR_DEEP_M * out for u in us for v in vs] + [
        base + d * out + us[-1] * side + [0, v, 0] for d in ds for v in vs
    ]
    return bool((S.sight(world, np.array(a), np.array(b)) == CLEAR).all())


def window_climb_out(world):
    some = P.PARTS["castle/flitwicks-office/windows"].find(world)
    over = [p.sill - g for p, g in zip(some, P.ground_below(world, some))]
    some = [(p, up) for p, up in zip(some, over) if up >= UPPER_SILL_M]
    good = [(p, up) for p, up in some if p.width >= CLIMB_WIDE_M and p.height >= CLIMB_HIGH_M and open_air(world, p)]
    p, up = max(good or some, key=lambda e: e[0].width * e[0].height)
    return {"windows": len(good), "width": p.width, "height": p.height, "sill": float(up), "windows_tried": len(some)}, {
        "best": p.at.round(2).tolist()
    }


GIANT_REACH_M = 7.1


def giant_upper_floor(world):
    import mesh_source as ms

    grid, csd = ms.Grid(world.data()["meta"]["castle"]), ms.castle_class_sd(world.data()).min(axis=-1)
    f = G._local(world)
    page = world.page_ground()
    ring = np.array([[0.0, 0.0]] + [flat(t) for t in range(0, 360, 45)])
    reach = []
    for p in upper(world):
        stand = p.plan + (WALL_FACE_M - 0.1 + 1.2) * p.out
        if ms.sample(csd, grid, *stand[:, None])[0] < 0.8:
            continue
        ij = tuple(np.rint(np.ravel(v)).astype(int)[0] for v in f["grid"].to_texel(stand[:1], stand[1:]))
        z, wet, _ = page(*(stand + ring).T)
        if (
            np.ptp(z) <= 0.5
            and (wet <= 0.0).all()
            and not f["building"][ij]
            and S.sight(world, at_height(stand, z[0] + 0.5), at_height(stand, z[0] + 6.1))[0] == CLEAR
        ):
            reach.append((float(p.sill - z[0]), p, stand))
    if not reach:
        return {"sill_above_his_ground": 999.0, "windows": 0}, {}
    up, p, stand = min(reach, key=lambda r: r[0])
    return {"sill_above_his_ground": up, "windows": sum(r[0] <= GIANT_REACH_M for r in reach)}, {
        "stands_at": stand.round(1).tolist(),
        "window": p.at.round(1).tolist(),
    }


# ---------------------------------------------------------------- the Astronomy Tower
def astronomy_hut_doorway(world):
    door = hut_door(world)
    eyes = tower_eyes(world, "astronomy-tower", -0.5, lambda d: d.floor + EYE_M)
    side = along_face(door)
    ground = on_ground(
        world, [door.plan + d * door.out + u * side for d in (1.5, 2.25, 3.0) for u in (-0.4, 0.0, 0.4)], 0.1
    )
    face = face_grid(door)
    states = S.between(world, eyes, np.concatenate([face, ground]))
    a, b = percent(states[:, : len(face)]), percent(states[:, len(face) :])
    k = int(np.argmax(np.minimum(a, b)))
    pa, pb = percent(states[:, : len(face)], UNSURE), percent(states[:, len(face) :], UNSURE)
    return settled(
        {"doorway_in_view": float(a[k]), "ground_in_view": float(b[k]), "doorway_if_trees_allow": float(pa.max())},
        {"from": eyes[k].round(1).tolist()},
        hidden_by_trees(min(a[k], b[k]), float(np.minimum(pa, pb).max()), 50.0),
    )


def astronomy_halfway_figure(world):
    at = (hut_door(world).plan + main_door(world).plan) / 2
    figure = body(on_ground(world, at)[0], CHEST_UP_M)
    tower = whole(S.between(world, tower_eyes(world, "astronomy-tower", -0.5, lambda d: d.floor + EYE_M), figure))
    some = spread(facing(upper(world), at, 0.5), 200)
    eyes, look, _ = eyes_of(some, 1, 1)
    castle = whole(S.between(world, eyes, figure, look))
    unsure = any(not (s == CLEAR).any() and (s == UNSURE).any() for s in (tower, castle))
    return settled(
        {
            "places_on_tower": int((tower == CLEAR).sum()),
            "castle_windows": int((castle == CLEAR).sum()),
            "distance": math.dist(at, P.deck(world, "astronomy-tower").at),
        },
        {"halfway": at.round(1).tolist(), "windows_tried": len(some)},
        "trees may hide them: only a picture of the page can tell" if unsure else None,
    )


def wall_face(world, door):
    """How far out from the doors' leaves the wall's face stands over them, clear of the steps and of string courses."""
    import mesh_castle

    tris, attr, normal = world.payload_part("castle")
    mid = tris.mean(axis=1)
    rel = mid[:, [0, 2]] - door.plan
    own = (
        (attr[:, 0] == 4)
        & (attr[:, 1] >= mesh_castle.REAL_AUX)
        & (normal[:, [0, 2]] @ door.out > 0.99)
        & (np.abs(rel @ along_face(door)) < 6.0)
        & (np.abs(rel @ door.out) < 3.0)
        & (mid[:, 1] > door.sill)
    )
    return float(np.median((tris[own][..., [0, 2]] - door.plan) @ door.out))


LEAN_OUT_M, LEAN_UP_M, LAWN_BEYOND_M = 0.3, 0.3, 3.0


def astronomy_doors_below(world):
    door, steps = main_door(world), P.treads(world)
    side = along_face(door)
    eyes = tower_eyes(world, "astronomy-tower", LEAN_OUT_M, lambda d: d.rim + LEAN_UP_M)
    face = wall_face(world, door)
    leaves = face_grid(door, 15, 27, 0.02, 0.2)            # on the oak: seen so steeply, points well out from it show more
    edge = at_height(
        [door.plan + (face - 0.05) * door.out + u * door.width * 0.4 * side for u in (-1, 0, 1)], door.sill + 0.05
    )
    foot = max(float((np.array([p.lo, p.hi])[:, [0, 2]] @ door.out).max()) for p in steps) - door.plan @ door.out
    lawn = on_ground(
        world,
        [
            door.plan + (foot + d) * door.out + u * side
            for d in (LAWN_BEYOND_M / 3, 2 * LAWN_BEYOND_M / 3, LAWN_BEYOND_M)
            for u in (-2.0, 0.0, 2.0)
        ],
        0.1,
    )
    ground = np.concatenate([[p.at * [1, 0, 1] + [0, p.hi[1] + 0.05, 0] for p in steps], lawn])
    v = edge[1] - eyes
    off = np.degrees(np.arctan2(np.hypot(v[:, 0], v[:, 2]), -v[:, 1]))
    states = [S.between(world, eyes, t) for t in (ground, leaves, edge)]
    seen, doors, sill = (percent(s) for s in states)
    k = min(range(len(eyes)), key=lambda k: (off[k] > 15.0, -seen[k], -doors[k], -sill[k], off[k]))
    trees = hidden_by_trees(seen[k], percent(states[0], UNSURE).max(), 100.0)
    return settled(
        {
            "sill_off_vertical": float(off[k]),
            "steps_and_lawn": float(seen[k]),
            "doors_in_view": float(doors[k]),
            "threshold_in_view": float(sill[k]),
            "drop": float(-v[k, 1]),
        },
        {
            "from": eyes[k].round(2).tolist(),
            "least_off_vertical": float(off.min()),
            "lawn_to": float(foot + LAWN_BEYOND_M),
            "doors_set_back": face,
            "most_of_doors_from_anywhere": float(doors.max()),
        },
        trees,
    )


# ---------------------------------------------------------------- the hut and the gates
def hut_castle_steps(world):
    door = hut_door(world)
    front = world.hut_frame(*world.payload_part("hut"))[3]
    windows = [p for p in P.PARTS["grounds/hut-front/windows"].find(world) if p.out @ front > 0.7]
    eyes = np.concatenate(
        [[door.at * [1, 0, 1] + [0.1 * door.out[0], door.sill + EYE_M, 0.1 * door.out[1]]]]
        + [S.glass_eyes(p) for p in windows]
    )
    main = main_door(world)
    side = along_face(main)
    heads = np.array(
        [p.at * [1, 0, 1] + [u * side[0], p.hi[1] + 1.7, u * side[1]] for p in P.treads(world) for u in (-1.5, 0.0, 1.5)]
    )
    look = np.concatenate([[door.out]] + [np.tile(p.out, (9, 1)) for p in windows])
    states = S.between(world, eyes, heads, look)
    clear, possible = percent(states), percent(states, UNSURE)
    return settled(
        {
            "heads_in_view": float(clear.max()),
            "heads_if_trees_allow": float(possible.max()),
            "distance": math.dist(door.plan, main.plan),
        },
        {"eyes": len(eyes)},
        hidden_by_trees(clear.max(), possible.max(), 50.0),
    )


@functools.lru_cache(maxsize=None)
def gate_pillars(world):
    """The gates' stone, without the iron one sees through."""
    import mesh_grounds

    tris, attr, _ = world.payload_part("gates")
    return S.Solid(tris[~np.all(attr == mesh_grounds.IRON, axis=1)])


def gates_hut_windows(world):
    middle = np.mean(np.asarray(world.data()["meta"]["extras"]["gates"], float), axis=0)
    grid = np.array([[e, n] for e in range(-10, 11, 5) for n in range(-10, 11, 5)], float)
    eyes = on_ground(world, middle + grid, EYE_M)
    glass, look, _ = eyes_of(P.PARTS["grounds/hut-front/windows"].find(world))
    states = S.between(
        world, glass, eyes, look, through=("gates",), extra=(gate_pillars(world),)
    ).T  # from the glass, which looks out
    return settled(
        {
            "eyes": int((states == CLEAR).any(axis=1).sum()),
            "eyes_tried": len(eyes),
            "eyes_if_trees_allow": int((states >= UNSURE).any(axis=1).sum()),
        },
        {},
        "trees may hide them: only a picture of the page can tell"
        if not (states == CLEAR).any() and (states == UNSURE).any()
        else None,
    )


def gates_castle_foot(world):
    f = G._local(world)
    foot = G.steps_foot(world)
    own = G.open_ground(f) & (np.hypot(f["E"] - foot[0], f["N"] - foot[1]) <= 10.0)
    lanterns = on_ground(world, np.column_stack([f["E"][own], f["N"][own]]), 1.0)
    eye = on_ground(world, G.gates(world, 5.0), EYE_M)
    state = S.between(world, eye, lanterns, through=("gates",), extra=(gate_pillars(world),))[0]
    far = np.hypot(*(lanterns - eye)[:, [0, 2]].T)
    return settled(
        {
            "lanterns": int((state == CLEAR).sum()),
            "lanterns_tried": len(lanterns),
            "distance": float((far[state == CLEAR] if (state == CLEAR).any() else far).min()),
        },
        {"if_trees_allow": int((state >= UNSURE).sum())},
        "trees may hide it: only a picture of the page can tell"
        if not (state == CLEAR).any() and (state == UNSURE).any()
        else None,
    )


TEN_FEET_M = 3.048


def hut_back_spot(world, reach=60.0):
    door = hut_door(world, back=True)
    f = G._local(world)
    e, n = np.meshgrid(np.arange(-reach, reach + 0.1, 0.5), np.arange(-reach, reach + 0.1, 0.5))
    pts = np.column_stack([e.ravel(), n.ravel()])
    pts = door.plan + pts[(np.hypot(*pts.T) <= reach) & (pts @ door.out > 0.0)]
    pts = pts[G.open_ground(f)[G.texels(f, pts)]]
    trees = G.standing_trees(world, pts.min(axis=0) - 10.0, pts.max(axis=0) + 10.0)
    from scipy.spatial import cKDTree

    off, which = cKDTree(trees.at).query(pts)
    forest = P.in_forest(world, trees.at) & G.forest(world)[0][G.texels(f, trees.at)]  # and not a tree on its own
    pts = pts[(np.abs(off - TEN_FEET_M) <= 0.25) & forest[which]]
    eye = door.at * [1, 0, 1] + [0.1 * door.out[0], door.sill + EYE_M, 0.1 * door.out[1]]
    states = whole(
        S.between(world, eye, np.concatenate([body(p, CHEST_UP_M) for p in on_ground(world, pts)]), [door.out]).reshape(
            len(pts), -1
        )
    )
    far = np.hypot(*(pts - door.plan).T)
    good = states == CLEAR
    return settled(
        {"places": int(good.sum()), "places_tried": len(pts), "distance": float(far[good].min()) if good.any() else 0.0},
        {
            "nearest": pts[good][np.argmin(far[good])].round(1).tolist() if good.any() else None,
            "if_trees_allow": int((states >= UNSURE).sum()),
        },
        "trees may hide them: only a picture of the page can tell"
        if not good.any() and (states == UNSURE).any()
        else None,
    )


def front_steps_birds(world):
    landing = P.treads(world)[0]
    eye = landing.at * [1, 0, 1] + [0.0, landing.hi[1] + EYE_M, 0.0]
    middle = np.array(G.clearing(world, "grawps-clearing").centroid.coords[0])
    places = on_ground(world, [middle] + [middle + 25.0 * flat(t) for t in (0, 90, 180, 270)], S.TALLEST_M + 30.0)
    state = S.between(world, eye, places)[0]
    return settled(
        {
            "places_in_view": float(percent(state)),
            "places_if_trees_allow": float(percent(state, UNSURE)),
            "distance": math.dist(eye[[0, 2]], middle),
        },
        {"states": state.tolist()},
        hidden_by_trees(percent(state), percent(state, UNSURE), 100.0),
    )


def astronomy_grass(world):
    f = G._local(world)
    at = P.deck(world, "astronomy-tower").at
    grass = np.isin(f["surface"], G.OPEN_CLASSES) & G.open_ground(f) & (np.hypot(f["E"] - at[0], f["N"] - at[1]) <= 8.0)
    found = G.way(f, G.steps_foot(world), grass, G.open_ground(f)) if grass.any() else None
    if found is None:
        return {"walk_from_steps": 999.0, "grass_from_tower": 999.0, "places_on_way": 0}, {
            "grass_squares": int(grass.sum())
        }
    end = found.line[-1]
    way = G.way(f, G.hut_front(world), G.steps_foot(world), G.open_ground(f)).line
    state = S.between(world, on_ground(world, G.resampled(way, 5.0), EYE_M), on_ground(world, end, 0.3))[:, 0]
    return settled(
        {
            "walk_from_steps": G.length(found.line),
            "grass_from_tower": math.dist(end, at),
            "places_on_way": int((state == CLEAR).sum()),
        },
        {"grass": end.round(1).tolist(), "grass_squares": int(grass.sum())},
        "trees may hide it: only a picture of the page can tell"
        if not (state == CLEAR).any() and (state == UNSURE).any()
        else None,
    )


# ---------------------------------------------------------------- the village
def boarded_openings(world, asset):
    """Openings of a building closed with upright boards, as large as a window or door."""
    return [
        p
        for p in P.pieces(world, asset, P.codes("boarding"), True)
        if p.out.any() and 0.5 < p.width < 2.0 and 0.7 < p.height < 2.5
    ]


def shack_castle_view(world):
    [*windows] = P.shop_windows(world, "shrieking-shack")
    pts = world.payload_part("castle")[0].reshape(-1, 3)
    pts = pts[pts[:, 1] > G.ground_at(world, P.deck(world, "west-tower").at) + 15.0]
    cell = np.floor(pts[:, [0, 2]] / 10.0).astype(int)
    order = np.lexsort([-pts[:, 1], cell[:, 1], cell[:, 0]])
    _, first = np.unique(cell[order], axis=0, return_index=True)
    top = pts[order][first] + [0.0, 0.05, 0.0]
    eyes, look, _ = eyes_of(windows)
    states = S.between(world, eyes, top, look)
    castle = S.solid(world, "castle")  # what it would show from there with nothing else in the way
    shows = np.array(
        [[not castle.crossed(e, e + (t - e) * (1.0 - S.STOP_M / math.dist(e, t))) for t in top] for e in eyes]
    )
    clear, possible = (
        100.0 * ((states >= least) & shows).sum(axis=1) / np.maximum(shows.sum(axis=1), 1) for least in (CLEAR, UNSURE)
    )
    return settled(
        {
            "clear_windows": len(windows),
            "boarded_openings": len(boarded_openings(world, "shrieking-shack")),
            "castle_in_view": float(clear.max()),
            "castle_if_trees_allow": float(possible.max()),
        },
        {"castle_places": len(top), "it_would_show": int(shows.sum(axis=1).max())},
        hidden_by_trees(clear.max(), possible.max(), 100.0 / 3),
    )


def first_run(flags, start=2):
    """How many of a list's first entries hold without a break, the first `start` of them forgiven until one does."""
    k = next((i for i, v in enumerate(flags[: start + 1]) if v), None)
    if k is None:
        return 0
    n = k
    while n < len(flags) and flags[n]:
        n += 1
    return n


def rosmerta_outlook(world):
    from tools.canon_measure_village import _joins

    street = G.high_street(world)
    windows = P.front_windows(world, "three-broomsticks", True)
    here = street.down(G.front(world, "three-broomsticks")[0])
    corner, _, why = _joins(world, G.doorstep(world, "hogs-head"))
    best, eyes_look = 0.0, eyes_of(windows)
    for way in (1.0, -1.0):
        at = [here + way * s for s in range(0, 61) if 0.0 <= here + way * s <= street.line.length]
        stand = on_ground(world, [np.array(street.line.interpolate(s).coords[0]) for s in at])
        states = whole(
            S.between(
                world,
                eyes_look[0],
                np.concatenate([body(p, CHEST_UP_M) for p in stand]),
                eyes_look[1],
                through=("street-furniture",),
            ).reshape(len(eyes_look[0]), len(stand), -1)
        )
        best = max([best] + [float(first_run((s == CLEAR).tolist()) - 1) for s in states])
    return settled(
        {"street_in_view": max(best, 0.0), "walk_to_side_street": abs(corner - here), "upper_windows": len(windows)},
        {"inn_down_the_street": here},
        why,
    )


def hogs_head_upstairs(world):
    from tools.canon_measure_village import _joins, street_axis

    _, line, why = _joins(world, G.doorstep(world, "hogs-head"))
    lane = G.resampled(line[::-1], 1.0)  # down from the High Street
    door = inn_door(world)
    short = lane[:-3] if len(lane) > 8 else lane  # without the last steps, which turn to the door
    axis, last = street_axis(short), short[-21:]
    left = np.array([-axis[1], axis[0]])
    return settled(
        {
            "upper_windows": len(P.shop_windows(world, "hogs-head", True)),
            "door_to_the_left": float((door.plan - last.mean(axis=0)) @ left),
            "lane": G.length(line),
        },
        {"lane_heads": bearing(axis), "door_faces": bearing(door.out)},
        why,
    )


def hogs_head_side_door(world):
    door = inn_door(world)
    _, off = G.street_way(world, G.doorstep(world, "hogs-head"), "high-street")
    tris = np.concatenate([world.payload_part(a)[0] for a in ("hogs-head", "street-furniture")])
    rise = trodden(world, tris, door.plan + 3.0 * door.out, door.plan + 0.2 * door.out, door.sill + 0.3)
    rise = np.append(rise, door.sill)
    return {
        "door_width": door.width,
        "door_height": door.height,
        "highest_step": float(max(np.diff(rise).max(), 0.0)),
        "off_the_street": float(off),
    }, {"profile": np.round(rise - rise[0], 2)[::5].tolist()}


def trodden(world, tris, a, b, ceiling, step=0.05):
    """The heights a walker treads from a to b (in plan): the ground, or what stands on it below `ceiling`."""
    n = max(int(math.dist(a, b) / step), 2)
    pts = np.asarray(a) + np.linspace(0.0, 1.0, n)[:, None] * (np.asarray(b) - np.asarray(a))
    near = tris[(np.hypot(*(tris.mean(axis=1)[:, [0, 2]] - (np.asarray(a) + b) / 2).T) < 8.0)]
    out = world.page_ground()(pts[:, 0], pts[:, 1])[0].astype(float)
    for k, p in enumerate(pts):
        over = world.surface_heights(near, *p)
        over = over[over <= ceiling]
        out[k] = max(out[k], over.max()) if len(over) else out[k]
    return out


POSTER_M = (0.420, 0.594)


def clear_rectangle(clear, wide, high):
    """Whether a block of wide x high cells of a grid (rows up, columns across) is all clear anywhere."""
    if clear.shape[0] < high or clear.shape[1] < wide:
        return False
    s = np.pad(np.cumsum(np.cumsum(clear, axis=0), axis=1), ((1, 0), (1, 0)))
    return bool((s[high:, wide:] - s[:-high, wide:] - s[high:, :-wide] + s[:-high, :-wide] == wide * high).any())


def bare_glass(world, asset, p, cell=0.02, ahead=0.3):
    """Which cells of a window's glass have nothing of the building in front of them within `ahead` metres."""
    import shapely

    tris, attr, _ = world.payload_part(asset)
    side = along_face(p)
    u = (tris[..., [0, 2]] - p.plan) @ side
    d = (tris[..., [0, 2]] - p.plan) @ p.out
    v = tris[..., 1] - p.sill
    glass = np.any([np.all(attr == c, axis=1) for c in P.codes(*P.GLASS)], axis=0)
    own = lambda some: (
        (np.abs(u[some]).min(axis=1) < p.width) & (v[some].max(axis=1) > -0.1) & (v[some].min(axis=1) < p.height + 0.1)
    )  # noqa: E731
    cols, rows = np.arange(-p.width / 2 + cell / 2, p.width / 2, cell), np.arange(cell / 2, p.height, cell)
    uu, vv = np.meshgrid(cols, rows)

    def cover(pick):
        some = np.flatnonzero(pick)
        some = some[own(some)]
        polys = shapely.polygons(np.stack([u[some], v[some]], axis=-1)) if len(some) else []
        return (
            shapely.contains_xy(shapely.union_all(polys).buffer(1e-4), uu, vv) if len(polys) else np.zeros(uu.shape, bool)
        )

    front = ~glass & (d.max(axis=1) > 0.01) & (d.min(axis=1) < ahead) & (d.min(axis=1) > -0.02)
    return cover(glass & (np.abs(d).max(axis=1) < 0.6)) & ~cover(front)


def dervish_poster_window(world, cell=0.02):
    best, good = None, 0
    for p in P.shop_windows(world, "dervish-and-banges"):
        clear = bare_glass(world, "dervish-and-banges", p, cell)
        a, b = (math.ceil(v / cell) for v in POSTER_M)
        fits = clear_rectangle(clear, a, b) or clear_rectangle(clear, b, a)
        good += fits
        across = int(clear.any(axis=0).sum()) * cell, int(clear.any(axis=1).sum()) * cell
        if best is None or (fits, across[0] * across[1]) > best[0]:
            best = ((fits, across[0] * across[1]), across, float(clear.mean()), p)
    return {"windows": int(good), "clear_width": best[1][0], "clear_height": best[1][1]}, {
        "best": best[3].at.round(2).tolist(),
        "clear_share": best[2],
    }


PROCEDURES = {
    "dormitory-hut-door-v1": dormitory_hut_door,
    "dormitory-forest-edge-v1": dormitory_forest_edge,
    "dormitory-willow-v1": dormitory_willow,
    "dormitory-bed-sky-v1": dormitory_bed_sky,
    "office-sunset-v1": office_sunset,
    "office-sunrise-ridge-v1": office_sunrise_ridge,
    "hall-early-sun-v1": hall_early_sun,
    "main-doors-evening-sun-v1": main_doors_evening_sun,
    "hogs-head-morning-sun-v1": hogs_head_morning_sun,
    "window-flyer-v1": window_flyer,
    "window-tree-below-v1": window_tree_below,
    "corridor-pitch-lake-v1": corridor_pitch_lake,
    "window-lake-south-v1": window_lake_south,
    "window-pitch-player-v1": window_pitch_player,
    "window-climb-out-v1": window_climb_out,
    "giant-upper-floor-v1": giant_upper_floor,
    "astronomy-hut-doorway-v1": astronomy_hut_doorway,
    "astronomy-halfway-figure-v1": astronomy_halfway_figure,
    "astronomy-doors-below-v1": astronomy_doors_below,
    "astronomy-grass-v1": astronomy_grass,
    "hut-castle-steps-v1": hut_castle_steps,
    "gates-hut-windows-v1": gates_hut_windows,
    "gates-castle-foot-v1": gates_castle_foot,
    "hut-back-spot-v1": hut_back_spot,
    "front-steps-birds-v1": front_steps_birds,
    "shack-castle-view-v1": shack_castle_view,
    "rosmerta-outlook-v1": rosmerta_outlook,
    "hogs-head-upstairs-v1": hogs_head_upstairs,
    "hogs-head-side-door-v1": hogs_head_side_door,
    "dervish-poster-window-v1": dervish_poster_window,
}
