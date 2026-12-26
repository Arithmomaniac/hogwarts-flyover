"""Measurement procedures about Hogsmeade's streets and shops (tools/canon_measurements.py runs them)."""
import math

import numpy as np

from tools import canon_evidence as E
from tools.canon_ground import (ARM_M, STREET_GAP_M, _local, buildings_before, doorstep, front, gates, high_street, heights,
                                length, nearest_texel, on_street, open_ground, resampled, search, shells, street_way, texels,
                                trace, turns, village)

EYE_M = 1.6
NEAR_SHOP_M = 30.0                      # puddifoots-overshoot-25dec: a landing this near Scrivenshaft's is near it
OVERSHOOT_SHARE = 0.5                   # ...and an overshoot is slight at up to this share of the intended jump
ENCOUNTER_M = 20.0                      # honeydukes-encounter-25dec
BY_WALL_M, OUTSIDE_INN_M = 0.5, 3.0     # how far from the shop's wall and from the inn's the two people may stand
PLACE_STEP_M = 1.0
STREET_HALF_M = 6.0                     # a walk this near the High Street's traced line is on it
NEAR_FRONT_M = 16.0                     # stepping up to a shop and away again is not doubling back
STRAIGHT_ON_DEG = 45.0                  # past a junction, a street carries on where a way keeps within this of straight ahead
NEAR_INN_M = 20.0                       # the street's direction by the inn is read from this far before it
HEADING_PIECES = 3                      # headings either side of a junction are read over this many pieces of street


def _route(world, start, end, closed=None):
    """A street route's line, and why it settles nothing if it does not keep to the streets or stops short."""
    found, off = street_way(world, start, end, closed)
    if found.gap > STREET_GAP_M:
        return found.line, f"no street route arrives ({found.gap:.0f} m short)"
    if off > STREET_GAP_M:
        return found.line, f"the route leaves the mapped streets for {off:.0f} m"
    return found.line, None


def _settled(observed, extra, *reasons):
    reasons = [r for r in reasons if r]
    return observed, {**extra, **({"inconclusive": "; ".join(reasons)} if reasons else {})}


def _joins(world, start):
    """Where the street route from a point first comes to the High Street: metres down it, the route and any reason it
    settles nothing."""
    line, why = _route(world, start, "high-street")
    return high_street(world).down(line[-1]), line, why


def puddifoots_run(world):
    line, why = _route(world, doorstep(world, "puddifoots"), doorstep(world, "three-broomsticks"))
    degrees, at = turns(line)
    k = int(np.argmax(degrees))
    return _settled({"route_length": length(line), "sharpest_right_turn": float(degrees[k]), "right_turn_after": float(at[k])},
                    {"start": line[0].tolist(), "end": line[-1].tolist(), "corners": np.round(line, 1).tolist()}, why)


def standing_places(outline, off, step=PLACE_STEP_M):
    """Points every `step` metres round a building's outline, `off` metres out from it."""
    ring = outline.buffer(off).exterior
    return np.array([ring.interpolate(s).coords[0] for s in np.arange(0.0, ring.length, step)])


def close_pairs(a, b, within):
    """(least distance between a point of `a` and one of `b`, the index pairs within `within`)."""
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return float(d.min()), np.argwhere(d <= within)


def clear_view(a, b, buildings, ground):
    """Whether two people standing at a and b see each other at eye height past buildings (polygons) and the ground."""
    from shapely.geometry import LineString
    ray = LineString([a, b])
    if any(g.intersects(ray) for g in buildings):
        return False
    pts = resampled(np.array([a, b]), 0.5)
    z = ground(pts[:, 0], pts[:, 1])
    line = np.linspace(z[0] + EYE_M, z[-1] + EYE_M, len(z))
    return bool((z <= line).all())


def honeydukes_encounter(world):
    """The closest two people can stand beside the Honeydukes wall and just outside the inn, and which pairs within the
    ruling's 20 m see each other. The inn's side is every place up to OUTSIDE_INN_M from its walls."""
    import shapely
    v = village(world)
    walls = {a: shapely.union_all([u.fp.frame.to_world(u.outline) for us in v.units.values() for u in us if u.asset == a])
             for a in ("honeydukes", "three-broomsticks")}
    standing = list(v.outlines.values())
    prepared = shapely.union_all(standing)
    free = lambda pts: pts[~shapely.contains_xy(prepared, pts[:, 0], pts[:, 1])]
    shop = free(standing_places(walls["honeydukes"].convex_hull, BY_WALL_M))
    inn = free(np.concatenate([standing_places(walls["three-broomsticks"].convex_hull, off)
                               for off in np.arange(1.0, OUTSIDE_INN_M + 0.1, 1.0)]))
    if not len(shop) or not len(inn):
        return {"closest_pair": 0.0, "clear_pairs": 0}, {"inconclusive": "nobody can stand beside one of the buildings"}
    closest, pairs = close_pairs(shop, inn, ENCOUNTER_M)
    ground = lambda x, z: world.page_ground()(x, z)[0]
    clear = sum(clear_view(shop[i], inn[j], standing, ground) for i, j in pairs)
    return ({"closest_pair": closest, "clear_pairs": int(clear)},
            {"places": [len(shop), len(inn)], "pairs_within_20m": len(pairs)})


def overshoots(starts, aim, shop, near=NEAR_SHOP_M, share=OVERSHOOT_SHARE):
    """(least overshoot from the aim to within `near` of the shop's outline, for each start its jump to the aim, whether
    that overshoot is at most `share` of it, and whether some such landing also lies farther from the start than the aim
    does: short of it, a landing near the shop is no overshoot)."""
    import shapely
    from shapely.geometry import Point
    starts, aim = np.asarray(starts, float), np.asarray(aim, float)
    least = max(0.0, shop.distance(Point(aim)) - near)
    jump = np.hypot(*(starts - aim).T)
    zone = shop.buffer(near)
    rings = [zone.buffer(-d) for d in np.linspace(0.0, near, 4)]
    landings = np.concatenate([[shapely.shortest_line(zone, Point(aim)).coords[0]],
                               *(np.asarray(r.exterior.coords) for r in rings if r.geom_type == "Polygon" and not r.is_empty)])
    over = np.hypot(*(landings - aim).T)
    beyond = np.zeros(len(starts), bool)
    for landing, d in zip(landings, over):
        beyond |= (d <= share * jump) & (np.hypot(*(starts - landing).T) > jump)
    return least, jump, least <= share * jump, beyond


def puddifoots_overshoot(world):
    """The ruling's two conditions for every open place in the village to start from; which one is right is not ruled."""
    import shapely
    f, v = _local(world), village(world)
    aim = doorstep(world, "puddifoots")
    shop = shapely.union_all([u.fp.frame.to_world(u.outline) for us in v.units.values() for u in us
                              if u.asset == "scrivenshafts"])
    extent = shapely.union_all(list(v.outlines.values())).convex_hull
    inside = open_ground(f)
    inside &= shapely.contains_xy(extent, f["E"], f["N"])
    starts = np.column_stack([f["E"][inside], f["N"][inside]])
    least, jump, slight, beyond = overshoots(starts, aim, shop)
    named = {"outside the village hall": doorstep(world, "village-hall"),
             "outside the school": doorstep(world, "school"),
             "outside the Three Broomsticks": doorstep(world, "three-broomsticks"),
             "outside Dervish & Banges": doorstep(world, "dervish-and-banges"),
             "the High Street's far end": np.array(high_street(world).line.coords[-1])}
    _, *of_named = overshoots(list(named.values()), aim, shop)
    return ({"least_overshoot": least, "least_jump": least / OVERSHOOT_SHARE, "longest_jump_in_village": float(jump.max()),
             "slight_enough": float(100.0 * slight.mean()), "slight_and_beyond": float(100.0 * beyond.mean())},
            {"starts": {k: {"jump": round(float(j), 1), "overshoot_allowed": round(float(j) * OVERSHOOT_SHARE, 1),
                            "slight_enough": bool(w), "and_beyond": bool(b)} for k, j, w, b in zip(named, *of_named)},
             **({"nearest_start_that_works": starts[beyond][int(np.argmin(jump[beyond]))].tolist(),
                 "its_jump": float(jump[beyond].min())} if beyond.any() else {})})


def honeydukes_way(world):
    street = high_street(world)
    at = {a: front(world, a)[0] for a in ("honeydukes", "three-broomsticks", "post-office", "zonkos")}
    down = {a: street.down(p) for a, p in at.items()}
    side = {a: street.side(p) for a, p in at.items()}
    a, b = side["honeydukes"], side["three-broomsticks"]
    return ({"opposite_sides": -math.copysign(min(abs(a), abs(b)), a * b),
             "post_office_above_honeydukes": down["honeydukes"] - down["post-office"],
             "zonkos_above_post_office": down["post-office"] - down["zonkos"]}, {"down_the_street": down, "side": side})


def lane_mouth(world):
    mouth, lane, why = _joins(world, doorstep(world, "hogs-head"))
    shop = high_street(world).down(front(world, "scrivenshafts")[0])
    return _settled({"from_lane_mouth": abs(shop - mouth), "buildings_before_front": buildings_before(world, "scrivenshafts"),
                     "lane_length": length(lane)}, {"mouth_down_the_street": mouth, "shop_down_the_street": shop}, why)


def along_street(world, line, near=STREET_HALF_M):
    """A walk's points every metre, how far down the High Street each lies, and whether it is on it."""
    import shapely
    street = high_street(world)
    pts = resampled(line, 1.0)
    at = shapely.points(pts)
    return pts, shapely.line_locate_point(street.line, at), shapely.distance(street.line, at) <= near


def retraced(a, b, near=STREET_HALF_M, away_from=None, apart=NEAR_FRONT_M):
    """Metres of the walk `a` that `b` walks again, leaving out what lies within `apart` of a point."""
    import shapely
    pts = resampled(a, 1.0)
    again = shapely.distance(shapely.LineString(b), shapely.points(pts)) <= near
    if away_from is not None:
        again &= np.hypot(*(pts - np.asarray(away_from)).T) > apart
    return float(again.sum())


def shopping_order(world):
    """One walk in the order told: from the gates to Dervish & Banges without using the High Street below it, then on to
    the teashop. The shortest way in is traced too, to say how far it would double back."""
    import shapely
    f, street = _local(world), high_street(world)
    fronts = {a: front(world, a)[0] for a in ("dervish-and-banges", "scrivenshafts", "puddifoots")}
    down = {a: street.down(p) for a, p in fronts.items()}
    dervish = doorstep(world, "dervish-and-banges")
    s = np.arange(down["dervish-and-banges"] + STREET_HALF_M, street.line.length, 1.0)
    below = shapely.LineString([street.line.interpolate(v) for v in s]).buffer(STREET_HALF_M)
    into, a = _route(world, gates(world, 5.0), dervish, shapely.contains_xy(below, f["E"], f["N"]))
    on, b = _route(world, dervish, doorstep(world, "puddifoots"))
    shortest, _ = _route(world, gates(world, 5.0), dervish)
    _, places, along = along_street(world, on)
    turn = float(places[np.flatnonzero(along)[-1]]) if along.any() else 0.0
    return _settled({"doubled_back": retraced(into, on, away_from=dervish),
                     "passes_scrivenshafts": float(shapely.distance(shapely.LineString(on), shapely.Point(fronts["scrivenshafts"]))),
                     "scrivenshafts_past_dervish": down["scrivenshafts"] - down["dervish-and-banges"],
                     "teashop_turn_past_scrivenshafts": turn - down["scrivenshafts"],
                     "teashop_off_street": abs(street.side(fronts["puddifoots"])),
                     "walk_length": length(into) + length(on),
                     "shorter_way_doubles_back": retraced(shortest, on, away_from=dervish)},
                    {"way_in": length(into), "shortest_way_in": length(shortest), "way_in_corners": np.round(into, 1).tolist(),
                     "way_on_corners": np.round(on, 1).tolist(), "turns_off_at": turn}, a, b)


def inn_route(world):
    import shapely
    inn = front(world, "three-broomsticks")[0]
    line, why = _route(world, gates(world, 5.0), doorstep(world, "honeydukes"))
    pts, _, along = along_street(world, line)
    nearest = int(np.argmin(np.hypot(*(pts - inn).T)))
    return _settled({"passes_inn": float(shapely.distance(shapely.LineString(line), shapely.Point(inn))),
                     "street_before_inn": float(along[:nearest].sum()),
                     "buildings_before_inn": buildings_before(world, "three-broomsticks"), "walk_length": length(line)},
                    {"corners": np.round(line, 1).tolist()}, why)


def gates_climb(world):
    line, why = _route(world, doorstep(world, "three-broomsticks"), gates(world, 5.0))
    z = heights(world, line)
    return _settled({"gates_above_inn": float(z[-1] - z[0]), "road_length": length(line),
                     "total_ascent": float(np.clip(np.diff(z), 0, None).sum()), "highest_above_inn": float(z.max() - z[0])},
                    {"start": line[0].tolist(), "end": line[-1].tolist()}, why)


def street_reach(pieces):
    """How far each piece of a street (canon_ground.shells) runs on, and the piece it was entered from."""
    reach, back = [p.d for p in pieces], [None] * len(pieces)
    for k in range(len(pieces) - 1, -1, -1):
        for c in pieces[k].onward:
            reach[k] = max(reach[k], reach[c])
            back[c] = k
    return reach, back


def onward_turn(pieces, reach, back, k, arm):
    """Degrees a way turns going from piece k into its branch `arm`."""
    a, b = k, arm
    for _ in range(HEADING_PIECES - 1):
        a = back[a] if back[a] is not None else a
        b = max(pieces[b].onward, key=lambda c: reach[c], default=b)
    before, after = (pieces[k].at - pieces[a].at if a != k else pieces[arm].at - pieces[k].at), pieces[b].at - pieces[k].at
    turn = math.atan2(before[0] * after[1] - before[1] * after[0], float(before @ after))
    return abs(math.degrees(turn))


def branches(pieces, reach, k, arm=ARM_M):
    return [c for c in pieces[k].onward if reach[c] - pieces[k].d >= arm]


def street_beyond(pieces, k):
    """The pieces a street runs on into from piece k to its end: where it stops, or a junction where no branch keeps
    within STRAIGHT_ON_DEG of straight ahead."""
    reach, back = street_reach(pieces)
    chain = [k]
    while pieces[k].onward:
        on = branches(pieces, reach, k)
        if len(on) > 1:
            turn, c = min((onward_turn(pieces, reach, back, k, c), c) for c in on)
            if turn > STRAIGHT_ON_DEG:
                break
        else:
            c = max(pieces[k].onward, key=lambda c: reach[c])
        chain.append(c)
        k = c
    return chain


def turnings(pieces, k):
    """How many junctions on the way from the street's mouth to piece k it leaves by a branch more than STRAIGHT_ON_DEG off
    straight ahead."""
    reach, back = street_reach(pieces)
    count = 0
    while back[k] is not None:
        arm, k = k, back[k]
        if len(set(branches(pieces, reach, k)) | {arm}) > 1:
            count += onward_turn(pieces, reach, back, k, arm) > STRAIGHT_ON_DEG
    return count


def street_axis(way, last=NEAR_INN_M):
    """The direction (a unit vector) of a street's middle line over its last `last` metres, from any points along it."""
    line = resampled(way, 1.0)[-int(last) - 1:]
    _, _, axes = np.linalg.svd(line - line.mean(axis=0))
    return axes[0] * math.copysign(1.0, float(axes[0] @ (line[-1] - line[0])))


def front_edges(world):
    """Each village building's front, as the build makes it: [(asset, name, its ends, the way it faces)]; a building mapped
    but not built gives each of its walls."""
    import mesh_village_plan as plan
    v, out = village(world), []
    for cid, units in v.units.items():
        for u in units:
            a, b = plan.edges(u.outline)[u.front]
            a, b, ahead = u.fp.frame.world(np.array([a, b, a + plan.outward(a, b)]))
            out.append((u.asset, f"{u.asset}/{cid}.{u.part}.{u.k}", np.array([a, b]), ahead - a))
    for cid in sorted(set(v.outlines) - set(v.units)):
        for g in getattr(v.outlines[cid], "geoms", [v.outlines[cid]]):
            out += [(None, f"outline/{cid}", np.array([a, b]), plan.outward(a, b)) for a, b in plan.edges(g)]
    return out


def looks_onto(ends, out, street, near):
    """Whether a point 2, 4 or 6 m straight out from any part of a front lies on a street (its points, within `near`)."""
    from mesh_village_plan import FRONT_SAMPLES_M
    from scipy.spatial import cKDTree
    along = np.linspace(0.0, 1.0, max(2, int(math.dist(*ends)) + 1))[:, None]
    at = ends[0] + along * (ends[1] - ends[0])
    return bool((cKDTree(street).query(np.concatenate([at + d * out for d in FRONT_SAMPLES_M]))[0] < near).any())


def past_inn(fronts, axis):
    """Where fronts lie along a street against the inn's, given (asset, name, ends, facing) of each front on it: (names of
    those wholly beyond the inn's far end, how far past it each of the others ends: negative if before it)."""
    span = lambda ends: sorted(float(e @ axis) for e in ends)
    far = max(span(ends)[1] for asset, _, ends, _ in fronts if asset == "hogs-head")
    beyond, past = [], {}
    for asset, name, ends, _ in fronts:
        if asset != "hogs-head":
            lo, hi = span(ends)
            if lo >= far:
                beyond.append(name)
            else:
                past[name] = max(hi - far, past.get(name, -math.inf))
    return beyond, past


def lane_end(world):
    import mesh_village_plan as plan
    import shapely
    f, street = _local(world), high_street(world)
    down = {a: street.down(front(world, a)[0]) for a in ("zonkos", "post-office")}
    found, off = street_way(world, doorstep(world, "hogs-head"), "high-street")
    mouth = street.down(found.path[-1])
    clear = shapely.distance(street.line, shapely.points(np.column_stack([f["E"].ravel(), f["N"].ravel()]))) > STREET_HALF_M
    clear = clear.reshape(f["E"].shape)
    lane = np.zeros(clear.shape, bool)
    lane[texels(f, found.path)] = True
    lane = (lane | on_street(f)) & clear
    outside = found.path[clear[texels(f, found.path)]]
    observed = {"post_office_past_zonkos": down["post-office"] - down["zonkos"],
                "side_street_past_post_office": mouth - down["post-office"], "fronts_beyond_inn": 0, "runs_past_inn": 0.0,
                "turnings_before_inn": 0, "lane_to_inn": 0.0, "lane_beyond_inn": 0.0}
    if not len(outside) or off > STREET_GAP_M or found.gap > STREET_GAP_M:
        return observed, {"inconclusive": "no side street joins the inn to the High Street"}
    dist, pred = search(f, nearest_texel(f, lane, outside[-1])[0], lane)
    pieces = shells(f, dist.reshape(lane.shape))
    owner = {tuple(t): k for k, p in enumerate(pieces) for t in p.texels}
    door = int(np.flatnonzero(nearest_texel(f, np.isfinite(dist).reshape(lane.shape), doorstep(world, "hogs-head"))[0])[0])
    to_inn = trace(f, pred, door)
    at_inn = owner[tuple(int(n) for n in np.unravel_index(door, lane.shape))]
    chain = street_beyond(pieces, at_inn)
    way_in = pieces_to(pieces, at_inn)
    cells = np.concatenate([pieces[k].texels for k in way_in + chain[1:]])
    on_it = np.column_stack([f["E"][tuple(cells.T)], f["N"][tuple(cells.T)]])
    along = shapely.LineString(found.line[::-1])            # the way in, up to where it is opposite the inn's door
    s_door = along.project(shapely.Point(to_inn[-1])) - math.dist(to_inn[-1], doorstep(world, "hogs-head"))
    axis = street_axis(np.array([along.interpolate(v).coords[0] for v in np.arange(0.0, max(s_door - 2.0, NEAR_INN_M), 1.0)]))
    fronts = [e for e in front_edges(world) if e[0] == "hogs-head" or looks_onto(e[2], e[3], on_it, plan.ROAD_NEAR_M)]
    beyond, past = past_inn(fronts, axis)
    farthest = max(past, key=past.get) if past else None
    observed.update(fronts_beyond_inn=len(beyond), runs_past_inn=past[farthest] if past else 0.0,
                    turnings_before_inn=turnings(pieces, at_inn), lane_to_inn=length(to_inn),
                    lane_beyond_inn=float(pieces[chain[-1]].d - pieces[at_inn].d))
    extra = {"down_the_street": dict(down, mouth=mouth), "inn_at": to_inn[-1].tolist(), "street_runs": axis.tolist(),
             "street_ends_at": pieces[chain[-1]].at.tolist(), "beyond": beyond, "runs_past": farthest}
    if past:                            # the same reading by the inn's own front and by that front, for how far it leans on
        by = {n: ends[1] - ends[0] for _, n, ends, _ in fronts if n == farthest or n.startswith("hogs-head")}    # the axis
        extra["runs_past_by_direction"] = {n: past_inn(fronts, d / math.copysign(np.linalg.norm(d), d @ axis))[1].get(farthest)
                                           for n, d in by.items()}
    return observed, extra


def pieces_to(pieces, k):
    """The pieces of a street from its mouth to piece k."""
    _, back = street_reach(pieces)
    chain = [k]
    while back[chain[-1]] is not None:
        chain.append(back[chain[-1]])
    return chain[::-1]


PROCEDURES = {E.LANE_END_MEASUREMENT: lane_end, E.PUDDIFOOTS_RUN_MEASUREMENT: puddifoots_run, E.HONEYDUKES_MEASUREMENT: honeydukes_encounter,
              E.OVERSHOOT_MEASUREMENT: puddifoots_overshoot, E.HONEYDUKES_WAY_MEASUREMENT: honeydukes_way,
              E.LANE_MOUTH_MEASUREMENT: lane_mouth, E.SHOPPING_MEASUREMENT: shopping_order,
              E.INN_ROUTE_MEASUREMENT: inn_route, E.GATES_CLIMB_MEASUREMENT: gates_climb}
