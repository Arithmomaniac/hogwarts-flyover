"""Measurement procedures about the castle, its grounds and the lake (tools/canon_measurements.py runs them)."""
import math
from typing import NamedTuple

import numpy as np

from tools import canon_evidence as E
from tools.canon_ground import (ARRIVE_M, BANK_REACH_M, EARTH, LAWN, OPEN_CLASSES, OPEN_TREES, WALK_GRADE, clusters, doorstep,
                                forest, gates, ground_at, heights, high_street, hut_front, lake_water,
                                lawn_across, length, _local, on_street, open_ground, pulled, resampled, _routes,
                                search, share, shore_depths, skyline, steps_foot, street_way, texels, trace, way)

# what a reviewer who had seen no measurement took a continuous lawn to be (CASTLE_HUT_LAWN_MEASUREMENT's basis)
LAWN_WIDE_M, LAWN_NARROW_M, LAWN_NARROW_FOR_M = 6.0, 4.0, 4.0
LATTICE_M = 0.5
NEARLY_M = 5.0                          # a walk arrives when it ends this near its end
OFF_LAWN_COST = 5.0                     # what a texel off the lawn costs a walk that keeps to it, against 1 on it
OFF_GRASS_COST = 20.0                   # ...and one on a path costs a walk that keeps off paths
CROSSING = 2.0                          # a stretch on a path up to this many times its width crosses it
BESIDE_M = 4.0                          # beside the stands or the Forest
SCRAMBLE_GRADE = 1.0
WALK_MPS = 1.25
PUPIL_M = np.arange(0.400, 0.4501, 0.005)    # cabin-window-crowd-25dec
HEAD_M, BODY_DEEP_M = (0.16, 0.20), 0.24     # a head's breadth and depth; a body's depth
LEAN_M = 0.15                           # leaning in by about 13 degrees puts the nose this far ahead of the chest
REVEAL_M = (0.0, 0.05, 0.10, 0.15)      # how far the hut's wall may run in behind the glass: its inside is not modelled
TOWER_APART_M = 2.0
BRANCH_M, BRANCH_R = 3.0, 0.025         # willow-branch-length-25dec; a branch 5 cm thick
HAND_M = np.arange(0.8, 1.41, 0.1)
BODY_R, BODY_M, BODY_BEHIND_M = 0.25, 1.75, 0.3
KNEE_M, WAIST_M, DEEPER_M = 0.45, 1.0, 1.5
RISE_FROM_M, RISE_TO_M, RISE_DEG = 2000.0, 30000.0, 1.0
SWIM_M, SWIM_REACH_M, SHOAL_M = 3.0, 120.0, 0.1      # swimmable-depth-26dec; the farthest swim tried; the least shoaling told
BED_M = (3.35, 2.13)                    # cabin-bed-size-26dec: White Hound's figure
HUT_WALL_M = 0.5                        # the walls' depth the register takes off the hut's outside plan
HULL_STEP_M, BANK_FAR_M = 0.5, 30.0


def _arrives(found, observed, extra=None):
    extra = dict(extra or {}, start=found.line[0].tolist(), end=found.line[-1].tolist())
    if found.gap > NEARLY_M:
        extra["inconclusive"] = f"the walk stops {found.gap:.0f} m short"
    return observed, extra


def gates_hut_walk(world):
    found = way(_local(world), gates(world, -5.0), hut_front(world), open_ground(_local(world)))
    z = heights(world, found.line)
    return _arrives(found, {"net_rise": float(z[-1] - z[0]), "walk_length": length(found.line),
                            "lowest_relative_to_gates": float(z.min() - z[0])})


def castle_hut_walk(world):
    found = way(_local(world), steps_foot(world), hut_front(world), open_ground(_local(world)))
    metres = length(found.line)
    return _arrives(found, {"walk_length": metres, "minutes": metres / WALK_MPS / 60.0})


def drive_end(world):
    foot = steps_foot(world)
    found, off = street_way(world, foot, gates(world, -5.0))
    line = resampled(found.line, 2.0)
    z = heights(world, found.line)
    away = np.hypot(*(line - foot).T)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    rest = along < along[-1] - 20.0
    observed, extra = _arrives(found, {
        "steps_above_gates": float(z[0] - z[-1]), "gates_beyond_drive": float(away[-1] - away[rest].max()),
        "drive_length": length(found.line), "lowest_below_gates": float(z[-1] - z.min())})
    if off > NEARLY_M:
        extra["inconclusive"] = f"the way leaves the mapped drive for {off:.0f} m"
    return observed, extra


def standing_statues(world, attr_code, above=2.0):
    """How many separate pieces of a material in the gates stand with their feet at least `above` over the ground."""
    tris, attr, _ = world.payload_part("gates")
    pts = tris[np.all(attr == attr_code, axis=1)].reshape(-1, 3)
    if not len(pts):
        return 0
    part = clusters(pts[:, [0, 2]])
    return sum(pts[part == k, 1].min() - ground_at(world, pts[part == k][:, [0, 2]].mean(axis=0)) >= above
               for k in np.unique(part))


def station_lane(world):
    import mesh_grounds
    f = _local(world)
    [station] = [a for a in world.scene()["assets"] if a["id"] == "station"]
    building = np.array(station["components"][0]["at"], float)
    outside = gates(world, 5.0)
    found, off = street_way(world, building, outside)
    road = on_street(f)
    on = np.flatnonzero(road[texels(f, found.path)])
    near = np.zeros(road.shape, bool)
    near[texels(f, found.path)] = True
    lane = pulled(f, found.path[on[0]:], road | near) if len(on) else found.line      # from where it joins the road
    observed, extra = _arrives(found, {
        "lane_length": length(lane), "gates_above_station": ground_at(world, lane[-1]) - ground_at(world, lane[0]),
        "boars_on_pillars": int(standing_statues(world, mesh_grounds.BOAR_STONE)),
        "gates_above_inn": ground_at(world, outside) - ground_at(world, doorstep(world, "three-broomsticks")),
        "gates_above_street_top": ground_at(world, outside) - ground_at(world, high_street(world).line.coords[0])},
        {"lane_starts": lane[0].tolist()})
    if off > 15.0:
        extra["inconclusive"] = f"the way leaves the mapped roads for {off:.0f} m"
    return observed, extra


def _lawn_way(world, start, end, grade=None):
    f = _local(world)
    lawn = f["surface"] == LAWN
    found = way(f, start, end, open_ground(f), np.where(lawn, 1.0, OFF_LAWN_COST), grade)
    return found, share(f, found.path, lawn) if found else 0.0


def lakeside_slope(world):
    from scipy import ndimage as ndi
    f = _local(world)
    near = ndi.distance_transform_edt(~lake_water(world)) * float(f["grid"].texel_size()[0]) <= BANK_REACH_M
    found, lawn = _lawn_way(world, near & open_ground(f) & (f["water"] <= 0.0), hut_front(world), SCRAMBLE_GRADE)
    return _arrives(found, {"lawn_share": lawn, "climb": ground_at(world, found.line[-1]) - ground_at(world, found.line[0]),
                            "walk_length": length(found.line)})


def castle_lawns(world):
    import mesh_grounds
    foot, meta = steps_foot(world), world.data()["meta"]
    pitch = mesh_grounds.pitch_layout(meta["pitch"])
    willow = np.asarray(meta["extras"]["willow"], float)
    beside = willow + (foot - willow) / np.linalg.norm(foot - willow) * 5.0
    smooth, lawn = lawn_across(world)
    up, pitch_lawn = _lawn_way(world, pitch.at(0.0, -pitch.b - 3.0), foot, WALK_GRADE)
    slope, willow_lawn = _lawn_way(world, beside, foot, WALK_GRADE)
    down, down_lawn = _lawn_way(world, foot, smooth, WALK_GRADE) if smooth is not None else (None, 0.0)
    top = ground_at(world, foot)
    observed, extra = _arrives(up, {
        "fall_to_smooth_lawn": top - ground_at(world, down.line[-1]) if down else 0.0, "smooth_lawn_share": down_lawn,
        "smooth_lawn_side": math.sqrt(lawn.get("area_m2", 0.0)),
        "climb_from_pitch": top - ground_at(world, up.line[0]), "pitch_lawn_share": pitch_lawn,
        "climb_from_willow": top - ground_at(world, slope.line[0]), "willow_lawn_share": willow_lawn})
    if down is None:
        extra["inconclusive"] = "no walk from the steps reaches the smooth lawn"
    else:
        extra.update(smooth_lawn_reached_at=down.line[-1].tolist(), walk_down=length(down.line), smooth_lawn=lawn)
    if slope.gap > NEARLY_M:
        extra["inconclusive"] = f"the walk from the Willow stops {slope.gap:.0f} m short"
    return observed, extra


class Lawn(NamedTuple):
    line: np.ndarray            # the way over it
    narrowest: float            # its width at the way's narrowest place, or LAWN_WIDE_M if nowhere under that
    narrow: list                # [(metres along the way, metres of travel)] of each stretch under LAWN_WIDE_M
    squares: np.ndarray         # the lawn squares the way starts and ends on, (2, 2) in east and north


def fine_lattice(f, lawn, corners, step=LATTICE_M):
    """A lattice `step` metres apart that takes in the edges of a layer's squares, round some points: (a layer of it for
    search() and pulled(), and each point's distance to the nearest ground that is not lawn, square edges and corners
    included: a disc of that radius round it lies wholly on lawn)."""
    from types import SimpleNamespace
    from scipy import ndimage as ndi
    n = int(round(float(f["grid"].texel_size()[0]) / step))
    i, j = texels(f, np.asarray(corners, float))
    pad = int(60.0 / (n * step))
    i0, j0 = max(0, i.min() - pad), max(0, j.min() - pad)
    part = lawn[i0:i.max() + pad + 1, j0:j.max() + pad + 1]
    shut = np.kron(~np.pad(part, 1), np.ones((n, n), bool))                     # what lies outside is not known to be lawn
    at = np.zeros((shut.shape[0] + 1, shut.shape[1] + 1), bool)
    for di in (0, 1):
        for dj in (0, 1):
            at[di:di + shut.shape[0], dj:dj + shut.shape[1]] |= shut
    room = ndi.distance_transform_edt(~at) * step
    row0, col0 = i0 - 1.5, j0 - 1.5                                             # the first node, in the layer's own texels
    ii, jj = np.mgrid[0:at.shape[0], 0:at.shape[1]]
    east, north = f["grid"].to_world(row0 + ii / n, col0 + jj / n)

    def to_node(x, z):
        r, c = f["grid"].to_texel(x, z)
        return (r - row0) * n, (c - col0) * n

    grid = SimpleNamespace(texel_size=lambda: (step, step), to_texel=to_node)
    return {"grid": grid, "E": east, "N": north, "ground": np.zeros(east.shape)}, room


def lawn_width(f, lawn, line, room, spacing, step=0.05):
    """The lawn's width across a way at each of its points (`spacing` apart), told only where it is under LAWN_WIDE_M. `room`
    is each point's distance to the lawn's nearest edge: with half of LAWN_WIDE_M or more it is wide whichever way it is
    crossed. Elsewhere it is crossed as at the tightest point nearby, straight from edge to edge there, so that a narrow
    place is no longer for being come up to aslant."""
    from scipy import ndimage as ndi
    width = np.full(len(line), LAWN_WIDE_M)
    tight = np.flatnonzero(room < LAWN_WIDE_M / 2 - 1e-6)
    if not len(tight):
        return width
    t = np.arange(0.0, LAWN_WIDE_M + 2.0, step)
    crossings = []
    for turn in np.radians(np.arange(0.0, 180.0, 10.0)):
        across = np.array([math.cos(turn), math.sin(turn)])
        off = [~lawn[texels(f, line[tight, None] + t[None, :, None] * side)] for side in (across, -across)]
        crossings.append(sum(np.where(o.any(axis=1), t[np.argmax(o, axis=1)], t[-1]) for o in off))
    crossings = np.array(crossings)
    shortest = np.full(len(line), np.inf)
    shortest[tight] = crossings.min(axis=0)
    least = ndi.minimum_filter1d(shortest, 2 * int(LAWN_WIDE_M / 2 / spacing) + 1, mode="nearest")[tight]
    core = np.flatnonzero(shortest[tight] <= least + step / 2)
    nearest = core[np.argmin(np.abs(tight[:, None] - tight[core][None]), axis=1)]
    width[tight] = np.minimum(crossings[crossings.argmin(axis=0)[nearest], np.arange(len(tight))], LAWN_WIDE_M)
    return width


def narrowings(width, broad, step, join=2.0):
    """[(where, how long)] of each stretch of a way narrower than LAWN_WIDE_M. Two are one if they are less than `join`
    apart, or if nowhere between them is `broad`: that wide whichever way it is crossed, which the corner of a bend is not."""
    k = np.flatnonzero(width < LAWN_WIDE_M - 0.1)
    if not len(k):
        return []
    apart = [n for n in np.flatnonzero(np.diff(k) > 1)
             if (k[n + 1] - k[n]) * step > join + step / 2 and broad[k[n]:k[n + 1]].any()]
    runs = np.split(k, np.array(apart, int) + 1)
    return [(round(float(r[0]) * step, 1), round(float(r[-1] - r[0] + 1) * step, 1)) for r in runs]


def lawn_way(f, lawn, start, end, narrow=LAWN_NARROW_M, tries=20):
    """The way over a lawn nowhere under `narrow` wide that comes nearest both a start and an end, and of those the one whose
    longest stretch under LAWN_WIDE_M is shortest: a Lawn, or None. Each narrow place that is too long is closed in turn,
    to look for another way round it."""
    from scipy import ndimage as ndi
    fine, room = fine_lattice(f, lawn, [start, end])
    usable, step, best = room >= narrow / 2 - 1e-6, 0.1, None
    away = [np.hypot(fine["E"] - p[0], fine["N"] - p[1]) for p in (start, end)]
    reach = None
    for _ in range(tries):
        lab, n = ndi.label(usable, np.ones((3, 3), bool))
        if not n:
            break
        gaps = np.max([ndi.minimum(d, lab, np.arange(1, n + 1)) for d in away], axis=0)
        if reach is not None and gaps.min() > reach + 2.0:                      # closing that place cut the lawn in two
            break
        reach = float(gaps.min()) if reach is None else reach
        own, full = lab == int(np.argmin(gaps)) + 1, room >= LAWN_WIDE_M / 2 - 1e-6
        first, last = (np.unravel_index(_nearest_place(own, own & full, d, room), own.shape) for d in away)
        one = np.zeros(own.shape, bool)
        one[first] = True
        _, pred = search(fine, one, own, np.where(full, 1.0, 100.0))
        path = trace(fine, pred, np.ravel_multi_index(last, own.shape))
        ij = texels(fine, path)
        turns_at = np.flatnonzero(np.diff(full[ij].astype(int))) + 1
        parts = [pulled(fine, q, full) if full[texels(fine, q[:1])][0] else q for q in np.split(path, turns_at)]
        line = resampled(np.concatenate(parts), step)
        clear = room[texels(fine, line)]
        across, broad = lawn_width(f, lawn, line, clear, step), clear >= LAWN_WIDE_M / 2 - 1e-6
        found = Lawn(line, max(float(across.min()), float(2.0 * room[ij].min())), narrowings(across, broad, step),
                     np.array([_edge_square(f, lawn, path[k], room[ij][k], p) for k, p in ((0, start), (-1, end))]))
        longest = max((m for _, m in found.narrow), default=0.0)
        if best is None or longest < max((m for _, m in best.narrow), default=0.0):
            best = found
        if longest <= LAWN_NARROW_FOR_M:
            break
        where = next(a + m / 2 for a, m in found.narrow if m == longest)
        middle = line[min(int(where / step), len(line) - 1)]
        usable = usable & ~((np.hypot(fine["E"] - middle[0], fine["N"] - middle[1]) < 1.5) & ~full)
    return best


def _nearest_place(own, full, away, room):
    """The node of a lawn to start or end a way on: where a disc comes nearest the end, a wide one if it comes within a
    metre of as near."""
    edge = np.where(own, away - room, np.inf)
    wide = np.where(full, edge, np.inf)
    return int(np.argmin(wide if wide.min() <= edge.min() + 1.0 else edge))


def _edge_square(f, lawn, at, radius, towards):
    """The centre of the lawn square nearest a point, of those a disc on the lawn reaches."""
    near = np.argwhere(lawn & (np.hypot(f["E"] - at[0], f["N"] - at[1]) <= radius))
    pts = np.column_stack([f["E"][tuple(near.T)], f["N"][tuple(near.T)]])
    return pts[np.argmin(np.hypot(*(pts - np.asarray(towards)).T))]


def other_ground(f, a, b, allowed):
    """How many squares on the straight line between two points are not `allowed`."""
    i, j = texels(f, resampled(np.array([a, b]), 0.25))
    return len({(int(p), int(q)) for p, q in zip(i, j) if not allowed[p, q]})


def touches(f, square, ground):
    """Whether a square shares an edge with one of the given ground."""
    i, j = (int(v[0]) for v in texels(f, np.asarray(square)[None]))
    return bool(ground[max(i - 1, 0):i + 2, j].any() or ground[i, max(j - 1, 0):j + 2].any())


def climbs(z):
    """(all the climbing along a profile, its biggest rise from a low to a later high)."""
    return float(np.clip(np.diff(z), 0.0, None).sum()), float((z - np.minimum.accumulate(z)).max())


def castle_hut_lawn(world):
    f, foot, hut = _local(world), steps_foot(world), hut_front(world)
    lawn = (f["surface"] == LAWN) & open_ground(f) & ~on_street(f)
    paving = (f["surface"] == EARTH) | (f["road"] >= 0.5)
    for narrow in (LAWN_NARROW_M, 3.0, 2.0, 1.0):                                # if no lawn that wide joins them, how wide does?
        found = lawn_way(f, lawn, foot, hut, narrow)
        if found is not None and max(math.dist(foot, found.squares[0]), math.dist(hut, found.squares[1])) <= ARRIVE_M:
            break
    fall = ground_at(world, foot) - ground_at(world, hut)
    if found is None:
        none = ("narrowest_lawn", "longest_narrowing", "narrow_share", "forecourt", "hut_yard", "lawn_length", "total_climb",
                "biggest_climb", "steepest")
        return {**dict.fromkeys(none, 0.0), "fall_to_hut": fall, "other_ground_at_ends": 0}, {"inconclusive": "there is no lawn"}
    z, metres = heights(world, found.line), length(found.line)
    total, biggest = climbs(z)
    edge, last = found.squares
    others = other_ground(f, foot, edge, paving | lawn) + other_ground(f, last, hut, lawn | f["blocked"])
    others += not touches(f, edge, paving)
    middle = [found.line[min(int((a + m / 2) / 0.1), len(found.line) - 1)].tolist() for a, m in found.narrow]
    return ({"fall_to_hut": fall, "narrowest_lawn": found.narrowest,
             "longest_narrowing": max((m for _, m in found.narrow), default=0.0),
             "narrow_share": 100.0 * sum(m for _, m in found.narrow) / metres, "forecourt": math.dist(foot, edge),
             "hut_yard": math.dist(last, hut), "other_ground_at_ends": others, "lawn_length": metres, "total_climb": total,
             "biggest_climb": biggest, "steepest": 100.0 * float(np.abs(np.diff(z)[:-1]).max()) / 2.0},
            {"start": edge.tolist(), "end": last.tolist(), "lawn_falls": float(z[0] - z[-1]),
             "narrowings": [{"after": a, "for": m, "at": at} for (a, m), at in zip(found.narrow, middle)]})


def followed(path, on, width_at, texel):
    """(metres of a texel path that follow a path rather than cross it, metres on paths in all): each stretch on one, less
    CROSSING times that path's width there."""
    along = total = 0.0
    step = np.hypot(*np.diff(path, axis=0).T)
    k = 0
    while k < len(path):
        if not on[k]:
            k += 1
            continue
        end = k
        while end + 1 < len(path) and on[end + 1]:
            end += 1
        run = float(step[k:end].sum()) + texel
        total += run
        along += max(0.0, run - CROSSING * float(width_at[k:end + 1].max()))
        k = end + 1
    return along, total


def stadium_walk(world):
    from scipy import ndimage as ndi
    import mesh_source as ms
    f = _local(world)
    texel = float(f["grid"].texel_size()[0])
    labels, parts = ms.building_labels(world.data())
    stands = np.isin(labels, [c["id"] for c in parts if c["kind"] == "stands"])
    if not stands.any():
        return {"along_paths": 0.0, "walk_length": 0.0, "on_paths": 0.0}, {"inconclusive": "no stands are mapped"}
    paths = on_street(f)
    grass = np.isin(f["surface"], OPEN_CLASSES) & ~paths
    passable = (grass | paths) & ~f["blocked"] & (f["water"] <= 0.0) & (f["trees"] < OPEN_TREES)
    beside = lambda mask: ndi.distance_transform_edt(~mask) * texel <= BESIDE_M
    found = way(f, beside(stands) & grass & passable, beside(forest(world)[0]) & grass & passable, passable,
                np.where(paths, OFF_GRASS_COST, 1.0))
    if found is None:
        return {"along_paths": 0.0, "walk_length": 0.0, "on_paths": 0.0}, {
            "inconclusive": "no such walk joins the stands to the Forest"}
    at = texels(f, found.path)
    width = (2.0 * ndi.distance_transform_edt(paths) - 1.0) * texel
    along, total = followed(found.path, paths[at], width[at], texel)
    return ({"along_paths": along, "walk_length": length(found.line), "on_paths": total},
            {"start": found.path[0].tolist(), "end": found.path[-1].tolist()})


# ---------------------------------------------------------------- the hut's windows and the Willow's knot
def spans(intervals):
    """Overlapping or touching (low, high) intervals joined."""
    out = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1] + 1e-3:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def placed(width, pupil, reveal, lean):
    """How many pupils stand in one rank at a window: (places from its left edge). In plan, from the glass inwards: each
    head is an ellipse within the opening with its nose at the glass, each body one as wide as the pupil with its chest `lean` behind the
    nose, and the wall either side of the opening runs `reveal` in from the glass. Heads and bodies keep clear of the wall
    and bodies of each other."""
    import shapely
    from shapely import affinity
    disc = shapely.Point(0.0, 0.0).buffer(1.0, 32)
    head = affinity.translate(affinity.scale(disc, HEAD_M[0] / 2, HEAD_M[1] / 2), 0.0, HEAD_M[1] / 2)
    body = affinity.translate(affinity.scale(disc, pupil / 2, BODY_DEEP_M / 2), 0.0, lean + BODY_DEEP_M / 2)
    walls = [shapely.box(-1.0, -0.2, 0.0, reveal), shapely.box(width, -0.2, width + 1.0, reveal)]
    apart = lambda a, b: a.intersection(b).area < 1e-7

    def stands(x):
        return HEAD_M[0] / 2 <= x <= width - HEAD_M[0] / 2 and all(apart(affinity.translate(part, x), wall) for part in (head, body) for wall in walls)

    first = next((x for x in np.arange(0.0, width / 2 + 1e-9, 0.001) if stands(x)), None)
    if first is None:
        return []
    for n in range(int(width / pupil) + 2, 0, -1):
        at = np.linspace(first, width - first, n) if n > 1 else np.array([width / 2])
        if all(stands(x) for x in at) and all(apart(affinity.translate(body, a), affinity.translate(body, b))
                                              for a, b in zip(at, at[1:])):
            return at.tolist()
    return []


def window_crowd(world):
    import mesh_grounds
    tris, attr, normal = world.payload_part("hut")
    centre, _, _, front, right, _ = world.hut_frame(tris, attr, normal)
    glass = tris[np.all(attr == mesh_grounds.GLASS, axis=1)]
    u, w = (glass[..., [0, 2]] - centre) @ right, (glass[..., [0, 2]] - centre) @ front
    windows = [(side, *s) for side in (-1.0, 1.0)
               for s in spans(zip(u.min(axis=1)[np.sign(w.mean(axis=1)) == side], u.max(axis=1)[np.sign(w.mean(axis=1)) == side]))]
    widths = [hi - lo for _, lo, hi in windows]
    count = lambda lean: [min(sum(len(placed(v, p, r, lean)) for v in widths) for r in REVEAL_M) for p in PUPIL_M]
    upright, leaning = count(0.0), count(LEAN_M)
    return ({"fewest_faces": min(leaning), "most_faces": max(leaning), "fewest_upright": min(upright),
             "windows": len(windows), "narrowest_window": float(min(widths, default=0.0))},
            {"upright_at_each_width": {f"{p:.3f}": n for p, n in zip(PUPIL_M, upright)},
             "leaning_at_each_width": {f"{p:.3f}": n for p, n in zip(PUPIL_M, leaning)},
             "leaning_places_at_0.45": [np.round(placed(v, PUPIL_M[-1], REVEAL_M[-1], LEAN_M), 3).tolist() for v in widths]})


def clear_stances(tris, knot, outward, ground, hits):
    """(clear, tried): stances from which a straight BRANCH_M branch, held at each hand height and from each side of the
    knot it faces, touches the knot with nothing of `tris` or the ground in the branch's way or where the body stands.
    `hits` is assets_testing.segment_hits, `ground` gives heights at (east, north)."""
    facing = math.atan2(outward[2], outward[0])
    starts, tips, feet = [], [], []
    for turn in np.radians(np.arange(-85.0, 86.0, 5.0)):
        d = np.array([math.cos(facing + turn), math.sin(facing + turn)])
        for hand in HAND_M:
            run = BRANCH_M
            for _ in range(4):                              # the ground, and so the hand, depends on how far off it is
                at = knot[[0, 2]] + d * run
                y = float(ground(*at[:, None])[0]) + hand
                run = math.sqrt(max(BRANCH_M ** 2 - (y - knot[1]) ** 2, 0.0))
            starts.append([at[0], y, at[1]])
            tips.append(knot)
            feet.append(at + d * BODY_BEHIND_M)
    starts, tips, feet = np.array(starts), np.array(tips), np.array(feet)
    dirs = (tips - starts) / np.linalg.norm(tips - starts, axis=1, keepdims=True)
    side = np.cross(dirs, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, dirs)
    blocked = hits(starts, dirs, BRANCH_M - 0.01, tris)
    for off in (side, -side, up, -up):                      # its thickness, but for the last 10 cm at the knot
        blocked |= hits(starts + BRANCH_R * off, dirs, BRANCH_M - 0.10, tris)
    s = np.linspace(0.0, BRANCH_M - 0.10, 60)
    along = starts[:, None] + s[None, :, None] * dirs[:, None]
    blocked |= (along[..., 1] - BRANCH_R <= ground(along[..., 0].ravel(), along[..., 2].ravel()).reshape(along.shape[:2])).any(axis=1)
    y = ground(feet[:, 0], feet[:, 1])
    for h in np.arange(0.05, BODY_M, 0.15):                 # the body: lines across it, from just over the ground up
        for a in np.arange(3) * math.pi / 3:
            free = np.flatnonzero(~blocked)
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            across = np.column_stack([feet[free, 0], y[free] + h, feet[free, 1]]) - BODY_R * d
            blocked[free] = hits(across, np.tile(d, (len(free), 1)), 2 * BODY_R, tris)
    return int((~blocked).sum()), len(blocked)


def willow_knot(world):
    import mesh_willow
    tris, attr, normal = world.payload_part("willow")
    eye = np.all(attr == mesh_willow.KNOT, axis=1)
    knot = tris[eye].reshape(-1, 3).mean(axis=0)
    outward = normal[eye].mean(axis=0)
    ground = lambda x, z: world.page_ground()(x, z)[0]
    near = (np.hypot(*(tris.mean(axis=1)[:, [0, 2]] - knot[[0, 2]]).T) < BRANCH_M + 2.0) & ~eye
    clear, tried = clear_stances(tris[near], knot, outward, ground, world.segment_hits)
    return ({"clear_stances": clear, "stances_tried": tried, "knot_height": float(knot[1] - ground_at(world, knot[[0, 2]]))},
            {"knot": knot.tolist()})


def bed_fits(length_in, depth_in, doors, bed=BED_M):
    """(room past the bed's end, room between it and the way through) with a bed laid along the side wall of the room beside
    a clear way between two doors: `doors` is the (low, high) of that way along the inside length, measured from the wall
    the bed stands by."""
    return depth_in - max(bed), doors[0] - min(bed)


def cabin_bed(world):
    import mesh_grounds
    tris, attr, normal = world.payload_part("hut")
    centre, width, depth, front, right, floor = world.hut_frame(tris, attr, normal)
    u, w = (tris[..., [0, 2]] - centre) @ right, (tris[..., [0, 2]] - centre) @ front
    door = (np.all(attr == mesh_grounds.PLANKS, axis=1) & (np.abs(normal[:, [0, 2]] @ front) > 0.95)
            & (np.abs(np.abs(w.mean(axis=1)) - depth / 2) < 0.4))
    pipe = np.all(attr == mesh_grounds.IRON, axis=1) & (tris[..., 1].min(axis=1) > floor + 4.0)
    side = -math.copysign(1.0, float(u[pipe].mean())) if pipe.any() else 1.0        # away from the stovepipe
    inside = width - 2 * HUT_WALL_M, depth - 2 * HUT_WALL_M
    from_wall = inside[0] / 2 - side * u[door]
    way_through = float(from_wall.min()), float(from_wall.max())
    along, across = bed_fits(*inside, way_through)
    return ({"spare_along": along, "spare_across": across, "floor_left": inside[0] * inside[1] - BED_M[0] * BED_M[1],
             "floor_length": inside[0], "floor_depth": inside[1], "door_width": way_through[1] - way_through[0]},
            {"doors": len(np.unique(np.sign(w[door].mean(axis=1)))), "side": "right" if side > 0 else "left"})


# ---------------------------------------------------------------- goals and towers
def goal_heights(world):
    import mesh_grounds
    tris, attr, _ = world.payload_part("pitch")
    pitch = mesh_grounds.pitch_layout(world.data()["meta"]["pitch"])
    gold = tris[np.all(attr == mesh_grounds.GOLD, axis=1)].reshape(-1, 3)
    part = clusters(gold[:, [0, 2]])
    goals = [g for g in (gold[part == k] for k in np.unique(part)) if np.ptp(g[:, 1]) > 5.0]
    if not goals:
        return {"lowest_goal": 0.0, "highest_goal": 0.0, "ends_with_goals": 0, "goals": 0}, {}
    feet = [g[:, [0, 2]].mean(axis=0) for g in goals]
    tops = [float(g[:, 1].max()) - ground_at(world, at) for g, at in zip(goals, feet)]
    ends = {float(np.sign((at - pitch.c) @ pitch.along)) for at in feet}
    return ({"lowest_goal": min(tops), "highest_goal": max(tops), "ends_with_goals": len(ends), "goals": len(goals)},
            {"tops": tops})


def tower_tops(points, towers):
    """The highest of the points (n, 3) within each tower's radius (x, z, r), or None where there is none."""
    out = []
    for x, z, r in towers:
        inside = np.hypot(points[:, 0] - x, points[:, 2] - z) <= r
        out.append(float(points[inside, 1].max()) if inside.any() else None)
    return out


def highest_apart(points, circles, margin):
    """The highest of the points (n, 3) lying more than `margin` outside every circle (x, z, r)."""
    out = np.all([np.hypot(points[:, 0] - x, points[:, 2] - z) > r + margin for x, z, r in circles], axis=0)
    return points[out][np.argmax(points[out, 1])]


def three_towers(world):
    meta = world.data()["meta"]
    towers = [t[:3] for t in meta["towers"]]
    named = {k: min(towers, key=lambda t: math.dist(t[:2], meta["named"][k])) for k in ("RT", "AT", "GT")}
    points = world.payload_part("castle")[0].reshape(-1, 3)
    tops = tower_tops(points, named.values())
    if None in tops:
        raise ValueError("a named tower has no masonry in the built castle")
    platform = world.levels()["platform"]
    rest = highest_apart(points, named.values(), TOWER_APART_M)
    three = dict(zip(named, (t - platform for t in tops)))
    return ({"lowest_named_above_others": min(tops) - float(rest[1]), "ravenclaw": three["RT"], "astronomy": three["AT"],
             "gryffindor": three["GT"], "highest_other": float(rest[1]) - platform}, {"highest_other_at": rest[[0, 2]].tolist()})


def ravenclaw_side(world):
    x = world.payload_part("castle")[0][:, :, 0]
    west, east = float(x.min()), float(x.max())
    return ({"from_west_end": 100.0 * (world.data()["meta"]["named"]["RT"][0] - west) / (east - west)},
            {"west": west, "east": east})


# ---------------------------------------------------------------- the lake's shallows and the skyline
def _reaches(s, depth, level):
    """How far out each way in first reaches a depth, between samples, or nan."""
    deep = depth >= level
    k = np.argmax(deep, axis=1)
    rows = np.arange(len(depth))
    before = np.maximum(k - 1, 0)
    a, b = depth[rows, before], depth[rows, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(b > a, (level - a) / (b - a), 1.0)
    return np.where(deep.any(axis=1), s[before] + t * (s[k] - s[before]), np.nan)


def ways_in(s, depth, stony):
    """For each way out from the shore (distances s, depths and whether the bed is stony at each): (metres waded from the
    water's edge to waist depth, nan unless the bed falls all the way, nowhere steeper than WALK_GRADE, and then goes
    deeper; metres of stony shelf from knee to waist depth, nan likewise)."""
    edge, knee, waist, deeper = (_reaches(s, depth, d) for d in (1e-6, KNEE_M, WAIST_M, DEEPER_M))
    step = s[1] - s[0]
    rise = np.diff(depth, axis=1)
    with np.errstate(invalid="ignore"):
        wading = (s[None, :] >= edge[:, None] - step) & (s[None, :] < waist[:, None])
        between = (s[None, :] >= knee[:, None]) & (s[None, :] <= waist[:, None])
        good = (np.isfinite(deeper) & ~((rise < -0.02) & wading[:, :-1]).any(axis=1)
                & ~((rise > WALK_GRADE * step) & wading[:, :-1]).any(axis=1))
    return np.where(good, waist - edge, np.nan), np.where(good & (stony | ~between).all(axis=1), waist - knee, np.nan)


def lake_wading(world):
    places, s, depth, stony = shore_depths(world)
    wade, _ = ways_in(s, depth, stony)
    if np.isnan(wade).all():
        return {"wading_places": 0, "places_tried": len(places), "gentlest_to_waist": 0.0}, {}
    k = int(np.nanargmax(wade))
    return ({"wading_places": int(np.isfinite(wade).sum()), "places_tried": len(places), "gentlest_to_waist": float(wade[k])},
            {"at": places[k].tolist()})


def lake_shallows(world):
    places, s, depth, stony = shore_depths(world)
    wade, shelf = ways_in(s, depth, stony)
    deepest = float(np.where(stony & np.isfinite(wade)[:, None], depth, 0.0).max())
    if np.isnan(shelf).all():
        return {"widest_shelf": 0.0, "stony_places": 0, "deepest_shingle": deepest}, {}
    k = int(np.nanargmax(shelf))
    return ({"widest_shelf": float(shelf[k]), "stony_places": int((np.nan_to_num(shelf) >= 2.0).sum()),
             "deepest_shingle": deepest},
            {"at": places[k].tolist()})


def swims_out(s, depth, level=SWIM_M, shoal=SHOAL_M, from_bank=BANK_REACH_M):
    """For each way out from the shore, metres to where the water is `level` deep, or nan: it must start within `from_bank`
    of the bank, stay in the water and never get shallower by more than `shoal` on the way."""
    out = _reaches(s, depth, level)
    edge = _reaches(s, depth, 1e-6)
    with np.errstate(invalid="ignore"):
        swum = (s[None, :] >= edge[:, None]) & (s[None, :] <= out[:, None])
        shoals = ((np.maximum.accumulate(depth, axis=1) - depth) > shoal) & swum
        dry = (depth <= 0.0) & (s[None, :] > edge[:, None] + s[1]) & swum
        good = np.isfinite(out) & (edge <= from_bank) & ~shoals.any(axis=1) & ~dry.any(axis=1)
    return np.where(good, out - edge, np.nan)


def swimming_depth(world):
    from scipy import ndimage as ndi
    f = _local(world)
    lab, _ = ndi.label(lake_water(world), np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    if not sizes.any():
        return {"deepest_connected": 0.0, "ways_out": 0, "places_tried": 0, "nearest_3_m": 0.0}, {}
    places, s, depth, _ = shore_depths(world, SWIM_REACH_M)
    out = swims_out(s, depth)
    k = int(np.nanargmin(out)) if np.isfinite(out).any() else None
    return ({"deepest_connected": float(f["water"][lab == int(np.argmax(sizes))].max()), "ways_out": int(np.isfinite(out).sum()),
             "places_tried": len(places), "nearest_3_m": float(out[k]) if k is not None else 0.0},
            {"at": places[k].tolist()} if k is not None else {})


def surface_points(tris, step=HULL_STEP_M):
    """Points on every triangle (n, 3, 3), its corners included, no more than `step` apart."""
    out = []
    longest = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
    pieces = np.maximum(1, np.ceil(longest / step)).astype(int)
    for n in np.unique(pieces):
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        a, b = a[a + b <= n] / n, b[a + b <= n] / n
        out.append(np.einsum("kc,tcx->tkx", np.column_stack([1 - a - b, a, b]), tris[pieces == n]).reshape(-1, 3))
    return np.concatenate(out)


def deepens_again(depth):
    """The most a depth profile grows again after its shallowest place so far."""
    return float((depth - np.minimum.accumulate(depth)).max())


def ship_anchorage(world):
    import mesh_transport
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    f, lake = _local(world), float(world.data()["meta"]["lake"])
    tris, attr, _ = world.payload_part("ship")
    hull = tris[np.all(attr == mesh_transport.HULL, axis=1)]
    hull = surface_points(hull[hull[..., 1].min(axis=1) < lake])
    hull = hull[hull[:, 1] <= lake]
    page = world.page_ground()
    clearance = hull[:, 1] - page(hull[:, 0], hull[:, 2])[0]
    k = int(np.argmin(clearance))
    dry = open_ground(f) & (f["water"] <= 0.0)
    from_steps = np.isfinite(_routes(f, steps_foot(world), dry, np, grade=WALK_GRADE)[1]).reshape(dry.shape)
    texel = float(f["grid"].texel_size()[0])
    bank = from_steps & (ndi.distance_transform_edt(~lake_water(world)) * texel <= BANK_REACH_M)
    observed = {"least_clearance": float(clearance[k]), "draught": lake - float(hull[:, 1].min()), "deepens_again": 0.0,
                "distance_to_bank": 0.0, "depth_beside_ship": 0.0}
    if not bank.any():
        return observed, {"inconclusive": "no bank can be reached on foot from the castle steps"}
    waterline = hull[hull[:, 1] >= lake - HULL_STEP_M][:, [0, 2]]
    banks = np.column_stack([f["E"][bank], f["N"][bank]])
    d, i = cKDTree(banks).query(waterline)
    a = int(np.argmin(d))
    way_in = resampled(np.array([waterline[a], banks[i[a]]]), 0.5)
    depth = np.maximum(page(way_in[:, 0], way_in[:, 1])[1], 0.0)
    observed.update(deepens_again=deepens_again(depth), distance_to_bank=float(d[a]), depth_beside_ship=float(depth[0]))
    extra = {"least_clearance_at": hull[k].tolist(), "from_hull": waterline[a].tolist(), "to_bank": banks[i[a]].tolist(),
             "depths_to_bank": np.round(depth[::4], 2).tolist()}
    return observed, extra


def bearings_between(a, b):
    """Every whole degree on the shorter way round from bearing a to bearing b, both ends included."""
    turn = (b - a + 180.0) % 360.0 - 180.0
    lo, hi = sorted((a, a + turn))
    return np.arange(math.floor(lo), math.ceil(hi) + 1) % 360


def high_ground(world):
    """The skyline all round from the castle's top, and its lowest where the modelled railway leaves: between the bearing
    of its last point and its own heading there."""
    import mesh_source
    import railway
    pts = world.payload_part("castle")[0].reshape(-1, 3)
    eye = pts[np.argmax(pts[:, 1])]
    page = world.page_ground()
    up = skyline(lambda x, z: page(x, z)[0], eye, np.arange(360.0), np.arange(RISE_FROM_M, RISE_TO_M + 1.0, 50.0))
    main = railway.alignment(world.scene(), world.data()["meta"], mesh_source.load_georef()).main
    last = main.xz[-1]
    leaves = math.degrees(math.atan2(*(last - eye[[0, 2]]))) % 360.0
    heads = math.degrees(math.atan2(*railway.tangent_at(main.xz, main.s[-1] - 3.0))) % 360.0
    ahead = bearings_between(leaves, heads)
    return ({"lowest_skyline_ahead": float(up[ahead].min()), "railway_leaves_at": leaves, "railway_heads": heads,
             "railway_end_distance": math.dist(last, eye[[0, 2]]), "hidden_bearings": float(100.0 * (up >= RISE_DEG).mean())},
            {"eye": eye.tolist(), "railway_end": last.tolist(), "skyline_ahead": dict(zip(ahead.tolist(), up[ahead].round(2).tolist())),
             "open_bearings": np.flatnonzero(up < RISE_DEG).tolist()})


PROCEDURES = {E.RISE_MEASUREMENT: gates_hut_walk, E.TEA_WALK_MEASUREMENT: castle_hut_walk,
              E.DRIVE_END_MEASUREMENT: drive_end, E.STATION_LANE_MEASUREMENT: station_lane,
              E.LAKESIDE_SLOPE_MEASUREMENT: lakeside_slope, E.CASTLE_LAWNS_MEASUREMENT: castle_lawns,
              E.STADIUM_WALK_MEASUREMENT: stadium_walk, E.WINDOW_CROWD_MEASUREMENT: window_crowd,
              E.WILLOW_KNOT_MEASUREMENT: willow_knot, E.GOALS_MEASUREMENT: goal_heights,
              E.THREE_TOWERS_MEASUREMENT: three_towers, E.RAVENCLAW_MEASUREMENT: ravenclaw_side,
              E.WADING_MEASUREMENT: lake_wading, E.SHALLOWS_MEASUREMENT: lake_shallows,
              E.HIGH_GROUND_MEASUREMENT: high_ground, E.CASTLE_HUT_LAWN_MEASUREMENT: castle_hut_lawn,
              E.SWIM_DEPTH_MEASUREMENT: swimming_depth, E.ANCHORAGE_MEASUREMENT: ship_anchorage, E.BED_MEASUREMENT: cabin_bed}
