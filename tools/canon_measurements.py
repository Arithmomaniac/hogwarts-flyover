"""Re-execute bounded canon measurements against the geometry embedded in the current page.

    python -X utf8 -m tools.canon_measurements                       # all of them, into build/canon/measurements.json
    python -X utf8 -m tools.canon_measurements --only PROCEDURE ...  # print some; writes nothing
    python -X utf8 -m tools.canon_measurements --fix                 # record new conditions, before measuring

Each procedure measures one requirement's accepted condition (tools/canon_evidence.MEASUREMENTS has its thresholds,
coverage and limitations), which must be on record in tools/canon_conditions.json before it runs. The procedures here and
in the canon_measure_*.py files beside this one each return (observed values, details)
for the decoded world, assets_testing. None changes the requirement or uses a historical result as an observation.
"""
import argparse
import concurrent.futures
import datetime
import importlib.metadata
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from tools import (canon, canon_evidence as E, canon_measure_drive, canon_measure_forest, canon_measure_grounds,
                   canon_measure_outlook, canon_measure_parts, canon_measure_paths, canon_measure_shore,
                   canon_measure_views, canon_measure_village, locks)
from tools.canon_ground import (BANK_LOW_M, BANK_REACH_M, LAWN, OPEN_CLASSES, OPEN_TREES, SHINGLE, WALK_GRADE, _arrived,
                                _castle_steps_foot, _local, _patch, _path_length_in, _routes, _trace, _walk, lawn_across, village)
from tools.paths import BUILD, PAGE, ROOT, page_tag, write_atomic

SHIP_REACH_M = 30.0
ROAD_SNAP_M = 8.0                   # the road must pass this near the point just outside the gates
ROAD_GAP_TEXELS = 2                 # a road may break for at most this many texels on each side (about 4 m)
SHIP_STEP_M = 0.5


def hut_shell(world):
    import mesh_grounds
    tris, attr, normal = world.payload_part("hut")
    _, _, _, front, right, floor = world.hut_frame(tris, attr, normal)
    walls = np.all(attr == mesh_grounds.WEATHERBOARD, axis=1)
    heights = tris[:, :, 1] - floor
    sides = walls & (np.abs(normal[:, [0, 2]] @ right) > 0.95)
    gables = walls & (np.abs(normal[:, [0, 2]] @ front) > 0.95)
    return {"ridge_above_floor": float(heights[gables].max()), "eaves_above_floor": float(heights[sides].max())}, {}


def shack_above_village(world):
    """Floors as the village tests take them (mesh_village.floor_level): the highest ground along a building's front."""
    import mesh_village as mv
    built = village(world)
    scene = built.scene
    units = [u for cid in sorted(built.units) for u in built.units[cid]]
    (shack,) = [u for u in units if u.asset == "shrieking-shack"]
    floor = {id(u): mv.floor_level(scene, u) for u in units}
    others = [floor[id(u)] for u in units if u is not shack]
    inn = [floor[id(u)] for u in units if u.asset == "three-broomsticks"]
    if not inn:
        raise ValueError("no Three Broomsticks in the built village")
    observed = {"above_highest_other_building": floor[id(shack)] - max(others),
                "above_three_broomsticks": floor[id(shack)] - max(inn)}
    return observed, {"buildings": len(units)}


def ship_plank_gap(world):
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
RING_M = (170.0, 196.0)
LAWN_M2 = 1600.0


def london_bearing(world):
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


def vegetable_hollow(world):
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


def greenhouse_approaches(world):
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


def castle_descent(world):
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


def hut_open_ring(world):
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


def flying_lawn(world):
    """The largest open, nearly level lawn across from the Forest (canon_ground.lawn_across), as the side of a square of its
    area."""
    _, details = lawn_across(world)
    return {"largest_side": math.sqrt(details.get("area_m2", 0.0))}, details


def village_road_climb(world):
    """The mapped road from where it leaves the High Street (the High Street point the cheapest road-keeping path from
    the gates reaches first) to just outside the gates, its ground every 2 m; and the castle platform against the
    highest ground along the High Street."""
    import grounds_grade
    f = _local(world)
    high = village(world).streets.high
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


PROCEDURES = {E.HUT_MEASUREMENT: hut_shell, E.SHACK_MEASUREMENT: shack_above_village, E.SHIP_MEASUREMENT: ship_plank_gap,
              E.LONDON_MEASUREMENT: london_bearing, E.HOLLOW_MEASUREMENT: vegetable_hollow,
              E.APPROACH_MEASUREMENT: greenhouse_approaches, E.DESCENT_MEASUREMENT: castle_descent,
              E.RING_MEASUREMENT: hut_open_ring, E.LAWN_MEASUREMENT: flying_lawn, E.ROAD_MEASUREMENT: village_road_climb,
              **canon_measure_village.PROCEDURES, **canon_measure_grounds.PROCEDURES, **canon_measure_forest.PROCEDURES,
              **canon_measure_drive.PROCEDURES, **canon_measure_views.PROCEDURES, **canon_measure_parts.PROCEDURES,
              **canon_measure_shore.PROCEDURES, **canon_measure_paths.PROCEDURES, **canon_measure_outlook.PROCEDURES}
CONDITIONS = ROOT / "tools" / "canon_conditions.json"


def fix_conditions(refix=(), path=CONDITIONS):
    """Record each policy's condition and the time it was fixed. A condition already on record stays as it is, and one
    that has since changed is refused unless `refix` gives (procedure, reason), which keeps the earlier one beside it."""
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": 1, "procedures": {}}
    reasons, known = dict(refix), record["procedures"]
    if unknown := set(reasons) - set(E.MEASUREMENTS):
        raise ValueError("no such procedure: " + ", ".join(sorted(unknown)))
    for procedure, policy in E.MEASUREMENTS.items():
        entry = {"condition_key": E.condition_key(policy), "fixed": utc_now(),
                 **{k: policy[k] for k in ("row", "conditions", "uncertainty_m", "known_before") if k in policy}}
        old = known.get(procedure)
        if old and old["condition_key"] == entry["condition_key"]:
            continue
        if old:
            if not reasons.get(procedure):
                raise ValueError(f"{procedure}: its condition changed after it was fixed; use --refix {procedure} REASON")
            earlier = old.pop("earlier", [])
            entry["earlier"] = earlier + [dict(old, replaced_because=reasons[procedure])]
        known[procedure] = entry
    write_atomic(path, (json.dumps(record, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return record


def require_fixed(procedure, path=CONDITIONS):
    """Refuse to measure against a condition that was not fixed first."""
    known = json.loads(path.read_text(encoding="utf-8"))["procedures"] if path.exists() else {}
    if known.get(procedure, {}).get("condition_key") != E.condition_key(E.MEASUREMENTS[procedure]):
        raise ValueError(f"{procedure}: fix its condition before measuring (python -X utf8 -m tools.canon_measurements --fix)")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def plain(value):
    """A procedure's values as JSON keeps them: numpy's own numbers as Python's."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def run_one(procedure):
    """One procedure's plain (observed values, details) and the seconds it took."""
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world

    began = time.perf_counter()
    observed, extra = map(plain, PROCEDURES[procedure](world))
    return observed, extra, time.perf_counter() - began


def run_all(wanted, jobs):
    """run_one() for each in turn, or in `jobs` processes that take a few neighbours each, which share much of the scene."""
    if jobs <= 1:
        yield from map(run_one, wanted)
        return
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        yield from pool.map(run_one, wanted, chunksize=3)


def measure(only=(), jobs=1):
    """Run every procedure (or only those named) and return the records; prints each one's time and outcome."""
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world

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
    if unknown := set(only) - set(PROCEDURES):
        raise ValueError("no such procedure: " + ", ".join(sorted(unknown)))
    rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
    records, wanted = {}, [p for p in PROCEDURES if not only or p in only]
    for procedure in wanted:
        row = rows[E.MEASUREMENTS[procedure]["row"]]
        if E.measurement_key(row) != E.MEASUREMENTS[procedure]["requirement_key"]:
            raise ValueError(f"{row['id']}: requirement changed; review this procedure before requalifying it")
        require_fixed(procedure)
    for procedure, (observed, extra, seconds) in zip(wanted, run_all(wanted, jobs)):
        policy = E.MEASUREMENTS[procedure]
        row = rows[policy["row"]]
        record = {"version": E.MEASUREMENT_VERSION, "procedure": procedure, "row": row["id"],
                  "requirement_key": E.measurement_key(row), "page_hash": page_hash, "inputs": inputs,
                  "observed": observed, "units": "m", **({"other_units": policy["units"]} if policy.get("units") else {}),
                  "executed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "runtime": {"python": platform.python_version(),
                              "packages": {name: importlib.metadata.version(name)
                                           for name in ("numpy", "scipy", "shapely", "wasmtime")}}}
        if clash := set(extra) & set(record):
            raise ValueError(f"{procedure}: its details would overwrite the record's own {', '.join(sorted(clash))}")
        record.update(extra)
        state = E.measurement_state(row, record, page_hash, inputs)
        records[row["id"]] = record
        print(f"{seconds:6.1f} s  {state['outcome']:18} {procedure}  {json.dumps(observed)}"
              + (f"  [{record['inconclusive']}]" if record.get("inconclusive") else ""), flush=True)
    if inputs != E.measurement_inputs(ROOT) or page_hash != page_tag():
        raise ValueError("Scene or procedure inputs changed during measurement; no records were published")
    return {"version": E.MEASUREMENT_VERSION, "rows": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=BUILD / "canon" / "measurements.json")
    parser.add_argument("--only", nargs="+", default=[], metavar="PROCEDURE", help="run these and print them; writes nothing")
    parser.add_argument("--fix", action="store_true", help="record every new condition before anything is measured against it")
    parser.add_argument("--refix", nargs=2, action="append", default=[], metavar=("PROCEDURE", "REASON"),
                        help="record a changed condition, keeping the earlier one and the reason beside it")
    parser.add_argument("--jobs", type=int, default=1, help="processes to share the work between (default 1)")
    args = parser.parse_args(argv)
    if args.fix or args.refix:
        print(f"{len(fix_conditions(args.refix)['procedures'])} conditions on record in {CONDITIONS}")
        return 0
    with locks.heavy("measuring canon residuals"):
        result = measure(args.only, args.jobs)
    if args.only:
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
