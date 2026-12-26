"""The castle drive's measurement procedure (tools/canon_measurements.py runs it): its middle line, width and curves."""
import numpy as np

from tools import canon_evidence as E
from tools.canon_ground import EARTH, STREET_GAP_M, _local, gates, ground_at, heights, length, resampled, steps_foot, street_way

HALF_LOOK_M = 12.0                      # how far to either side of its line a road's edges are looked for
SMOOTH_M = 2.0                          # the middle line is smoothed over this along it
REACH_M = 10                            # curves are read over this either side of a point
COUNTER_TURN_DEG = 4.0                  # turning back by no more than this is the grid's noise (DriveTests)
OPENING_M, ALONG_M = 1.5, 30            # an edge this far beyond its own median over this much of the road is a side opening
INSIDE_GATES_M = 5.0
PAVED = 0.5                             # road density from which the build paves the ground (build_final.py)
# a turning loop's grass: more than a speck in its ink (grounds_grade.SPECK_M2) and less than a field
ISLAND_M2 = 40.0, 5000.0
WIDE_ENOUGH_M = 6.1                     # sweeping-drive-26dec: White Hound's 20 ft


def across(density, line, half=HALF_LOOK_M, step=0.05):
    """Where a road's edges lie either side of a line, in metres to its left and right at each point: where its density,
    read across the line, first falls below a half. `density` gives it at (east, north)."""
    along = np.gradient(line, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    left = np.column_stack([-along[:, 1], along[:, 0]])
    s = np.arange(0.0, half, step)
    edges = []
    for side in (left, -left):
        at = line[:, None] + s[None, :, None] * side[:, None]
        off = density(at[..., 0], at[..., 1]) < 0.5
        edges.append(np.where(off.any(axis=1), s[np.argmax(off, axis=1)], half))
    return edges[0], edges[1], left


def through(edge):
    """One side's edge with the openings of side roads closed: where it lies farther out than its own running median."""
    from scipy import ndimage as ndi
    usual = ndi.median_filter(edge, size=2 * (ALONG_M // 2) + 1, mode="nearest")
    return np.where(edge > usual + OPENING_M, usual, edge)


def middle_line(density, path, passes=8):
    """A road's middle line, a point about every metre, from any path along it: (line, width at each point). The line keeps
    to the road it follows past side roads; the width is the open width, side roads included."""
    from scipy import ndimage as ndi
    line = resampled(path, 1.0)
    for _ in range(passes):
        line = np.column_stack([ndi.gaussian_filter1d(line[:, k], SMOOTH_M, mode="nearest") for k in (0, 1)])
        line = resampled(line, 1.0)
        a, b, left = across(density, line)
        line = line + ((through(a) - through(b)) / 2)[:, None] * left
    line = resampled(np.column_stack([ndi.gaussian_filter1d(line[:, k], SMOOTH_M, mode="nearest") for k in (0, 1)]), 1.0)
    a, b, _ = across(density, line)
    return line, a + b


def bend_radii(line, reach=REACH_M):
    """The radius of the circle through each point of a line and those `reach` metres either side of it along it."""
    a, b, c = line[:-2 * reach], line[reach:-reach], line[2 * reach:]
    twice_area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    sides = np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1) * np.linalg.norm(c - a, axis=1)
    return sides / np.maximum(2.0 * twice_area, 1e-9)


def headings(line, reach=REACH_M):
    """The line's heading over `reach` metres either side of each point, in unbroken degrees."""
    d = line[2 * reach:] - line[:-2 * reach]
    return np.degrees(np.unwrap(np.arctan2(d[:, 0], d[:, 1])))


def sustained_turn(heading, counter=COUNTER_TURN_DEG):
    """The largest turn that keeps going the same way: (degrees, first index, last index), a stretch in which the heading
    never turns back by more than `counter`."""
    best = (0.0, 0, 0)
    for way in (1.0, -1.0):
        h = way * np.asarray(heading, float)
        start = top = 0
        for k in range(len(h)):
            if h[k] < h[top] - counter or h[k] < h[start]:      # turned back, or a better place to start from
                start = top = k
            elif h[k] > h[top]:
                top = k
            if h[top] - h[start] > best[0]:
                best = (float(h[top] - h[start]), start, top)
    return best


def island(f, at):
    """The grass of the turning loop nearest a point, enclosed by paving: (its points, area), or None."""
    from scipy import ndimage as ndi
    lab, n = ndi.label((f["road"] < PAVED) & (f["surface"] != EARTH))
    outer = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    area = np.bincount(lab.ravel(), minlength=n + 1) * float(np.prod(f["grid"].texel_size()))
    inner = np.setdiff1d(np.flatnonzero((area >= ISLAND_M2[0]) & (area <= ISLAND_M2[1])), np.append(outer, 0))
    if not len(inner):
        return None
    away = np.where(np.isin(lab, inner), np.hypot(f["E"] - at[0], f["N"] - at[1]), np.inf)
    own = lab == lab.flat[int(np.argmin(away))]
    return np.column_stack([f["E"][own], f["N"][own]]), float(area[lab[own][0]])


def tested_line(f, path, grass):
    """(middle line, width at each point) of the drive along a path from the gates, up to one drive's width before the
    grass island its loop goes round."""
    import mesh_source as ms
    from scipy.spatial import cKDTree
    density = lambda x, z: ms.sample(f["road"], f["grid"], np.ravel(x), np.ravel(z)).reshape(np.shape(x))
    line, width = middle_line(density, path)
    if grass is not None:
        near = cKDTree(grass).query(line)[0] <= float(np.median(width))
        stop = int(np.argmax(near)) if near.any() else len(line)
        line, width = line[:stop], width[:stop]
    return line, width


def sweeping_drive(world):
    f, foot = _local(world), steps_foot(world)
    found, off = street_way(world, gates(world, -INSIDE_GATES_M), foot)
    grass = island(f, foot)
    line, width = tested_line(f, found.path, grass[0] if grass else None)
    if len(line) <= 4 * REACH_M:
        return ({"drive_length": length(line), "steps_above_gates": 0.0, "lowest_below_gates": 0.0, "narrowest_width": 0.0,
                 "tightest_radius": 0.0, "largest_turn": 0.0, "narrow_length": 0.0, "usual_width": 0.0},
                {"inconclusive": "no drive long enough to read leads in from the gates"})
    z = heights(world, line)
    radius = bend_radii(line)
    turn, a, b = sustained_turn(headings(line))
    k, tight = int(np.argmin(width)), int(np.argmin(radius)) + REACH_M
    narrow = np.flatnonzero(width < WIDE_ENOUGH_M)
    runs = np.split(narrow, np.flatnonzero(np.diff(narrow) > 1) + 1) if len(narrow) else []
    observed = {"drive_length": length(line), "steps_above_gates": ground_at(world, foot) - float(z[0]),
                "lowest_below_gates": float(z[0] - z.min()), "narrowest_width": float(width[k]),
                "tightest_radius": float(radius.min()), "largest_turn": turn, "narrow_length": float(len(narrow)),
                "usual_width": float(np.median(width))}
    extra = {"start": line[0].tolist(), "end": line[-1].tolist(), "narrowest_at": line[k].tolist(), "narrowest_after": k,
             "tightest_at": line[tight].tolist(), "tightest_after": tight,
             "largest_turn_from_to": [a + REACH_M, b + REACH_M],
             "narrow_stretches": [[int(r[0]), int(r[-1]), round(float(width[r].min()), 2)] for r in runs],
             "island_m2": grass[1] if grass else None}
    if grass is None:
        extra["inconclusive"] = "no turning loop marks where the drive ends"
    elif off > STREET_GAP_M or found.gap > STREET_GAP_M:
        extra["inconclusive"] = f"the way leaves the mapped drive for {max(off, found.gap):.0f} m"
    return observed, extra


PROCEDURES = {E.SWEEPING_DRIVE_MEASUREMENT: sweeping_drive}
