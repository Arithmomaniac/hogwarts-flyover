"""Lines of sight past the page's ground, buildings and trees, and the sun's place in the sky, for canon's measurements.

A line is CLEAR when it passes everything: the ground by GROUND_M, every wall, and the round of every tree the page
stands, from its foot to its top, which each of its drawn trees keeps inside. It is BLOCKED when the ground or a building
certainly stops it. Between those it is UNSURE: a tree's round is mostly air, so a line through one may or may not be
seen along, and only a picture of the page can tell. A row that rests on such a line stays open."""

import datetime
import functools
import math
from typing import NamedTuple

import numpy as np

from tools import canon_ground as G

CLEAR, UNSURE, BLOCKED = 1, 0, -1
GROUND_M = 0.25  # the register's uncertainty for the ground's height
NEAR_END_M = 3.0  # ...taken off a line by degrees as it nears either end, which may stand on it
START_M, STOP_M = 0.03, 0.05  # a line starts this far from its eye and stops this far short of its target
CELL_M = 4.0
TALLEST_M = 21.0  # frag1.glsl treeH: no tree is taller
NEAR_M = 600.0  # a line to the sky meets single trees this near its eye, and past it TALLEST_M of them...
NEAR_AGAIN_M = 2000.0  # ...or this near, for a line that only those leave unsure
LATER = ("ship", "tomb")  # hidden unless a visitor asks for them (template_b.html LATER)
SUN_HALF_DEG = 0.267
CURVE_M = 2 * 6371008.8  # a far point drops by its distance squared over this


# ---------------------------------------------------------------- walls and roofs
class Solid:
    """An asset's triangles, indexed by the squares of ground they stand over."""

    def __init__(self, tris, cell=CELL_M):
        self.tris, self.cell = np.asarray(tris, float), cell
        lo, hi = (f(self.tris[:, :, [0, 2]], axis=1) for f in (np.min, np.max))
        self.lo, self.hi = self.tris.min(axis=(0, 1)), self.tris.max(axis=(0, 1))
        a, b = np.floor(lo / cell).astype(np.int64), np.floor(hi / cell).astype(np.int64)
        span = b - a + 1
        count = span[:, 0] * span[:, 1]
        owner = np.repeat(np.arange(len(self.tris)), count)
        k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        key = self._key(
            np.repeat(a[:, 0], count) + k // np.repeat(span[:, 1], count),
            np.repeat(a[:, 1], count) + k % np.repeat(span[:, 1], count),
        )
        order = np.argsort(key, kind="stable")
        self.key, self.owner = key[order], owner[order]

    @staticmethod
    def _key(i, j):
        return i * 10_000_000 + j

    def crossed(self, a, b):
        """Whether anything stands on the line from a to b."""
        return self.first(a, b) < math.inf

    def first(self, a, b):
        """How far along the line from a to b, as a fraction of it, it first meets anything; inf if it does not."""
        if np.any(np.maximum(a, b) < self.lo) or np.any(np.minimum(a, b) > self.hi):
            return math.inf
        p, q = a[[0, 2]] / self.cell, b[[0, 2]] / self.cell
        rows = np.arange(math.floor(min(p[0], q[0])), math.floor(max(p[0], q[0])) + 1)
        d = q - p
        if abs(d[0]) < 1e-12:
            y0, y1 = np.full(len(rows), min(p[1], q[1])), np.full(len(rows), max(p[1], q[1]))
        else:  # the columns the line passes in each row of squares
            t = np.sort(np.clip((np.stack([rows, rows + 1]) - p[0]) / d[0], 0.0, 1.0), axis=0)
            y0, y1 = np.sort(p[1] + t * d[1], axis=0)
        first = np.searchsorted(self.key, self._key(rows, np.floor(y0 - 1e-9).astype(np.int64)))
        last = np.searchsorted(self.key, self._key(rows, np.floor(y1 + 1e-9).astype(np.int64)), side="right")
        near = np.unique(np.concatenate([self.owner[u:v] for u, v in zip(first, last)]))
        if not len(near):
            return math.inf
        s, e = a, b - a
        v0, e1, e2 = self.tris[near, 0], self.tris[near, 1] - self.tris[near, 0], self.tris[near, 2] - self.tris[near, 0]
        h = np.cross(e, e2)
        det = np.einsum("ij,ij->i", e1, h)
        inv = 1.0 / np.where(np.abs(det) > 1e-12, det, np.inf)
        w = s - v0
        u = np.einsum("ij,ij->i", w, h) * inv
        c = np.cross(w, e1)
        v = (c @ e) * inv
        t = np.einsum("ij,ij->i", e2, c) * inv
        met = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
        return float(t[met].min()) if met.any() else math.inf


@functools.lru_cache(maxsize=None)
def solid(world, asset):
    return Solid(world.payload_part(asset)[0])


def assets(world):
    return sorted({c["asset"] for c in world.payload()["chunks"]} - set(LATER))


# ---------------------------------------------------------------- the ground and the trees
def over_ground(ground, starts, ends, clear=GROUND_M, step=1.0, chunk=2_000_000):
    """CLEAR, UNSURE or BLOCKED by the ground alone for each line, from its height over it every `step` metres."""
    v = ends - starts
    far = np.linalg.norm(v, axis=1)
    n = np.maximum((far / step).astype(int), 2)
    out = np.full(len(starts), CLEAR)
    first = 0
    while first < len(starts):
        last = max(first + 1, int(np.searchsorted(np.cumsum(n[first:]), chunk)) + first)
        k = np.repeat(np.arange(first, last), n[first:last])
        t = (np.arange(len(k)) - np.repeat(np.cumsum(n[first:last]) - n[first:last], n[first:last]) + 0.5) / n[k]
        p = starts[k] + t[:, None] * v[k]
        along = t * far[k]
        need = clear * np.clip(np.minimum(along, far[k] - along) / NEAR_END_M, 0.0, 1.0)
        over = p[:, 1] - ground(p[:, 0], p[:, 2])
        out[np.unique(k[over < need])] = UNSURE
        out[np.unique(k[over < -np.maximum(need, 0.02)])] = BLOCKED
        first = last
    return out


class Rounds(NamedTuple):
    """Upright rounds that hold whole trees."""

    at: np.ndarray
    radius: np.ndarray
    foot: np.ndarray
    top: np.ndarray

    def crossed(self, a, b):
        """Which of them the line from a to b passes through."""
        d = b - a
        flat = d[[0, 2]]
        rel = a[[0, 2]] - self.at
        qa, qb, qc = flat @ flat, rel @ flat, (rel * rel).sum(axis=1) - self.radius**2
        root = qb * qb - qa * qc
        hit = root > 0
        s = np.sqrt(np.where(hit, root, 0.0))
        t0, t1 = (np.clip((-qb + k * s) / max(qa, 1e-12), 0.0, 1.0) for k in (-1, 1))
        y0, y1 = np.sort([a[1] + t0 * d[1], a[1] + t1 * d[1]], axis=0)
        return hit & (t1 > t0) & (y0 < self.top) & (y1 > self.foot)


@functools.lru_cache(maxsize=None)
def rounds(world, box):
    lo, hi = np.array(box[:2]), np.array(box[2:])
    trees = G.standing_trees(world, lo, hi)
    foot = world.page_ground()(trees.at[:, 0], trees.at[:, 1])[0]
    return Rounds(trees.at, trees.crown, foot - 0.5, foot + trees.height)


def trees_about(world, points, tile=100.0):
    """The rounds of the trees about some points in plan, by whole tiles so that neighbouring questions share them."""
    p = np.asarray(points, float)
    lo, hi = np.floor((p.min(axis=0) - 6.0) / tile) * tile, np.ceil((p.max(axis=0) + 6.0) / tile) * tile
    return rounds(world, (*lo.tolist(), *hi.tolist()))


# ---------------------------------------------------------------- lines of sight
def sight(world, eyes, targets, through=(), trees=True, extra=()):
    """CLEAR, UNSURE or BLOCKED for the line from each eye to each target of its own ((n, 3) both; one eye may serve all).
    `through` names assets that do not count, such as the one the target belongs to; `extra` are Solids that do."""
    targets = np.atleast_2d(np.asarray(targets, float))
    eyes = np.broadcast_to(np.atleast_2d(np.asarray(eyes, float)), targets.shape)
    way = targets - eyes
    way = way / np.linalg.norm(way, axis=1, keepdims=True)
    a, b = eyes + START_M * way, targets - STOP_M * way
    page = world.page_ground()
    out = over_ground(lambda x, z: page(x, z)[0], a, b)
    built = [solid(world, name) for name in assets(world) if name not in through] + list(extra)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    for s in built:
        for k in np.flatnonzero((out != BLOCKED) & (hi >= s.lo).all(axis=1) & (lo <= s.hi).all(axis=1)):
            if s.crossed(a[k], b[k]):
                out[k] = BLOCKED
    clear = np.flatnonzero(out == CLEAR)
    if trees and len(clear):
        about = trees_about(world, np.concatenate([a[clear], b[clear]])[:, [0, 2]])
        for k in clear:
            if about.crossed(a[k], b[k]).any():
                out[k] = UNSURE
    return out


def between(world, eyes, targets, facing=None, **kw):
    """sight() from every eye to every target: (eyes, targets). With `facing`, the way each eye's window looks (east,
    north), a target behind the plane of its glass is BLOCKED."""
    eyes, targets = np.atleast_2d(np.asarray(eyes, float)), np.atleast_2d(np.asarray(targets, float))
    e, t = np.repeat(np.arange(len(eyes)), len(targets)), np.tile(np.arange(len(targets)), len(eyes))
    out = np.full(len(e), BLOCKED)
    ahead = np.ones(len(e), bool)
    if facing is not None:
        ahead = ((targets[t] - eyes[e])[:, [0, 2]] * np.asarray(facing, float)[e]).sum(axis=1) > 0.05
    if ahead.any():
        out[ahead] = sight(world, eyes[e][ahead], targets[t][ahead], **kw)
    return out.reshape(len(eyes), len(targets))


def to_sky(world, eyes, azimuth, altitude, through=(), extra=(), reach=30000.0):
    """The same for lines to a place in the sky (degrees from north through east, and up): past the masonry and trees near
    by, and over the ground as far as the page has it, lowered for the earth's curve and with TALLEST_M of trees on it past
    NEAR_M."""
    eyes = np.atleast_2d(np.asarray(eyes, float))
    az, up = (np.broadcast_to(np.asarray(v, float), len(eyes)) for v in (azimuth, altitude))
    out = _to_sky(world, eyes, az, up, through, extra, NEAR_M, reach)
    again = out == UNSURE
    if again.any():
        out[again] = _to_sky(world, eyes[again], az[again], up[again], through, extra, NEAR_AGAIN_M, reach)
    return out


def _to_sky(world, eyes, az, up, through, extra, near, reach):
    az, up = np.radians(az), np.radians(up)
    flat = np.column_stack([np.sin(az), np.cos(az)])
    out = sight(world, eyes, eyes + near * np.column_stack([flat[:, 0], np.tan(up), flat[:, 1]]), through, extra=extra)
    page = world.page_ground()
    d = _far(near, reach)
    for k in np.flatnonzero(out != BLOCKED):
        over = (
            eyes[k, 1]
            + math.tan(up[k]) * d
            - (page(eyes[k, 0] + flat[k, 0] * d, eyes[k, 2] + flat[k, 1] * d)[0] - d**2 / CURVE_M)
        )
        if (over < -GROUND_M).any():
            out[k] = BLOCKED
        elif (over < TALLEST_M).any():
            out[k] = UNSURE
    return out


def _far(near, reach):
    return np.concatenate([np.arange(near, 5000.0, 10.0), np.arange(5000.0, reach, 50.0)])


def glass_eyes(piece, across=3, up=3, inset=0.15):
    """Eyes just outside a window's glass, spread over it and `inset` in from its edges: all that can be seen from the
    room through it, or part of it, is seen from one of these too."""
    side = np.array([piece.out[1], 0.0, -piece.out[0]])
    half, high = max(piece.width / 2 - inset, 0.0), max(piece.height / 2 - inset, 0.0)
    return np.array(
        [
            piece.at + u * half * side + v * high * np.array([0.0, 1.0, 0.0])
            for v in np.linspace(-1, 1, up)
            for u in np.linspace(-1, 1, across)
        ]
    )


# ---------------------------------------------------------------- the sun
def sun(lat, lon, when):
    """(azimuth from north through east, altitude), degrees, of the sun's middle, unrefracted, at a UTC time: Meeus's
    low-precision solar position, good to about 0.01 degrees."""
    t = (when - datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)).total_seconds() / 86400.0
    c = t / 36525.0
    mean = math.radians((280.46646 + 36000.76983 * c) % 360.0)
    anomaly = math.radians((357.52911 + 35999.05029 * c) % 360.0)
    centre = (
        (1.914602 - 0.004817 * c) * math.sin(anomaly)
        + 0.019993 * math.sin(2 * anomaly)
        + 0.000289 * math.sin(3 * anomaly)
    )
    node = math.radians(125.04 - 1934.136 * c)
    apparent = mean + math.radians(centre - 0.00569 - 0.00478 * math.sin(node))
    tilt = math.radians(23.439291 - 0.0130042 * c + 0.00256 * math.cos(node))
    dec = math.asin(math.sin(tilt) * math.sin(apparent))
    ra = math.atan2(math.cos(tilt) * math.sin(apparent), math.cos(apparent))
    hour = math.radians((280.46061837 + 360.98564736629 * t + lon) % 360.0) - ra
    phi = math.radians(lat)
    up = math.asin(math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(hour))
    az = math.atan2(
        -math.cos(dec) * math.sin(hour), math.sin(dec) * math.cos(phi) - math.cos(dec) * math.cos(hour) * math.sin(phi)
    )
    return math.degrees(az) % 360.0, math.degrees(up)


def refracted(altitude):
    """An altitude as the air bends it up (Bennett's formula turned about by Saemundsson)."""
    return altitude + (
        1.02 / math.tan(math.radians(altitude + 10.3 / (altitude + 5.11))) / 60.0 if altitude > -2.0 else 0.0
    )


def day(world, date, first, last, step_min=1):
    """The sun from hour to hour of a UTC day at the castle: [(time, azimuth, refracted altitude of its middle)]."""
    lat, lon = world.data()["meta"]["extras"]["castle_ll"]
    start = datetime.datetime(*date, tzinfo=datetime.timezone.utc)
    out = []
    for k in np.arange(first * 60.0, last * 60.0, step_min):
        when = start + datetime.timedelta(minutes=float(k))
        az, up = sun(lat, lon, when)
        out.append((when, az, refracted(up)))
    return out


class Horizon(NamedTuple):
    angle: float  # degrees above level
    distance: float
    height: float  # the ground's there


def horizon(world, eye, azimuth, reach=30000.0):
    """Where the bare ground stands highest against the sky on one bearing from an eye, from 30 m out."""
    d = _far(30.0, reach)
    az = math.radians(azimuth)
    y = world.page_ground()(eye[0] + math.sin(az) * d, eye[2] + math.cos(az) * d)[0]
    up = np.degrees(np.arctan2(y - d**2 / CURVE_M - eye[1], d))
    k = int(np.argmax(up))
    return Horizon(float(up[k]), float(d[k]), float(y[k]))
