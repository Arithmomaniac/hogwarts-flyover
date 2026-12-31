"""How much of a line of sight the page's trees let by, for canon's measurements.

canon_sight.py leaves a line that enters a tree's round UNSURE, since most of a round is air. Here the line is tried
against the tree's own drawings. The page has two: far off a plain trunk under a cone or an egg (frag5.glsl treeHit), and
close up its kit mesh of wood, solid leaves and leaf cards (template_b.html treeMeshVs), each card a scatter of leaves that
lets part of a line's neighbours by (mesh_trees.card_fill). Which one a visitor gets turns on the distance, the window's
size and the zoom, so a line's share is given as two numbers: the least that any drawing it may meet lets by, and the most.
A finding stands on the least, a failure on the most, and what lies between stays open. Two sorts of tree are always the
plain shape: those by the station that the build keeps as screens, however near (template_b.html treeClasses), and every
tree in the lake's mirror (treeReflVs).

A leaf card's share is what its leaves leave open on average, not what one line through it meets, which turns on a
centimetre; the figures, and that cards in a row multiply, are tested against the page's own leaf pattern (test_canon_trees.py). So a share of a view is the share one can expect to see, and a single line counts as clear only if it meets
next to no leaves at all."""

import functools
from typing import NamedTuple

import numpy as np

from tools import canon_ground as G
from tools import canon_parts as P
from tools import canon_sight as S
from tools.canon_sight import BLOCKED, CLEAR

NEAR_ONLY_M = (
    22.0  # a tree this near its viewer is its finest kit mesh in any window (TREE_LOD 50 m less its band, halved)
)
FINE_TO_M = 150.0  # the mesh's finest drawing goes no farther than this in a window up to twice the usual height...
MESH_TO_M = 450.0  # ...nor its next, even of a tree that stands apart (TREE_LOD_SPARSE 200 m, doubled, and its band)
THROUGH = 0.95  # a line that keeps this much of its light passes...
STOPPED = 0.05  # ...and one that may keep no more than this is stopped
LEAVES_FULLER = 0.56 / 0.48  # the page's leaves cover up to 0.56 of a card's middle, where the kit reckons with 0.48
LEAVES_GROW = 1.5**2  # a leaf under three pixels long is drawn up to half again its size (frag5.glsl leafGrow)
BARK, LEAF, CARD = 0, 1, 2


class Drawn(NamedTuple):
    """One of a kit variant's drawings: its triangles and what each lets by."""

    corner: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    solid: np.ndarray
    card_uv: np.ndarray  # a leaf card's triangle's corners across the card, 0 to 1
    leaf_uv: np.ndarray  # ...and in the page's leaf pattern


class Kit(NamedTuple):
    levels: list  # by variant: its two finer drawings
    crown: np.ndarray
    height: np.ndarray


def drawing(level):
    idx = np.asarray(level["idx"])
    pos, part = np.asarray(level["pos"], float)[idx], np.asarray(level["attr"])[idx[:, 0], 0]
    corners = (np.floor(np.asarray(level["uv"], float)[idx] * 65535.0 + 0.5).astype(int) & 1).astype(float)
    uv = np.asarray(level["uv"], float)[idx]
    return Drawn(pos[:, 0], pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], part != CARD, corners, uv)


@functools.lru_cache(maxsize=None)
def kit(world):
    import assets_testing

    some = assets_testing.kit()["variants"]
    return Kit(
        [[drawing(v["levels"][k]) for k in (0, 1)] for v in some],
        np.array([v["crown_r"] for v in some]),
        np.array([v["height"] for v in some]),
    )


class Stand(NamedTuple):
    """Trees with all that places their drawings."""

    trees: G.Trees
    rounds: S.Rounds
    base: np.ndarray
    slope: np.ndarray  # the ground's across each crown, east and north
    variant: np.ndarray  # -1 where not certain
    turn: np.ndarray
    screen: np.ndarray  # whether each is one of the build's screens


@functools.lru_cache(maxsize=None)
def stand(world, box):
    import assets_testing

    trees = G.standing_trees(world, np.array(box[:2]), np.array(box[2:]))
    return _stand(world.page_ground(), assets_testing.kit(), trees, assets_testing.levelled().get("screens") or ())


def _stand(ground, kit_, trees, screens=()):
    high = lambda p: ground(p[:, 0], p[:, 1])[0]  # noqa: E731
    base = high(trees.at)
    step = [np.outer(trees.crown, d) for d in ((1.0, 0.0), (0.0, 1.0))]
    slope = np.column_stack([(high(trees.at + s) - high(trees.at - s)) / (2 * trees.crown) for s in step])
    number, unsure = P.tree_number(trees.at[:, 0] + 17.3, trees.at[:, 1] - 4.1)
    variant = np.where(unsure, -1, P.variants(kit_, trees)) if len(trees.at) else np.zeros(0, int)
    # a sheared far drawing can stand out of the round over a level foot by the slope across its crown
    lean = np.linalg.norm(slope, axis=1) * trees.crown
    rounds = S.Rounds(trees.at, trees.crown * 1.15, base - 0.5 - lean, base + trees.height * 1.05 + lean)
    return Stand(trees, rounds, base, slope, variant, 2 * np.pi * number, screened(trees.at, screens))


def screened(at, screens):
    """Which trees stand within a screen's reach of its line (template_b.html treeClasses)."""
    import shapely

    out = np.zeros(len(at), bool)
    for s in screens:
        out |= shapely.distance(shapely.LineString(s["line"]), shapely.points(at)) < s["r"]
    return out


def stand_about(world, points, tile=100.0):
    p = np.asarray(points, float)
    lo, hi = np.floor((p.min(axis=0) - 6.0) / tile) * tile, np.ceil((p.max(axis=0) + 6.0) / tile) * tile
    return stand(world, (*lo.tolist(), *hi.tolist()))


# ---------------------------------------------------------------- one line and one tree
def far_drawing_stops(o, d, crown, height, conifer):
    """Whether the far drawing of a tree with its foot at the origin stops the line o + s d, 0 < s < 1, in its frame with
    the ground's slope taken out: frag5.glsl's treeHit."""
    ends = lambda a, b, c: (  # noqa: E731
        [(-b - q) / a, (-b + q) / a] if abs(a) > 1e-12 and (q := np.sqrt(max(b * b - a * c, 0.0))) > 0 else []
    )
    on = lambda s, lo, hi: 0.0 < s < 1.0 and lo <= o[1] + d[1] * s <= hi  # noqa: E731
    flat_d, flat_o = d[[0, 2]], o[[0, 2]]
    trunk, top = 0.25 + 0.012 * height, (0.5 if conifer else 0.64) * height
    if any(on(s, -0.5, top) for s in ends(flat_d @ flat_d, flat_o @ flat_d, flat_o @ flat_o - trunk**2)):
        return True
    if conifer:
        k2, w = crown**2 / (0.7744 * height**2), height - o[1]
        a, b, c = flat_d @ flat_d - k2 * d[1] ** 2, flat_o @ flat_d + k2 * w * d[1], flat_o @ flat_o - k2 * w * w
        if any(on(s, 0.12 * height, height) for s in ends(a, b, c)):
            return True
        s = (0.12 * height - o[1]) / d[1] if abs(d[1]) > 1e-12 else -1.0
        return bool(0.0 < s < 1.0 and np.sum((flat_o + s * flat_d) ** 2) <= crown**2)
    k = np.array([crown, 0.36 * height, crown])
    so, sd = (o - np.array([0.0, 0.64 * height, 0.0])) / k, d / k
    return any(0.0 < s < 1.0 for s in ends(sd @ sd, so @ sd, so @ so - 1.0))


def near_drawing_met(o, d, drawn):
    """What the line o + s d, 0 < s < 1, meets of a kit drawing, in the drawing's own frame: None if wood or a solid leaf,
    else its leaf cards, as (where across each card, where in the leaf pattern)."""
    (x, y, z), e2 = d, drawn.e2
    h = np.column_stack([y * e2[:, 2] - z * e2[:, 1], z * e2[:, 0] - x * e2[:, 2], x * e2[:, 1] - y * e2[:, 0]])
    det = np.einsum("ij,ij->i", drawn.e1, h)
    inv = 1.0 / np.where(np.abs(det) > 1e-14, det, np.inf)
    w = o - drawn.corner
    u = np.einsum("ij,ij->i", w, h) * inv
    k = np.flatnonzero((u >= 0) & (u <= 1) & (inv != 0))
    if not len(k):
        return np.zeros((0, 2)), np.zeros((0, 2))
    drawn, w, u, inv = Drawn(*(part[k] for part in drawn)), w[k], u[k], inv[k]
    c = np.cross(w, drawn.e1)
    v = (c @ d) * inv
    s = np.einsum("ij,ij->i", drawn.e2, c) * inv
    met = (u >= 0) & (v >= 0) & (u + v <= 1) & (s > 0) & (s < 1) & (inv != 0)
    if (met & drawn.solid).any():
        return None
    k = np.flatnonzero(met)
    at = lambda uv: uv[k, 0] + u[k, None] * (uv[k, 1] - uv[k, 0]) + v[k, None] * (uv[k, 2] - uv[k, 0])  # noqa: E731
    return at(drawn.card_uv), at(drawn.leaf_uv)


def near_drawing_lets(o, d, drawn):
    """The (least, most) share of the line o + s d, 0 < s < 1, that a kit drawing lets by, in the drawing's own frame: with
    its leaves as full as the page's pattern draws them, and as the kit reckons."""
    import mesh_trees

    met = near_drawing_met(o, d, drawn)
    if met is None:
        return 0.0, 0.0
    fill = mesh_trees.card_fill(met[0][:, 0], met[0][:, 1])
    return float(np.prod(1.0 - LEAVES_FULLER * fill)), float(np.prod(1.0 - fill))


def lets_by(some, k, a, b, drawings, mirrored=False):
    """(least, most) of the line from its viewer a to b that tree k lets by, over the drawings it may have from a; or as the
    lake's mirror draws it."""
    foot = np.array([some.trees.at[k, 0], some.base[k], some.trees.at[k, 1]])
    o, d = a - foot, b - a
    crown, height, away = some.trees.crown[k], some.trees.height[k], float(np.linalg.norm(o))
    shares, plain = [], mirrored or some.screen[k]
    if plain or away > NEAR_ONLY_M:
        lean = lambda p: np.array([p[0], p[1] - some.slope[k] @ p[[0, 2]], p[2]])  # noqa: E731
        shares.append(0.0 if far_drawing_stops(lean(o), lean(d), crown, height, some.trees.conifer[k]) else 1.0)
    if away <= MESH_TO_M and not plain:
        which = some.variant[k]
        if which < 0:
            return 0.0, 1.0
        c, s = np.cos(some.turn[k]), np.sin(some.turn[k])
        wide, tall = crown / drawings.crown[which], height / drawings.height[which]
        own = lambda p: np.array([(c * p[0] + s * p[2]) / wide, p[1] / tall, (-s * p[0] + c * p[2]) / wide])  # noqa: E731
        o, d = own(o), own(d)
        if away <= FINE_TO_M:
            shares += near_drawing_lets(o, d, drawings.levels[which][0])
        if away > NEAR_ONLY_M:
            shares += near_drawing_lets(o, d, drawings.levels[which][1])
        shares += [s**LEAVES_GROW for s in shares if 0.0 < s < 1.0]
    return min(shares), max(shares)


# ---------------------------------------------------------------- many lines at once
def crossed(solid, a, b, most_pairs=1_500_000):
    """canon_sight.Solid.crossed for many lines together: whether anything of it stands on each line from a to b."""
    out = np.zeros(len(a), bool)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    k = np.flatnonzero((hi >= solid.lo).all(axis=1) & (lo <= solid.hi).all(axis=1))
    if not len(k):
        return out
    p, q = a[k][:, [0, 2]] / solid.cell, b[k][:, [0, 2]] / solid.cell
    d = q - p
    first_row = np.floor(np.minimum(p[:, 0], q[:, 0])).astype(np.int64)
    rows = np.floor(np.maximum(p[:, 0], q[:, 0])).astype(np.int64) - first_row + 1
    line, row = _runs(rows)
    row = row + first_row[line]
    level = np.abs(d[line, 0]) < 1e-12
    across = np.where(level, 1.0, d[line, 0])
    t = np.clip((np.stack([row, row + 1]) - p[line, 0]) / across, 0.0, 1.0)
    t = np.where(level, np.array([[0.0], [1.0]]), t)
    y = np.sort(p[line, 1] + t * d[line, 1], axis=0)
    start = np.searchsorted(solid.key, solid._key(row, np.floor(y[0] - 1e-9).astype(np.int64)))
    stop = np.searchsorted(solid.key, solid._key(row, np.floor(y[1] + 1e-9).astype(np.int64)), side="right")
    count = np.maximum(stop - start, 0)
    at = 0
    total = np.cumsum(count)
    while at < len(count):
        last = max(at + 1, int(np.searchsorted(total, (total[at - 1] if at else 0) + most_pairs, side="right")))
        cell, nth = _runs(count[at:last])
        own, tri = line[at:last][cell], solid.owner[start[at:last][cell] + nth]
        own_line = k[own]
        tall = _tall(solid)
        keep = ~out[own_line] & (tall[1][tri] >= lo[own_line, 1]) & (tall[0][tri] <= hi[own_line, 1])
        own_line, tri = own_line[keep], tri[keep]
        out[own_line[_met(solid.tris[tri], a[own_line], b[own_line])]] = True
        at = last
    return out


def _runs(count):
    """For runs of so many each: (which run each entry belongs to, its place in the run)."""
    which = np.repeat(np.arange(len(count)), count)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)


@functools.lru_cache(maxsize=None)
def _tall(solid):
    return solid.tris[:, :, 1].min(axis=1), solid.tris[:, :, 1].max(axis=1)


def _met(tris, a, b):
    """Whether each line from a to b meets the triangle beside it."""
    e, e1, e2 = b - a, tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(e, e2)
    det = np.einsum("ij,ij->i", e1, h)
    inv = 1.0 / np.where(np.abs(det) > 1e-12, det, np.inf)
    w = a - tris[:, 0]
    u = np.einsum("ij,ij->i", w, h) * inv
    c = np.cross(w, e1)
    v = np.einsum("ij,ij->i", c, e) * inv
    t = np.einsum("ij,ij->i", e2, c) * inv
    return (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)


def past_walls(world, eyes, targets, through=(), extra=()):
    """canon_sight.sight without the trees, for many lines at once: past the ground and every building."""
    targets = np.atleast_2d(np.asarray(targets, float))
    eyes = np.broadcast_to(np.atleast_2d(np.asarray(eyes, float)), targets.shape)
    way = targets - eyes
    way = way / np.linalg.norm(way, axis=1, keepdims=True)
    a, b = eyes + S.START_M * way, targets - S.STOP_M * way
    page = world.page_ground()
    out = S.over_ground(lambda x, z: page(x, z)[0], a, b)
    for solid in [S.solid(world, name) for name in S.assets(world) if name not in through] + list(extra):
        k = np.flatnonzero(out != BLOCKED)
        if not len(k):
            break
        out[k[crossed(solid, a[k], b[k])]] = BLOCKED
    return out


# ---------------------------------------------------------------- lines past everything
def past_trees(world, a, b, but=(), some=None, mirrored=False):
    """(least, most) of each line from its viewer a to b that the trees let by. `but` names trees that do not count, by
    their places in plan, such as the one being looked at; `some` is a Stand that holds all that could, if there is one;
    `mirrored` lines are those the lake reflects."""
    some, drawings = some or stand_about(world, np.concatenate([a, b])[:, [0, 2]]), kit(world)
    counts = np.ones(len(some.base), bool)
    for at in but:
        counts &= np.hypot(*(some.trees.at - np.asarray(at, float)).T) > 0.1
    least, most = np.ones(len(a)), np.ones(len(a))
    for n in range(len(a)):
        met = np.flatnonzero(some.rounds.crossed(a[n], b[n]) & counts)
        for k in met:
            lo, hi = lets_by(some, k, a[n], b[n], drawings, mirrored)
            least[n] *= lo
            most[n] *= hi
            if most[n] <= STOPPED:
                least[n] = most[n] = 0.0
                break
    return least, most


def open_share(world, eyes, targets, through=(), extra=(), but=(), mirrored=False):
    """(least, most) of the line from each eye to each target of its own that reaches it: 0 where a wall or the ground
    stops it, and otherwise what the trees let by. `through` and `extra` are canon_sight.sight's."""
    targets = np.atleast_2d(np.asarray(targets, float))
    eyes = np.broadcast_to(np.atleast_2d(np.asarray(eyes, float)), targets.shape)
    built = past_walls(world, eyes, targets, through, extra)
    least, most = (built == CLEAR).astype(float), (built != BLOCKED).astype(float)
    k = np.flatnonzero(built != BLOCKED)
    if len(k):
        way = targets[k] - eyes[k]
        way = way / np.linalg.norm(way, axis=1, keepdims=True)
        lo, hi = past_trees(world, eyes[k] + S.START_M * way, targets[k] - S.STOP_M * way, but, mirrored=mirrored)
        least[k] *= lo
        most[k] *= hi
    return least, most


def to_sky(world, eyes, azimuth, altitude, some=None):
    """The least share of the line from each eye to a place in the sky (degrees from north through east, and up): past the
    walls and trees within canon_sight.NEAR_M, and past the ground beyond that with the tallest of trees on it."""
    eyes = np.atleast_2d(np.asarray(eyes, float))
    az, up = (np.radians(np.broadcast_to(np.asarray(v, float), len(eyes))) for v in (azimuth, altitude))
    on = np.column_stack([np.sin(az), np.tan(up), np.cos(az)])
    far = S._far(S.NEAR_M, 30000.0)
    page = world.page_ground()
    e, d = np.repeat(np.arange(len(eyes)), len(far)), np.tile(far, len(eyes))
    ground = page(eyes[e, 0] + on[e, 0] * d, eyes[e, 2] + on[e, 2] * d)[0] - d**2 / S.CURVE_M
    over = (eyes[e, 1] + on[e, 1] * d - ground).reshape(len(eyes), -1).min(axis=1)
    out = np.where((past_walls(world, eyes, eyes + S.NEAR_M * on) == CLEAR) & (over >= S.TALLEST_M), 1.0, 0.0)
    k = np.flatnonzero(out)
    if len(k):
        out[k] = past_trees(world, eyes[k], eyes[k] + S.NEAR_M * on[k], some=some)[0]
    return out


def every(world, eyes, targets, facing=None, **kw):
    """open_share() from every eye to every target: two (eyes, targets) tables. With `facing`, as canon_sight.between."""
    eyes, targets = np.atleast_2d(np.asarray(eyes, float)), np.atleast_2d(np.asarray(targets, float))
    e, t = np.repeat(np.arange(len(eyes)), len(targets)), np.tile(np.arange(len(targets)), len(eyes))
    ahead = np.ones(len(e), bool)
    if facing is not None:
        ahead = ((targets[t] - eyes[e])[:, [0, 2]] * np.asarray(facing, float)[e]).sum(axis=1) > 0.05
    out = np.zeros((2, len(e)))
    if ahead.any():
        out[:, ahead] = open_share(world, eyes[e][ahead], targets[t][ahead], **kw)
    return out.reshape(2, len(eyes), len(targets))


def states(least, most):
    """canon_sight's CLEAR, UNSURE and BLOCKED for shares."""
    return np.where(least >= THROUGH, CLEAR, np.where(most <= STOPPED, BLOCKED, S.UNSURE))
