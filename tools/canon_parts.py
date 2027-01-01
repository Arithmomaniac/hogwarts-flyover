"""The building and castle parts that canon rows mention, by name, for checks to find. Visitors never see these names.

    python -X utf8 -m tools.canon_parts                 # every part: how many pieces it has, and the rows that need it
    python -X utf8 -m tools.canon_parts --json OUT      # the same, with each part's box and each tour caption's bounds

A part's id is an id of the register's inventory (tools/inspection/inventory.py) and what to look for there, such as
castle/gryffindor-tower/windows. Nothing is stored: each part is found in the page's own geometry when a check asks for
it, by its material, the build's own records (towers, plan labels, railway, village plan) and its place, so a name
follows the scene when the scene changes. A part the scene does not have is an error, not an empty answer. ABSENT lists
what rows mention and the scene leaves out."""

import argparse
import functools
import json
import math
import sys
from typing import NamedTuple

import numpy as np

from tools import canon_ground as G
from tools.paths import ROOT, write_atomic

WELD_M = 0.02  # corners this near each other belong to one piece
STOREY_M = 4.0  # the castle's storeys, sill to sill (mesh_castle.WINDOWS)
IN_WALL_M = 1.0  # a window's glass lies at most this far inside its mass's outline
OFFICE_WINDOWS_M = 12.0  # Flitwick's office is a plan label in a block: its windows are those this near it
TOWERS = {
    "astronomy-tower": "AT",
    "gryffindor-tower": "GT",
    "north-tower": "NT",
    "ravenclaw-tower": "RT",
    "west-tower": "WT",
}
WINGS = {
    "great-hall": ("GH", "great_hall"),
    "main-doors": ("EH", "block"),
    "east-wing": ("EW", "block"),
    "west-wing": ("WW", "block"),
    "hospital-wing": ("HW", "range"),
    "north-battlements": ("NB", "range"),
    "keep": ("KEEP", "keep"),
}


class Piece(NamedTuple):
    """One window, door, tread or the like, in world (east, height, north)."""

    at: np.ndarray  # the middle of its box
    out: np.ndarray  # the way it faces in plan, a unit (east, north), or zeros if it faces up
    width: float  # across that
    height: float
    lo: np.ndarray
    hi: np.ndarray

    @property
    def sill(self):
        return float(self.lo[1])

    @property
    def plan(self):
        return self.at[[0, 2]]


class Part(NamedTuple):
    id: str
    title: str
    find: object  # (world) -> [Piece]
    rows: tuple  # the canon rows that need it


class Absent(NamedTuple):
    what: str
    rows: tuple


# ---------------------------------------------------------------- pieces of an asset's geometry
def welded(tris, weld=WELD_M):
    """A label for each triangle, the same where triangles share a corner."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, corner = np.unique(np.round(tris.reshape(-1, 3) / weld).astype(np.int64), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 3)
    n = int(corner.max()) + 1
    link = coo_matrix(
        (np.ones(2 * len(corner)), (corner[:, [0, 1]].T.ravel(), corner[:, [1, 2]].T.ravel())), shape=(n, n)
    )
    return np.unique(connected_components(link, directed=False)[1][corner[:, 0]], return_inverse=True)[1].ravel()


def piece(tris):
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]).sum(axis=0)  # facing, by area
    flat = np.hypot(n[0], n[2])
    out = n[[0, 2]] / flat if flat > 0.2 * np.linalg.norm(n) else np.zeros(2)
    across = pts[:, [0, 2]] @ np.array([-out[1], out[0]]) if out.any() else pts[:, 0]
    return Piece((lo + hi) / 2, out, float(np.ptp(across)), float(hi[1] - lo[1]), lo, hi)


@functools.lru_cache(maxsize=None)
def pieces(world, asset, codes, facing=False):
    """The asset's connected surfaces in the given (material, aux) codes, or, with `facing`, those of one facing: a door
    leaf's front apart from its edges and back."""
    tris, attr, normal = world.payload_part(asset)
    mine = np.zeros(len(tris), bool)
    for code in codes:
        mine |= np.all(attr == code, axis=1)
    if not mine.any():
        raise ValueError(f"no surface of {asset} in {codes}")
    tris, normal = tris[mine], normal[mine]
    label = welded(tris)
    if facing:
        label = np.unique(np.column_stack([label, np.round(normal * 4).astype(int)]), axis=0, return_inverse=True)[
            1
        ].ravel()
    order = np.argsort(label, kind="stable")
    return [piece(t) for t in np.split(tris[order], np.flatnonzero(np.diff(label[order])) + 1)]


def codes(*names):
    import materials

    return tuple(materials.code(n) for n in names)


def found(what, some):
    """The pieces, or an error where there are none."""
    some = list(some)
    if not some:
        raise ValueError(f"the scene has no {what}")
    return some


# ---------------------------------------------------------------- the castle
def courtyards(world, least_m2=200.0):
    """The open ground the castle's walls enclose, each court one piece from the ground up, the largest first."""
    from scipy import ndimage as ndi

    grid, csd, _ = _masses(world)
    lab, n = ndi.label(csd.min(axis=-1) > 0.5)
    rim = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    texel = float(grid.texel_size()[0])
    sizes = np.bincount(lab.ravel()) * texel**2
    own = [k for k in np.argsort(-sizes) if k and k not in rim and sizes[k] >= least_m2]
    out = []
    for k in own:
        e, north = grid.to_world(*np.nonzero(lab == k))
        y = world.page_ground()(e, north)[0]
        lo, hi = np.array([e.min(), y.min(), north.min()]), np.array([e.max(), y.max(), north.max()])
        out.append(Piece((lo + hi) / 2, np.zeros(2), float(hi[0] - lo[0]), float(hi[1] - lo[1]), lo, hi))
    return found("courtyard", out)


def plan_labels(world):
    """Where White Hound's castle plan puts its labels, in world (east, north), as the inventory places them."""
    import mesh_castle
    from tools.inspection.inventory import CASTLE_PLAN_PX

    traced = {t["id"]: t for t in next(a for a in world.scene()["assets"] if a["id"] == "castle")["traced"]}
    named = world.data()["meta"]["named"]
    plan, _ = mesh_castle.plan_fit(traced["plan-fit"]["plan_px"], named)
    where = {k: np.array(v[:2], float) for k, v in named.items()}
    where.update({k: np.array(plan(*px), float) for k, px in CASTLE_PLAN_PX.items()})
    where["HO"] = np.array(plan(*traced["heads-tower"]["plan_px"]), float)
    where["BS"] = np.array(plan(*traced["broomshed-pend"]["plan_px"]["court"]), float)
    return where


def tower_circle(world, name):
    """(index in meta.towers or None, middle, radius) of a named tower: its widest, where its top overhangs."""
    import mesh_castle

    if name == "heads-tower":
        return None, plan_labels(world)["HO"], mesh_castle.HEAD_R
    towers = world.data()["meta"]["towers"]
    at = plan_labels(world)[TOWERS[name]]
    i = min(range(len(towers)), key=lambda k: math.dist(towers[k][:2], at))
    x, z, r, _, kind = towers[i]
    return (
        i,
        np.array([x, z], float),
        float(r) * (mesh_castle.OVERHANG if kind in (mesh_castle.ASTRONOMY, mesh_castle.NORTH) else 1.0),
    )


@functools.lru_cache(maxsize=None)
def panes(world):
    """Every window of the castle: its glass, but for the seam of light between the main doors, or the dark behind one that
    has none (bare_windows)."""
    import mesh_castle as C

    all_glass = pieces(world, "castle", tuple((4, a) for a in C.GLASS_PANES))
    return found("castle window", [*(p for p in all_glass if p.width > 0.15), *bare_windows(world)])


@functools.lru_cache(maxsize=None)
def bare_windows(world):
    """The castle's windows without glass."""
    import mesh_castle as C

    if not np.all(world.payload_part("castle")[1] == C.BARE, axis=1).any():
        return ()
    return tuple(p for p in pieces(world, "castle", (C.BARE,)) if p.width > 0.15)


@functools.lru_cache(maxsize=None)
def lit_panes(world):
    import mesh_castle as C

    return found("lit castle window", (p for p in pieces(world, "castle", ((4, C.GLASS_LIT),)) if p.width > 0.15))


def in_tower(world, name):
    """The windows in a named tower's own round, its turrets' included, and none of the wings' beside it."""
    _, at, r = tower_circle(world, name)
    return [p for p in panes(world) if math.dist(p.plan, at) < r]


@functools.lru_cache(maxsize=None)
def tower_tris(world, name):
    """A named tower's own masonry."""
    import mesh_castle

    tris, attr, _ = world.payload_part("castle")
    i, at, r = tower_circle(world, name)
    if i is not None:
        return tris[np.all(attr == (4, mesh_castle.MESH_TOWER_AUX + i), axis=1)]
    mid = tris.mean(axis=1)[:, [0, 2]]
    return tris[(attr[:, 0] == 4) & (np.hypot(*(mid - at).T) < 1.05 * r)]


class Deck(NamedTuple):
    at: np.ndarray  # the tower's middle, in plan
    floor: float  # the height of the roof one stands on
    radius: float  # as far out as it reaches, inside its parapet
    rim: float  # the top of the parapet's openings (its crenels), which one looks over
    top: float  # ...and of its merlons


@functools.lru_cache(maxsize=None)
def deck(world, name):
    """The flat roof of a battlemented tower: its largest level surface near the top, and the parapet round it."""
    tris = tower_tris(world, name)
    _, at, _ = tower_circle(world, name)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    up = n[:, 1] > 0.999 * 2 * np.maximum(area, 1e-12)
    y = np.round(tris[:, :, 1].mean(axis=1), 1)
    top = float(tris[:, :, 1].max())
    levels = {v: area[up & (y == v)].sum() for v in np.unique(y[up & (y > top - 6.0)])}
    if not levels or max(levels.values()) < 4.0:
        raise ValueError(f"no flat roof on {name}")
    floor = max(levels, key=levels.get)
    roof = tris[up & (y == floor)].reshape(-1, 3)
    # the parapet's level tops, over the roof: the lowest are the crenels', the highest the merlons'
    rims = sorted(v for v in np.unique(y[up & (y > floor + 0.3)]) if area[up & (y == v)].sum() > 0.5)
    if not rims:
        raise ValueError(f"no parapet round the roof of {name}")
    return Deck(at, float(roof[:, 1].mean()), float(np.hypot(*(roof[:, [0, 2]] - at).T).max()), rims[0], rims[-1])


@functools.lru_cache(maxsize=None)
def _masses(world):
    import mesh_source as ms
    from scipy import ndimage as ndi
    import mesh_castle

    data = world.data()
    csd = ms.castle_class_sd(data)
    return (
        ms.Grid(data["meta"]["castle"]),
        csd,
        {c: ndi.label(csd[..., k] < 0.0, np.ones((3, 3), bool))[0] for k, c in enumerate(mesh_castle.CASTLE_CLASSES)},
    )


class Mass(NamedTuple):
    """A wing: the connected masonry of one class that holds its plan label."""

    grid: object
    outline: np.ndarray  # metres out from it, on the castle's grid (negative inside)

    def off(self, xz):
        import mesh_source as ms

        xz = np.atleast_2d(np.asarray(xz, float))
        return ms.sample(self.outline, self.grid, xz[:, 0], xz[:, 1])


@functools.lru_cache(maxsize=None)
def mass(world, name):
    from scipy import ndimage as ndi

    label, cls = WINGS[name] if name in WINGS else {"flitwicks-office": ("FO", "block")}[name]
    grid, _, labelled = _masses(world)
    at = plan_labels(world)[label]
    lab = labelled[cls]
    i, j = np.nonzero(lab)
    e, n = grid.to_world(i, j)
    k = int(np.argmin(np.hypot(e - at[0], n - at[1])))
    if math.dist((e[k], n[k]), at) > 6.0:
        raise ValueError(f"no {cls} of the castle by the plan's {label}")
    mine = lab == lab[i[k], j[k]]
    texel = float(grid.texel_size()[0])
    return Mass(grid, (ndi.distance_transform_edt(~mine) - ndi.distance_transform_edt(mine)) * texel)


def in_wing(world, name):
    """A wing's own windows: in the walls of its mass, and none of a named tower's."""
    some = panes(world)
    at = np.array([p.plan for p in some])
    towers = [tower_circle(world, t) for t in (*TOWERS, "heads-tower")]
    clear = np.all([np.hypot(*(at - c).T) > r for _, c, r in towers], axis=0)
    off = mass(world, name).off(at)
    return [p for p, own in zip(some, clear & (off < 0.5) & (off > -2.0 * IN_WALL_M)) if own]


def ground_below(world, some, out=1.0):
    """The ground a metre outside each piece."""
    at = np.array([p.plan + out * p.out for p in some])
    return world.page_ground()(at[:, 0], at[:, 1])[0]


@functools.lru_cache(maxsize=None)
def upper_windows(world):
    """The castle's windows a storey or more above the ground outside them."""
    some = panes(world)
    return [p for p, g in zip(some, ground_below(world, some)) if p.sill - g >= STOREY_M]


def top_storeys(some, storeys):
    """The windows of a tower's highest `storeys`: those whose sills lie less than that many storeys under its highest."""
    highest = max(p.sill for p in some)
    return [p for p in some if p.sill > highest - storeys * STOREY_M + 0.5]


def turret_windows(world):
    """Gryffindor's three turrets' windows, over its drum's battlements."""
    import mesh_castle

    drum = deck(world, "gryffindor-tower").floor - mesh_castle.TURRET_M
    return found("turret window", (p for p in in_tower(world, "gryffindor-tower") if p.sill > drum))


def main_doors(world):
    """The leaves of the castle's main doors, as one piece facing out."""
    import mesh_castle

    at = plan_labels(world)["AT"]
    return found(
        "main door",
        [
            max(
                (p for p in pieces(world, "castle", ((4, mesh_castle.OAK),)) if math.dist(p.plan, at) < 30.0),
                key=lambda p: p.width * p.height,
            )
        ],
    )


def treads(world):
    """The main doors' steps, each tread one piece, from the landing down."""
    import mesh_castle

    [door] = main_doors(world)
    tris, attr, normal = world.payload_part("castle")
    mid = tris.mean(axis=1)
    rel = mid[:, [0, 2]] - door.plan
    own = (
        np.all(attr == (4, mesh_castle.PLAIN), axis=1)
        & (normal[:, 1] > 0.99)
        & (rel @ door.out > 0.0)
        & (rel @ door.out < 12.0)
        & (np.abs(rel @ np.array([-door.out[1], door.out[0]])) < door.width)
        & (mid[:, 1] < door.sill + 0.3)
    )
    if not own.any():
        raise ValueError("no steps at the main doors")
    y = np.round(tris[own][:, :, 1].mean(axis=1), 2)
    return [piece(tris[own][y == v]) for v in sorted(np.unique(y), reverse=True)]


def garden_door(world):
    import mesh_castle

    _, at, r = tower_circle(world, "heads-tower")
    return found(
        "garden door of the Head's tower",
        [p for p in pieces(world, "castle", ((4, mesh_castle.OAK),)) if math.dist(p.plan, at) < r + 0.5],
    )


def pend_gates(world):
    import mesh_castle

    at = plan_labels(world)["BS"]
    return found(
        "gate of the broomshed pend",
        [p for p in pieces(world, "castle", ((4, mesh_castle.OAK),)) if math.dist(p.plan, at) < 15.0],
    )


# ---------------------------------------------------------------- the station, the train and the harbour
@functools.lru_cache(maxsize=None)
def alignment(world):
    import mesh_source
    import railway

    return railway.alignment(world.scene(), world.data()["meta"], mesh_source.load_georef())


@functools.lru_cache(maxsize=None)
def lake_walk(world):
    """The first-years' way from the platform to the shore, as the build traces it."""
    import mesh_source
    import railway

    return railway.lake_walk(alignment(world), world.scene(), mesh_source.load_georef())


def station_doors(world, road):
    """The station building's doors: onto the road, or onto the platform."""
    import mesh_transport

    west = alignment(world).frame[2]
    return found(
        "station door",
        [
            p
            for p in pieces(world, "station", (mesh_transport.DOOR,))
            if (p.out @ west > 0.9) == road and abs(p.out @ west) > 0.9
        ],
    )


def platform_end(world, near):
    """The platform's last 10 m of paving: `near` the train's back and the lake path, or its other end."""
    import mesh_transport

    al = alignment(world)
    o, along, _ = al.frame
    tris, attr, normal = world.payload_part("station")
    s = (tris.mean(axis=1)[:, [0, 2]] - o) @ along
    paved = np.all(attr == mesh_transport.PAVING, axis=1) & (normal[:, 1] > 0.99)
    end = s - al.platform[0] < 10.0 if near else al.platform[1] - s < 10.0
    if not paved.any():
        raise ValueError("the station has no paved platform")
    if not (paved & end).any():  # long triangles: the end is a place on the paving
        end = s == (s[paved].min() if near else s[paved].max())
    return [piece(tris[paved & end])]


@functools.lru_cache(maxsize=None)
def vehicles(world):
    """[(kind, Piece)] of the train round its loop, from the coaches' back to the engine: the pieces are the vehicles'
    own geometry between their ends."""
    import mesh_transport

    al = alignment(world)
    tris, _, _ = world.payload_part("train")
    mid = tris.mean(axis=1)[:, [0, 2]]
    s = _along(al.loop, mid)
    out = []
    for v in mesh_transport.consist(al):
        own = (s > v.s0 - 0.2) & (s < v.s1 + 0.2)
        if not own.any():
            raise ValueError(f"the train has no {v.kind} where the build puts it")
        out.append((v.kind, piece(tris[own])))
    return out


def _along(line, pts):
    """The arclength on a railway.Line of the sample nearest each point."""
    from scipy.spatial import cKDTree

    return line.s[cKDTree(line.xz).query(pts)[1]]


def vehicle(world, kind, which=None):
    own = [p for k, p in vehicles(world) if k == kind]
    return found(kind, own if which is None else [own[which]])


# ---------------------------------------------------------------- the village
@functools.lru_cache(maxsize=None)
def floor_of(world, asset):
    """A named building's floor: that of its unit with the front (canon_ground.front)."""
    import mesh_village

    built = G.village(world)
    units = [u for us in built.units.values() for u in us if u.asset == asset]
    if not units:
        raise ValueError(f"no {asset} in the built village")
    return float(mesh_village.floor_level(built.scene, max(units, key=lambda u: (u.high, u.outline.area))))


GLASS = ("glass-dark", "glass-lit", "glass-dim", "glass-shop", "glass-steamed", "glass-plain")
DOORS = ("door-green", "door-red", "door-blue", "door-black", "door-boarded")


def _present(world, asset, names):
    here = {tuple(a) for a in world.payload_part(asset)[1].tolist()}
    return tuple(c for c in codes(*names) if c in here)


def shop_doors(world, asset):
    return found(
        f"door of {asset}", pieces(world, asset, _present(world, asset, DOORS)) if _present(world, asset, DOORS) else ()
    )


def shop_windows(world, asset, upper=None):
    """A named building's windows: all, those of its ground floor, or those a storey or more up."""
    import mesh_village

    here = _present(world, asset, GLASS)
    some = [p for p in (pieces(world, asset, here) if here else ()) if p.width > 0.2]
    if upper is not None:
        some = [p for p in some if (p.sill - floor_of(world, asset) >= mesh_village.STOREY_M) == upper]
    return found(f"{'' if upper is None else 'upper ' if upper else 'ground-floor '}window of {asset}", some)


def shop_sign(world, asset):
    here = _present(world, asset, ("sign-board", "sign-cloth"))
    return found(f"sign of {asset}", pieces(world, asset, here) if here else ())


def front_windows(world, asset, upper=None):
    """...and of those, the ones in its street front's plane."""
    mid, out = G.front(world, asset)
    return found(
        f"window in the front of {asset}",
        [p for p in shop_windows(world, asset, upper) if p.out @ out > 0.7 and abs((p.plan - mid) @ out) < 1.5],
    )


# ---------------------------------------------------------------- the grounds
def named(asset, *names, **limits):
    """A finder for an asset's surfaces in named materials, each at least so wide and high."""

    def find(world):
        return found(
            f"{' or '.join(names)} of {asset}",
            [
                p
                for p in pieces(world, asset, codes(*names))
                if p.width >= limits.get("width", 0.0) and p.height >= limits.get("height", 0.0)
            ],
        )

    return find


def standing(asset, *names, cell=0.5):
    """...and a finder for things of many surfaces: each group of them that stands together in plan."""

    def find(world):
        tris, attr, _ = world.payload_part(asset)
        own = tris[np.any([np.all(attr == c, axis=1) for c in codes(*names)], axis=0)]
        if not len(own):
            raise ValueError(f"no {' or '.join(names)} in {asset}")
        label = G.clusters(own.mean(axis=1)[:, [0, 2]], cell)
        return [piece(own[label == k]) for k in np.unique(label)]

    return find


def hut_doors(world):
    import mesh_grounds

    _, _, depth, front, _, _ = world.hut_frame(*world.payload_part("hut"))
    return found(
        "door of the hut",
        [p for p in pieces(world, "hut", (mesh_grounds.PLANKS,), True) if p.height > 1.6 and abs(p.out @ front) > 0.95],
    )


def harbour_mouth(world):
    """The opening in the cliff at the lake: from the build's record of its middle, the way in, and its arch."""
    import mesh_grounds

    rec, lake = world.data()["meta"]["extras"]["harbour"], float(world.data()["meta"]["lake"])
    at, into = np.array(rec["mouth"], float), np.array(rec["axis"], float)
    side = np.array([-into[1], into[0]])
    half = mesh_grounds.CHANNEL_HALF_M
    high = float(mesh_grounds.vault(np.array([0.0]))[0])
    lo, hi = np.sort([at - half * side, at + half * side], axis=0)
    lo, hi = np.array([lo[0], lake, lo[1]]), np.array([hi[0], lake + high, hi[1]])
    return [Piece((lo + hi) / 2, -into, 2 * half, high, lo, hi)]


# ---------------------------------------------------------------- the trees by species
TREE_RATIO, TREE_HEIGHT = 0.1, math.sqrt(2.0)  # template_c.html treeVariant


def tree_number(x, z, unsure=0.02):
    """(template_c.html's treeHash: a tree's own number in [0, 1), from its middle; whether rounding could change it)."""
    k = np.stack([np.asarray(x, float), np.asarray(z, float)]) * 64.0
    near = np.abs(k - np.floor(k) - 0.5).min(axis=0) < unsure
    a, b = (np.floor(v + 0.5).astype(np.int64).astype(np.uint32) for v in k)
    with np.errstate(over="ignore"):
        h = a * np.uint32(0x27D4EB2D) ^ b * np.uint32(0x165667B1)
        h = (h ^ (h >> np.uint32(15))) * np.uint32(0x2C1B3C6D)
        h = (h ^ (h >> np.uint32(12))) * np.uint32(0x297A2D39)
    return (h ^ (h >> np.uint32(15))) / 4294967296.0, near


def variants(kit, trees):
    """Which of the kit's drawings the page picks for each tree close up (template_c.html treeVariant), from its class, crown
    and height; -1 where the page's own rounding could pick another."""
    out = np.full(len(trees.at), -1)
    number, unsure = tree_number(*trees.at.T)
    for con in (True, False):
        own = np.array([k for k, v in enumerate(kit["variants"]) if bool(v["conifer"]) == con])
        kinds = [kit["variants"][k] for k in own]
        mine = np.flatnonzero(trees.conifer == con)
        if not len(mine):
            continue
        ratio, high = (
            np.array([f(v) for v in kinds]) for f in (lambda v: v["crown_r"] / v["height"], lambda v: v["height"])
        )
        share = np.array([v["share"] for v in kinds])
        gap = np.abs(ratio[None] - (trees.crown[mine] / trees.height[mine])[:, None])
        off = np.abs(np.log(trees.height[mine][:, None] / high[None]))
        near = gap <= TREE_RATIO
        fits = near & (off <= math.log(TREE_HEIGHT))
        weight = np.where(fits, share, 0.0)
        total = weight.sum(axis=1)
        reach = np.cumsum(weight / np.where(total > 0, total, 1.0)[:, None], axis=1)
        by_share = np.argmax(fits & (number[mine][:, None] < reach), axis=1)
        last = len(kinds) - 1 - np.argmax(fits[:, ::-1], axis=1)
        by_share = np.where((fits & (number[mine][:, None] < reach)).any(axis=1), by_share, last)
        tallest = np.argmin(np.where(near, off, np.inf), axis=1)
        nearest = np.argmin(gap, axis=1)
        chosen = np.where(total > 0, by_share, np.where(near.any(axis=1), tallest, nearest))
        out[mine] = np.where(unsure[mine] & (total > 0), -1, own[chosen])
    return out


def species(kit, trees):
    """Each tree's species, "" where it is not certain."""
    names = np.array([v["species"] for v in kit["variants"]] + [""], dtype=object)
    return names[variants(kit, trees)]


def trunk_widths(kit, trees, up=1.3):
    """The least width across each tree's trunk at chest height, as the page draws it: its variant's own, scaled to the
    tree (template_b.html uFit). 0 where the variant is not certain."""
    out = np.zeros(len(trees.at))
    turn = np.radians(np.arange(0.0, 180.0, 15.0))
    across = np.column_stack([np.cos(turn), np.sin(turn)])
    picked = variants(kit, trees)
    for k in np.unique(picked[picked >= 0]):
        v = kit["variants"][k]
        level = v["levels"][0]
        wood = np.asarray(level["pos"], float)[
            np.asarray(level["idx"])[np.asarray(level["attr"])[np.asarray(level["idx"])[:, 0], 0] == 0]
        ]
        for t in np.flatnonzero(picked == k):
            out[t] = _width_at(wood, up * v["height"] / trees.height[t], across) * trees.crown[t] / v["crown_r"]
    return out


def _width_at(tris, y, across):
    """The least width, over some directions, of the trunk where triangles cut the level y: the widest stem there, with any
    that stand into it, as a yew's grown-together ones do."""
    cut = tris[(tris[:, :, 1].min(axis=1) < y) & (tris[:, :, 1].max(axis=1) > y)]
    if not len(cut):
        return 0.0
    a, b = (np.concatenate([cut[:, k] for k in order]) for order in ((0, 1, 2), (1, 2, 0)))
    label = np.tile(welded(cut, 1e-3), 3)
    own = (a[:, 1] - y) * (b[:, 1] - y) < 0
    t = ((y - a[own, 1]) / (b[own, 1] - a[own, 1]))[:, None]
    at = (a[own] + t * (b[own] - a[own]))[:, [0, 2]]
    stems = [at[label[own] == k] for k in np.unique(label[own])]
    width = lambda pts: float(np.ptp(pts @ across.T, axis=0).min())  # noqa: E731
    main = max(stems, key=width)
    joined = [s for s in stems if math.dist(s.mean(axis=0), main.mean(axis=0)) < (width(s) + width(main)) / 2]
    return width(np.concatenate(joined))


# ---------------------------------------------------------------- what each tour caption names (issue #18)
class Subject(NamedTuple):
    """What a caption names, for framing: assets, clearings, castle parts, or a finder of its (low, high) corners."""

    assets: tuple = ()
    towers: tuple = ()
    wings: tuple = ()
    clearing: str = ""
    box: object = None


def _box(pts):
    return np.array([np.min(pts, axis=0), np.max(pts, axis=0)])


def _on_ground(world, plan, up=2.0):
    plan = np.asarray(plan, float)
    y = world.page_ground()(plan[:, 0], plan[:, 1])[0]
    return _box(np.concatenate([np.column_stack([plan[:, 0], y + h, plan[:, 1]]) for h in (0.0, up)]))


def lake_box(world):
    f = G._local(world)
    wet = G.lake_water(world)
    lake = float(world.data()["meta"]["lake"])
    return np.array([[f["E"][wet].min(), lake, f["N"][wet].min()], [f["E"][wet].max(), lake, f["N"][wet].max()]])


@functools.lru_cache(maxsize=None)
def forest_body(world):
    """(the page's Forest layer's grid, which of its squares are the Forbidden Forest): the largest dense wood once the paths
    through it are closed over, which joins the hut's side, the Forest path and the two named clearings, and no other wood."""
    import mesh_source as ms
    from scipy import ndimage as ndi

    data = world.data()
    around = np.ones((3, 3), bool)
    lab, _ = ndi.label(ndi.binary_closing(ms.decode(data["tex"]["forest"])[..., 0] > 127, around), around)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return ms.Grid(data["meta"]["forest"]), lab == int(np.argmax(sizes))


def in_forest(world, pts):
    grid, body = forest_body(world)
    return body[
        tuple(np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(grid.to_texel(pts[:, 0], pts[:, 1]), body.shape))
    ]


def forest_box(world):
    grid, body = forest_body(world)
    e, n = grid.to_world(*np.nonzero(body))
    return _on_ground(world, np.column_stack([e, n]), up=21.0)  # frag1.glsl treeH: no tree is taller


HIGH_STREET_HALF_M = 6.0


def high_street_shops(world):
    """The named buildings whose fronts stand on the High Street."""
    import mesh_village

    line = G.high_street(world).line
    return tuple(a for a in mesh_village.SHOPS if line.distance(_point(G.front(world, a)[0])) < 25.0)


def high_street_box(world):
    line = np.array(G.high_street(world).line.buffer(HIGH_STREET_HALF_M).exterior.coords)
    box = _on_ground(world, line)
    fronts = [_box(world.payload_part(a)[0].reshape(-1, 3)) for a in high_street_shops(world)]
    return _box(np.concatenate([box, *fronts]))


def village_assets():
    import mesh_village

    return ("village-house", "village-wing", *mesh_village.SHOPS)


def village_near(world, pts, near=200.0):
    """Which points lie this near the High Street: the village's, without the farms' about it."""
    from scipy.spatial import cKDTree

    line = G.high_street(world).line
    street = cKDTree([line.interpolate(s).coords[0] for s in np.arange(0.0, line.length, 5.0)])
    return street.query(pts[:, [0, 2]], distance_upper_bound=near)[0] < near


def village_box(world):
    pts = np.concatenate([world.payload_part(a)[0].reshape(-1, 3) for a in village_assets()])
    return _box(pts[village_near(world, pts)])


def _point(at):
    from shapely.geometry import Point

    return Point(*at)


def cave_at(world):
    return np.array(next(p["p"] for p in world.data()["meta"]["extras"]["poi"] if p["name"] == "Sirius's cave"), float)


def cave_box(world):
    """The ground 30 m round the cave's place: it is a mark on the regional ground, with no geometry of its own."""
    at = cave_at(world)
    turn = np.radians(np.arange(0.0, 360.0, 15.0))
    return _on_ground(world, at + 30.0 * np.column_stack([np.sin(turn), np.cos(turn)]))


CAPTIONS = {
    "Hogwarts Castle": Subject(assets=("castle",)),
    "The Lake": Subject(box=lake_box),
    "Durmstrang ship": Subject(assets=("ship",)),
    "Gryffindor Tower": Subject(towers=("gryffindor-tower",)),
    "Hogsmeade station": Subject(assets=("station",)),
    "North Tower": Subject(towers=("north-tower",)),
    "Greenhouses": Subject(assets=("greenhouses-north", "greenhouses-5b")),
    "Whomping Willow": Subject(assets=("willow",)),
    "Forbidden Forest": Subject(box=forest_box),
    "Aragog's hollow": Subject(clearing="aragogs-hollow"),
    "Grawp's clearing": Subject(clearing="grawps-clearing"),
    "Sirius's cave": Subject(box=cave_box),
    "Entrance Hall": Subject(wings=("main-doors",)),
    "West Tower (Owlery)": Subject(towers=("west-tower",)),
    "Hagrid's hut": Subject(assets=("hut",)),
    "Astronomy Tower": Subject(towers=("astronomy-tower",)),
    "Quidditch pitch": Subject(assets=("pitch",)),
    "Winged-boar gates": Subject(assets=("gates",)),
    "Hogsmeade": Subject(box=village_box),
    "Hogsmeade High Street": Subject(box=high_street_box),
    "Shrieking Shack": Subject(assets=("shrieking-shack",)),
    "Dumbledore's tomb": Subject(assets=("tomb",)),
}


def wing_tris(world, name):
    """A wing's masonry, from its base to its roof."""
    tris, attr, _ = world.payload_part("castle")
    m = mass(world, name)
    mid = tris.mean(axis=1)[:, [0, 2]]
    own = (attr[:, 0] == 4) & (m.off(mid) < 0.5)
    for t in (*TOWERS, "heads-tower"):
        _, at, r = tower_circle(world, t)
        own &= np.hypot(*(mid - at).T) > 1.05 * r
    return tris[own]


def bounds(world, caption):
    """The (low, high) corners, in world (east, height, north), of what a tour caption names."""
    s = CAPTIONS[caption]
    boxes = [_box(world.payload_part(a)[0].reshape(-1, 3)) for a in s.assets]
    boxes += [_box(tower_tris(world, t).reshape(-1, 3)) for t in s.towers]
    boxes += [_box(wing_tris(world, w).reshape(-1, 3)) for w in s.wings]
    if s.clearing:
        boxes.append(_on_ground(world, np.array(G.clearing(world, s.clearing).exterior.coords)))
    if s.box:
        boxes.append(s.box(world))
    return _box(np.concatenate(boxes))


# ---------------------------------------------------------------- the list
def _windows(where):
    return lambda world: found(
        f"window of {where}",
        in_tower(world, where) if where in TOWERS or where == "heads-tower" else in_wing(world, where),
    )


def _deck(where):
    def find(world):
        d = deck(world, where)
        lo, hi = (np.array([d.at[0] + s * d.radius, y, d.at[1] + s * d.radius]) for s, y in ((-1, d.floor), (1, d.top)))
        return [Piece(np.array([d.at[0], d.floor, d.at[1]]), np.zeros(2), 2 * d.radius, d.top - d.floor, lo, hi)]

    return find


def _shop(asset, what):
    return lambda world: {"doors": shop_doors, "windows": shop_windows, "sign": shop_sign}[what](world, asset)


SHOP_NAMES = {
    "three-broomsticks": "the Three Broomsticks",
    "hogs-head": "the Hog's Head",
    "honeydukes": "Honeydukes",
    "zonkos": "Zonko's",
    "post-office": "the Post Office",
    "dervish-and-banges": "Dervish and Banges",
    "gladrags": "Gladrags",
    "scrivenshafts": "Scrivenshaft's",
    "puddifoots": "Madam Puddifoot's",
}
TOWER_NAMES = {
    "astronomy-tower": "the Astronomy Tower",
    "gryffindor-tower": "Gryffindor Tower",
    "north-tower": "the North Tower",
    "ravenclaw-tower": "Ravenclaw Tower",
    "west-tower": "the West Tower",
}
WING_NAMES = {
    "great-hall": "the Great Hall",
    "east-wing": "the east wing",
    "west-wing": "the west wing",
    "hospital-wing": "the hospital wing",
    "north-battlements": "the North Battlements' range",
    "keep": "the keep",
}
# the rows that need each part: what they say is seen from it, goes through it, or stands on it
ROWS = {
    "castle/whole/upper-windows": (
        "dh30-classroom-window-figure-flying",
        "gof31-upper-castle-window-look",
        "ootp38-succession-corridor-windows-gives",
        "poa6-lake-water-seen-southerly",
        "ps11-someone-pitch-seen-castles",
        "redo2b-giant-upper-floor-attack",
        "poa21-lakeshore-reached-willow-castle",
        "ootp31-castle-including-astronomy-tower",
        "gof29-least-suitably-placed-upper",
        "poa15-tower-window-lawn-forest",
        "poa21-enough-high-windows-shore",
    ),
    "castle/whole/courtyards": ("cos6-castle-contains-open-air", "redo2d-castle-courtyard-usable-space"),
    "castle/lit-windows-dusk/panes": (
        "cos5-base-entrance-steps-ron",
        "gof12-night-castle-show-numerous",
        "dh30-least-illuminated-castle-visible",
        "dh24-also-occasions-lamp-seen",
    ),
    "castle/gryffindor-tower/windows": (
        "ootp29-dormitory-window-beside-nevilles",
        "ootp29-early-morning-harry-looks",
        "poa15-willow-visible-gryffindor-dormitory",
        "ootp29-shoreside-beech-visible-upper",
    ),
    "castle/gryffindor-tower/turret-windows": ("redo2a-gryffindor-bed-sky-view",),
    "castle/west-tower/windows": ("gof15-windows-circular-owlery-open",),
    "castle/west-tower/owlery-windows": ("gof15-owlery-high-west-tower", "gof15-windows-circular-owlery-open"),
    "castle/west-tower/roof": (
        "poa21-buckbeak-land-battlements-high",
        "poa22-battlements-buckbeak-lands-give",
        "gof15-owlery-high-west-tower",
    ),
    "castle/astronomy-tower/roof": (
        "ootp31-astronomy-examination-pupils-see",
        "ootp31-castle-including-astronomy-tower",
        "ootp31-entrance-lawn-observed-astronomy",
        "redo2a-astronomy-battlement-wall",
        "hbp27-exterior-door-off-astronomy",
        "new-castle-grounded-towers",
        "hbp29-person-reach-ground-below",
    ),
    "castle/heads-tower/office-windows": ("hbp25-high-office-also-admits", "ootp37-mountain-horizon-over-sun"),
    "castle/great-hall/windows": ("cos5-base-entrance-steps-ron", "dh36-morning-light-enter-great"),
    "castle/east-wing/windows": ("ootp30-east-wing-high-enough", "new-castle-three-wings"),
    "castle/west-wing/windows": ("new-castle-three-wings",),
    "castle/hospital-wing/windows": ("new-hospital-wing-rise",),
    "castle/north-battlements/windows": ("dh31-castles-north-side-battlements",),
    "castle/main-doors/doors": (
        "cos5-main-entrance-substantial-oak",
        "new-hospital-wing-rise",
        "redo2c2-great-hall-right-of-entry",
        "new-entrance-admits-evening-sun",
        "ootp31-entrance-lawn-observed-astronomy",
        "ootp30-forest-trees-visible-front",
        "ootp33-evening-walk-doors-towards",
        "poa15-standing-team-field-able",
        "redo2a-entrance-hall-light-outward",
    ),
    "castle/main-doors/steps": (
        "cos5-base-entrance-steps-ron",
        "ootp31-entrance-lawn-observed-astronomy",
        "ootp30-front-doors-top-steps",
        "poa16-castle-steps-visible-hagrids",
        "ootp11-stone-steps-rise-approach",
        "ootp33-front-doors-down-steps",
        "redo2a-castle-exit-stone-steps",
        "gof26-lawn-below-steps-opposite",
        "hbp8-gates-lantern-bobbing-castles",
        "redo-forest-hideout-castle-steps-view",
        "redo2a-cabin-view-sunlit-descending-beard",
    ),
    "castle/main-doors/windows": ("cos5-base-entrance-steps-ron",),
    "castle/flitwicks-office/windows": ("redo2a-upper-window-climb-out",),
    "castle/broomshed-pend/gates": ("ps13-exterior-broom-storage-reachable", "poa15-broomsheds-door-harry-look"),
    "transport/station-building/road-door": (
        "new-station-separated-exits",
        "redo2c2-grounds-access-entrances",
        "ootp10-otherwise-dark-station-dimly",
    ),
    "transport/station-building/platform-doors": ("new-station-separated-exits",),
    "transport/station-building/windows": ("ootp10-otherwise-dark-station-dimly",),
    "transport/station-platform/lake-end": ("new-station-separated-exits", "ootp10-pines-walk-lake"),
    "transport/coach/all": ("redo-train-front-prefects-carriage", "ootp10-train-includes-more-five"),
    "transport/coach/front": ("redo-train-front-prefects-carriage",),
    "transport/coach/windows": ("redo2b-railway-passenger-window",),
    "transport/guards-van-se/van": ("redo-train-front-prefects-carriage",),
    "transport/engine-tender/engine": ("redo-train-front-prefects-carriage",),
    "grounds/hut-front/doors": (
        "ootp29-dormitory-window-beside-nevilles",
        "ootp31-astronomy-examination-pupils-see",
        "poa21-spot-ten-feet-forest",
        "poa16-back-door-opens-directly",
        "gof16-open-ground-lies-about",
        "ootp30-pitch-stands-cabin-seen",
        "new-cabin-door-swing-and-width",
        "ootp38-person-dog-get-round",
    ),
    "grounds/hut-front/windows": (
        "ootp11-look-towards-hagrids-windows",
        "poa16-castle-steps-visible-hagrids",
        "gof21-hagrids-windows-glazed",
        "hbp22-look-out-rear-window",
        "ootp20-cabin-illuminated-window-panes",
        "ootp20-window-immediately-beside-entrance",
        "ootp11-cabins-lit-windows-seen",
        "gof16-rain-barrel-reachable-house",
        "redo2a-cabin-crowd-window-capacity",
        "redo2c2-cabin-window-parking-outlook",
    ),
    "grounds/harbour-mouth/opening": (
        "ps6-reason-boat-passengers-duck",
        "ps6-low-opening-cliff-screened",
        "ps6-opening-let-boat-continue",
    ),
    "grounds/gates-outside/pillars": ("ootp16-stone-pillars-support-winged", "ootp11-lane-between-station-gates"),
    "grounds/gates-outside/boars": ("ootp16-stone-pillars-support-winged", "ootp11-lane-between-station-gates"),
    "grounds/gates-outside/leaves": ("dh30-high-openwork-iron-gates", "hbp8-paired-gates-secured-shut"),
    "grounds/changing-rooms/doors": ("ps13-exterior-broom-storage-reachable", "poa8-changing-rooms-stand-edge"),
    "grounds/changing-rooms/windows": ("ootp18-least-changing-room-used",),
    "grounds/hoops/goals": (
        "ps10-each-end-three-gold",
        "ps10-goals-approximately-feet-tall",
        "poa15-spectators-stand-sit-behind",
    ),
    "willow/roots/hole": ("poa17-human-sized-opening-base", "new-willow-gap-outlooks"),
    "willow/limbs/knot": (
        "poa17-low-height-reachable-knot",
        "redo2a-willow-branch-operated-knot",
        "redo2b-willow-identifiable-knot",
    ),
    "village/three-broomsticks/windows": ("hbp27-rosmerta-see-high-street", "dh28-inn-also-night-window"),
    "village/three-broomsticks/doors": ("hbp27-three-broomsticks-opens-directly",),
    "village/hogs-head/windows": ("ootp37-hogs-head-inn-least", "ootp16-bar-projecting-grimy-glazed"),
    "village/hogs-head/doors": (
        "ootp37-hogs-head-inn-least",
        "redo2a-hogshead-side-street-entry",
        "new-hogshead-morning-sun-entry",
    ),
    "village/hogs-head/sign": ("ootp16-hogs-head-displays-wooden",),
    "village/honeydukes/windows": ("poa10-honeydukes-subdivided-windows", "ootp25-villages-main-street-shopfronts"),
    "village/dervish-and-banges/windows": ("redo2a-dervish-poster-window", "new-dervish-equipment-shop"),
    "village/scrivenshafts/windows": ("ootp16-scrivenshafts-needs-shop-window",),
    "village/puddifoots/doors": ("new-puddifoots-entrance-door",),
    "village/shrieking-shack/clear-window": ("dh32-single-clear-window-castle",),
    "village/shrieking-shack/door": ("poa14-outside-shack-cannot-simply",),
}
SPECIES_ROWS = {  # and those that need the trees by species (species())
    "scots-pine": ("ootp10-pines-walk-lake", "ootp30-grawps-place-lies-far"),
    "yew": ("ootp21-mature-yews-stand-together",),
    "beech": (
        "ootp28-shade-giving-beech-grows",
        "ps13-climbable-leafy-beech-overlook",
        "ootp29-shoreside-beech-visible-upper",
    ),
    "oak": (
        "ps15-forest-contains-old-branching",
        "ps15-large-oak-trees-grow",
        "new-flying-lesson-oak",
        "redo2b-crouch-tall-oak-cover",
    ),
}
ABSENT = (  # parts that rows mention and the scene leaves out, so there is nothing to name
    Absent("a loose stone figure on the castle's roof", ("new-castle-roof-gargoyles",)),
    Absent("a balcony over a castle courtyard", ("ootp12-court-balcony-cover",)),
    Absent("a pillar in a castle courtyard", ("dh33-courtyard-pillar",)),
    Absent("a door and stair off the Astronomy Tower's roof", ("hbp27-exterior-door-off-astronomy",)),
    Absent("a door and stair off the West Tower's roof", ("poa22-battlements-buckbeak-lands-give",)),
    Absent("a broomshed with a door", ("ps13-exterior-broom-storage-reachable", "poa15-broomsheds-door-harry-look")),
    Absent("doors in the glasshouses", ("ootp13-buildings-doors-large-enough",)),
    Absent("doors in the coaches", ("redo-train-platform-boarding-door",)),
    Absent("a chain and padlock on the gates", ("hbp8-paired-gates-secured-shut",)),
    Absent("curtains in the hut", ("new-cabin-window-curtains",)),
    Absent(
        "a teaching paddock and its gate",
        ("poa6-hagrids-teaching-paddock-climbable", "new-teaching-paddock-gate-and-size"),
    ),
    Absent("a school carriage", ("redo2a-carriage-five-pupil-capacity",)),
    Absent("bushes beside a beech on the lake's shore", ("new-beech-shore-bushes",)),
)

PARTS = {
    p.id: p
    for p in (
        Part(id, title, find, ROWS.get(id, ()))
        for id, title, find in (
            ("castle/whole/windows", "The castle's windows", panes),
            (
                "castle/whole/upper-windows",
                "The castle's windows a storey or more above the ground outside",
                upper_windows,
            ),
            ("castle/whole/courtyards", "The castle's courtyards", courtyards),
            ("castle/lit-windows-dusk/panes", "The castle's windows that light up brightly at dusk", lit_panes),
            *((f"castle/{t}/windows", f"The windows of {n}", _windows(t)) for t, n in TOWER_NAMES.items()),
            ("castle/gryffindor-tower/turret-windows", "The windows of Gryffindor Tower's three turrets", turret_windows),
            (
                "castle/west-tower/owlery-windows",
                "The top storey's windows of the West Tower, the Owlery's",
                lambda w: top_storeys(in_tower(w, "west-tower"), 1),
            ),
            *(
                (f"castle/{t}/roof", f"The flat roof of {n}, and the parapet round it", _deck(t))
                for t, n in TOWER_NAMES.items()
                if t != "north-tower"
            ),  # the North Tower has a dome
            ("castle/heads-tower/windows", "The windows of the Head's tower", _windows("heads-tower")),
            (
                "castle/heads-tower/office-windows",
                "The two highest storeys' windows of the Head's tower, the office's",
                lambda w: top_storeys(in_tower(w, "heads-tower"), 2),
            ),
            ("castle/heads-tower/garden-door", "The Head's tower's door to the Physick Garden", garden_door),
            *((f"castle/{m}/windows", f"The windows of {n}", _windows(m)) for m, n in WING_NAMES.items()),
            ("castle/main-doors/doors", "The castle's main doors", main_doors),
            ("castle/main-doors/steps", "The main doors' steps, from the landing down", treads),
            ("castle/main-doors/windows", "The windows of the front with the main doors", _windows("main-doors")),
            (
                "castle/flitwicks-office/windows",
                "The windows by the plan's label for Flitwick's office",
                lambda w: found(
                    "window by Flitwick's office",
                    [
                        p
                        for p in in_wing(w, "flitwicks-office")
                        if math.dist(p.plan, plan_labels(w)["FO"]) < OFFICE_WINDOWS_M
                    ],
                ),
            ),
            ("castle/broomshed-pend/gates", "The gates of the broomshed pend", pend_gates),
            (
                "transport/station-building/road-door",
                "The station's narrow door onto the road",
                lambda w: station_doors(w, True),
            ),
            (
                "transport/station-building/platform-doors",
                "The station's doors onto the platform",
                lambda w: station_doors(w, False),
            ),
            ("transport/station-building/windows", "The station's windows", named("station", "dim-glass")),
            (
                "transport/station-platform/lake-end",
                "The end of the platform where the way to the lake leaves it",
                lambda w: platform_end(w, True),
            ),
            ("transport/station-platform/far-end", "The other end of the platform", lambda w: platform_end(w, False)),
            ("transport/coach/all", "The passenger coaches, from the back of the train", lambda w: vehicle(w, "coach")),
            ("transport/coach/front", "The passenger coach nearest the locomotive", lambda w: vehicle(w, "coach", -1)),
            ("transport/coach/windows", "The carriages' windows", named("train", "lamplit-glass")),
            ("transport/guards-van-nw/van", "The guards' van behind the coaches", lambda w: vehicle(w, "van", 0)),
            (
                "transport/guards-van-se/van",
                "The guards' van between the coaches and the locomotive",
                lambda w: vehicle(w, "van", -1),
            ),
            ("transport/engine-tender/engine", "The locomotive", lambda w: vehicle(w, "engine")),
            ("transport/engine-tender/tender", "Its tender", lambda w: vehicle(w, "tender")),
            ("grounds/hut-front/doors", "The faces of the hut's doors", hut_doors),
            ("grounds/hut-front/windows", "The hut's windows", named("hut", "dim-glass")),
            ("grounds/harbour-mouth/opening", "The harbour's opening in the cliff", harbour_mouth),
            (
                "grounds/gates-outside/pillars",
                "The stone pillars of the gates, up to the boars",
                standing("gates", "pale-stone", cell=1.5),
            ),
            ("grounds/gates-outside/boars", "The winged boars on the gates' pillars", standing("gates", "boar-stone")),
            ("grounds/gates-outside/leaves", "The iron leaves of the gates", standing("gates", "black-iron", cell=1.0)),
            (
                "grounds/changing-rooms/doors",
                "The doors of the pitch's changing rooms",
                named("pitch", "changing-room-door", height=1.6),
            ),
            (
                "grounds/changing-rooms/windows",
                "The windows of the pitch's changing rooms",
                named("pitch", "dim-glass", width=0.5),
            ),
            ("grounds/hoops/goals", "The six goals", standing("pitch", "gold", cell=1.5)),
            ("willow/roots/hole", "The gap at the Willow's roots", standing("willow", "willow-root-hole")),
            ("willow/limbs/knot", "The knot on the Willow's trunk", named("willow", "willow-knot")),
            *(
                (f"village/{a}/{k}", f"The {k} of {n}", _shop(a, k))
                for a, n in SHOP_NAMES.items()
                for k in ("doors", "windows", "sign")
            ),
            (
                "village/shrieking-shack/clear-window",
                "The Shrieking Shack's one window that is not boarded",
                lambda w: shop_windows(w, "shrieking-shack"),
            ),
            ("village/shrieking-shack/door", "The Shrieking Shack's boarded door", _shop("shrieking-shack", "doors")),
        )
    )
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", type=str, help="also write each part's box and each caption's bounds here")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world

    listed = {}
    for part in PARTS.values():
        some = part.find(world)
        box = _box(np.concatenate([[p.lo, p.hi] for p in some]))
        listed[part.id] = {
            "title": part.title,
            "pieces": len(some),
            "rows": list(part.rows),
            "box": box.round(2).tolist(),
        }
        print(f"{part.id:46} {len(some):5}  {', '.join(part.rows)}")
    captions = {c: bounds(world, c).round(2).tolist() for c in CAPTIONS}
    for kind, rows in SPECIES_ROWS.items():
        print(f"{'trees: ' + kind:46} {'':5}  {', '.join(rows)}")
    for a in ABSENT:
        print(f"{'not in the scene':46} {'':5}  {a.what}: {', '.join(a.rows)}")
    rows = {r for p in PARTS.values() for r in p.rows} | {r for some in SPECIES_ROWS.values() for r in some}
    print(f"{len(listed)} parts, {len(captions)} tour captions, {len(rows)} rows")
    if args.json:
        write_atomic(args.json, (json.dumps({"parts": listed, "captions": captions}, indent=1) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
