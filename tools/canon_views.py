"""The book register's visual check: a camera on every row, the row's stills shot on the finished page, a vision judge's
verdict on each row through the Copilot SDK, and the seats' verdicts merged into canon_scorecard.json, which the
scorecard page (tools.scorecard) is drawn from.

    python -X utf8 -m tools.canon_views shoot [--gpu nvidia|amd] [--only ROW,PREFIX*,...] [--reframe] [--reshoot]
    build\\judge-venv\\Scripts\\python.exe -X utf8 -m tools.canon_views judge SEAT MODEL [--effort E] [--only ...]
        [--sample N] [--workers N] [--retries N] [--runs N] [--unsettled] [--fresh]
    python -X utf8 -m tools.canon_views assemble SEAT ... [--out canon_scorecard.json]
    python -X utf8 -m tools.canon_views remeasure              # measure again and put the results into the scorecard
    python -X utf8 -m tools.canon_views compare SEAT ...       # each seat's agreement with the register's `holds`

`shoot` gives each row the stills it lacks and writes them into canon.json as `still` checks (anchor, a target offset
from it with its height above the lake, bearing, elevation, distance, hour, look_for), marked `by` AUTO_BY:
- the row's own live stills (not superseded) are kept and shot as they are;
- a live `los` check whose `from` and `to` are inventory objects gets a view from the first object (at least EYE_M above
  the ground) to the second;
- the row's anchor (its first live check's anchor that is an inventory object, else its object's) gets a close-up and a
  context view, framed as the inspection frames the object (tools.inspection.shoot: its own views, else each side in
  turn, the sun's first, until the G-buffer shows the subject clearly; a tree species on its nearest tree that stands
  apart).
Rows whose assertion is about evening sunlight or a sunset (LOW_SUN) are shot at the first hour from 17:00 with the sun at
most LOW_SUN_DEG up; rows about the dark (NIGHT) at DUSK, every lamp lit, with a close-up by day as well; others at
the object's own hour. Every still's camera is placed (place) before it is kept: if BLOCKED or more of its frame ends
within NEAR_M on something other than sky, the eye moves along its line, towards the target (STEPS_M) or away from
it (BACK_OFF), until clear. Each rendered still is probed again; one still blocked is reported and never shown to a
judge.
Stills are then rendered once per distinct camera into build/canon/shots (1920x1080, paused, no HUD), and
build/canon/views.json records each row's images with their eye, target and hour in world metres, and the page hash.
The run holds its GPU's lock (locks.gpu_work).

`judge` gives each row to MODEL in a fresh session of its own, with no tools: the row's brief (its assertion, reading and
alternatives, its quoted passages and White Hound's statements from the local cache, what to look for; never the
register's verdict or the audits' measurements) and its images attached. The answer is structured output whose schema
names VERDICTS and only the row's own image files. A verdict is then checked (a confidence in 0-1, an image cited unless
it cannot tell, the no-text scan over its reason); a refused one goes back to the model in the same session, up to
--retries times. Each run is appended to build/canon/judge/SEAT.jsonl as it comes, with the images it was shown and
its AI credits, so a run resumes where it stopped and a row whose stills change is judged again; --runs N judges each
row until it has N distinct calls, and the seat's verdict is their majority (majority). Calls are captured by exact
request under that seat's judge directory: model, effort, prompt, output contract and ordered decoded image pixels.
An identical request can reuse a captured call across page hashes, but never count the same call twice in one page's
runs. `--fresh` bypasses captures and clears the seat log for this invocation. build/canon/verdicts/SEAT.json is then
written from it. When a row's images carry labels (tools.canon_arms shoot --labels: where each of the row's named places
falls in the frame, from the scene's own model, via project and sighting), the brief gives them; a labelled run is
logged as such and never counted as an unlabelled one. The SDK needs Python 3.11 or later,
so `judge` runs in its own environment (requirements-judge.lock.txt). `assemble` (also `refresh`) makes no model calls:
it merges exact-request evidence, coverage reviews and executed measurements into canon_scorecard.json. The shared
canon_evidence policy decides supported pass, supported failure or unresolved. A row that its evidence no longer judges on
the current page keeps its last judged result, with that page's version, as `last_judged`. `remeasure` needs no stored
calls, GPU or model: it runs every measurement on the current page (tools.canon_measurements), puts the results into the
scorecard, touching only the measured rows, whose image reviews stay as they were, and says which came out differently.
Historical `measured-only` and
`trustworthy` fields remain diagnostics, not proof of a measurement or canonical compliance. Nothing here changes
a row's `holds`: the scorecard reports.
"""
import argparse
import asyncio
import collections
import datetime
import hashlib
import io
import json
import math
import random
import re
import sys
import uuid
from pathlib import Path

from tools import canon, canon_evidence as E, scorecard
from tools.paths import BUILD, PAGE, ROOT, page_tag, write_atomic

OUT = BUILD / "canon"
SHOTS = OUT / "shots"
VIEWS = OUT / "views.json"
INVENTORY = BUILD / "inspection" / "inventory.json"
JUDGE_LOG = OUT / "judge"
JUDGE_HOME = OUT / "judge-home"         # the Copilot runtime's own state for the judges' sessions
VERDICT_DIR = OUT / "verdicts"
REQUEST_CACHE = "request-cache"
SCORECARD = ROOT / "canon_scorecard.json"
AUTO_BY = "auto-framed (tools.canon_views)"
ADOPTED_BY = "judge-suggested, adopted from arm {arm} (tools.canon_arms)"
VERDICTS = ("holds", "shows", "omits", "cannot-tell")
EYE_M = 1.7                         # a sightline's eye stands at least this far above the ground under it
DUSK = 21.5                         # tools.inspection.inventory.DUSK: every lamp lit
NIGHT = re.compile(r"\b(night|dark|darkness|dusk|nightfall|lit|lamps?|lamplit|lanterns?|candles?|moon|moonlit|"
                   r"evening|sunset|twilight|glow(?:s|ing)?|illuminated)\b", re.I)
LOW_SUN = re.compile(r"\b(evening|sunset|setting)\b.*\bsun|\bsun\w*\b.*\b(evening|sunset|setting)\b|\bsunset\b", re.I)
LOW_SUN_DEG = 6.0                   # a low-sun still: the first hour from 17:00 with the sun this far up or less
NEAR_M = 6.0                        # a still is blocked when BLOCKED of its frame ends on something nearer than this
BLOCKED = 0.5
STEPS_M = (0.0, 3.0, 6.0, 12.0, 24.0, 48.0)   # a blocked eye moves this far along its line towards its target, in turn
BACK_OFF = (1.5, 2.5, 4.0)          # ...or stands this many times as far from its target
HIDDEN_RATIO = 0.75                 # a point is hidden when the ray through it ends this short of it (and short by more
                                    # than its own size): a target sits in its object, so the ray ends on its surface
RAISE_M = (10.0, 25.0, 50.0)        # a camera whose target is hidden may also rise this far, in turn
MAX_MOVE_M = 150.0                  # no placement moves a camera farther than this: beyond it, it is another view
EFFORT = "high"
WORKERS = 6                         # rows judged at once
TURN_S = 600                        # longest wait for one answer
PRECISION = 2
REQUEST_VERSION = 1
JUDGE_POLICY_VERSION = 2


# ---------------------------------------------------------------------------------------------------- cameras as data
def live(row):
    """The row's checks that are not superseded (all of them if every one is)."""
    return [c for c in row["check"] if not c.get("superseded")] or row["check"]


def anchor_of(row, inventory):
    """The inventory object a row's cameras frame: its first live check's anchor (or from/to) that is one, else the
    first of its object's inventory ids; None if it names none."""
    for c in live(row):
        for k in ("anchor", "to", "from"):
            if c.get(k) in inventory:
                return c[k]
    return next((i for i in row["object"].get("inventory", []) if i in inventory), None)


def sightline(row, inventory):
    """(from, to) inventory ids of the row's first live los check between two inventory objects, else None. A tour
    still has no place of its own to stand at, so it is no eye."""
    for c in live(row):
        if c["kind"] == "los" and c.get("from") in inventory and c.get("to") in inventory and c["from"] != c["to"] \
                and inventory[c["from"]].kind != "tour":
            return c["from"], c["to"]
    return None


def look_for(row):
    """What a still asks its viewer to look for (canon_evidence.look_for). These are already the register's own words,
    so they pass its no-text scan."""
    return E.look_for(row)


def hour_of(row, default):
    """A row's hour: "low sun" (a named hour) for evening sunlight or a sunset, DUSK for the dark, else `default`."""
    if LOW_SUN.search(row["assertion"]):
        return "low sun"
    return DUSK if NIGHT.search(row["assertion"]) else default


def to_still(anchor, anchor_xz, lake, eye, target, hour, look, role):
    """A `still` check for a camera at `eye` aimed at `target` (world east, height, north): the target as an offset
    from the anchor's point with its height above the lake, and the camera's bearing, elevation and distance from it."""
    d = [eye[k] - target[k] for k in range(3)]
    flat = math.hypot(d[0], d[2])
    r = PRECISION
    return {"kind": "still", "anchor": anchor,
            "target": {"de": round(target[0] - anchor_xz[0], r), "dn": round(target[2] - anchor_xz[1], r),
                       "h": round(target[1] - lake, r)},
            "eye_offset": {"de": round(eye[0] - anchor_xz[0], r), "dn": round(eye[2] - anchor_xz[1], r),
                           "h": round(eye[1] - lake, r)},
            "above": "lake", "bearing": round(math.degrees(math.atan2(d[0], d[2])) % 360.0, r),
            "elevation": round(math.degrees(math.atan2(d[1], flat)), r), "distance": round(math.hypot(flat, d[1]), r),
            "hour": hour, "look_for": look, "role": role, "by": AUTO_BY}


def resolve_still(still, anchor_xz, lake):
    """(eye, target) in world metres of a still: the inverse of to_still."""
    t = still.get("target") or {}
    target = (anchor_xz[0] + t.get("de", 0.0), lake + t.get("h", 0.0), anchor_xz[1] + t.get("dn", 0.0))
    a, e, dist = math.radians(still["bearing"]), math.radians(still["elevation"]), still["distance"]
    eye = (target[0] + dist * math.cos(e) * math.sin(a), target[1] + dist * math.sin(e),
           target[2] + dist * math.cos(e) * math.cos(a))
    if "eye_offset" in still:
        p = still["eye_offset"]
        eye = (anchor_xz[0] + p["de"], lake + p["h"], anchor_xz[1] + p["dn"])
    return tuple(round(v, PRECISION) for v in eye), tuple(round(v, PRECISION) for v in target)


def retired_stills(row):
    return [c for c in row["check"] if c["kind"] == "still" and c.get("superseded")
            and (is_adopted(c) or c.get("by") == AUTO_BY)]


def frame_matches_retired_still(frame, still, inventory, lake):
    anchor = inventory.get(still.get("anchor"))
    if anchor is None:
        return False
    at = anchor["at"] if isinstance(anchor, dict) else anchor.at
    anchor_xz = (at[0], at[2])
    encoded = to_still(still["anchor"], anchor_xz, lake, frame["eye"], frame["at"], frame["hour"],
                       frame.get("look_for", ""), frame.get("role", ""))
    fields = ("target", "bearing", "elevation", "distance", "hour")
    if all(encoded.get(field) == still.get(field) for field in fields) and (
            "eye_offset" not in still or encoded["eye_offset"] == still["eye_offset"]):
        return True
    eye, target = resolve_still(still, anchor_xz, lake)
    return (frame["hour"] == still["hour"] and math.dist(frame["eye"], eye) <= 0.05
            and math.dist(frame["at"], target) <= 0.05)


def exclude_retired_arm_frames(doc, views, inventory, lake):
    rows = {}
    for row in doc["rows"]:
        rid = row["id"]
        if rid in views["rows"]:
            rows[rid] = [frame for frame in views["rows"][rid]
                         if not any(frame_matches_retired_still(frame, still, inventory, lake)
                                    for still in retired_stills(row))]
    return dict(views, rows=rows)


def lake_level(expected_page_hash):
    page_bytes = PAGE.read_bytes()
    actual_page_hash = hashlib.sha256(page_bytes).hexdigest()[:12]
    if actual_page_hash != expected_page_hash:
        raise SystemExit(f"the page is {actual_page_hash}, not the cameras' page {expected_page_hash}: shoot again")
    page = page_bytes.decode("utf-8")
    marker = "const DATA="
    if page.count(marker) != 1:
        raise ValueError(f"{PAGE}: expected one embedded DATA object")
    start = page.index(marker) + len(marker)
    data, end = json.JSONDecoder().raw_decode(page, start)
    if page[end] != ";":
        raise ValueError(f"{PAGE}: embedded DATA object does not end with a semicolon")
    return float(data["meta"]["lake"])


def load_inventory_positions():
    return {record["id"]: {"at": record["at"]}
            for record in json.loads(INVENTORY.read_text(encoding="utf-8"))}


def camera_file(eye, target, hour):
    key = json.dumps([list(eye), list(target), hour])
    return "cam-" + hashlib.sha256(key.encode()).hexdigest()[:12] + ".png"


GROUND_JS = "([x, z]) => __hog.ground(x, z)"


async def water_at(session, x, z):
    """(bed, surface) of the page's ground at (x, z): the surface is above the bed only where water lies over it."""
    bed, surface = await session.page.evaluate(GROUND_JS, [x, z])
    return bed, surface


def is_underwater(eye, bed, surface):
    """An eye is in water when water lies over the bed there and the eye is more than 0.5 m below its surface; dry
    ground has no water whatever its height against the lake datum."""
    return surface > bed and eye[1] < surface - 0.5


async def in_water(session, eye):
    """The renderer has no underwater view: it lifts such an eye above the surface, so callers skip these cameras."""
    return is_underwater(eye, *await water_at(session, eye[0], eye[2]))


def stills_of(row):
    """The row's live stills: its own first, then the stills adopted from an experiment arm (tools.canon_arms) if it has
    any, else the auto-framed ones."""
    own = [c for c in row["check"] if c["kind"] == "still" and not c.get("superseded")
           and c.get("by") != AUTO_BY and not is_adopted(c)]
    adopted = [c for c in row["check"] if c["kind"] == "still" and is_adopted(c) and not c.get("superseded")]
    adopted = [dict(c, brief=True) if "brief" not in c and re.search(r"from arm (?:brief|[\w-]+-brief) ", c["by"])
               else c for c in adopted]
    auto = [c for c in row["check"] if c["kind"] == "still" and c.get("by") == AUTO_BY and not c.get("superseded")]
    return own + (adopted or auto)


def is_adopted(check):
    return str(check.get("by", "")).startswith(ADOPTED_BY.split("{")[0])


def chosen(rows, only):
    if not only:
        return rows
    return [r for r in rows if any(r["id"].startswith(p[:-1]) if p.endswith("*") else r["id"] == p for p in only)]


# ---------------------------------------------------------------------------------------------------- shooting
LABEL_SKIP = ("tour", "surface", "absence")   # inventory kinds that are no place in a frame
MAX_LABELS = 6
LABEL_SAME_M = 25.0                 # named objects this close together are one place to a judge


def named_objects(row, inventory):
    """The inventory objects a row names, its live checks' first: what a judge is told the place of in each image.
    Conditions (renderer/*, a lit-windows view), the whole setting and ground surfaces are no place."""
    ids = [c.get(k) for c in live(row) for k in ("anchor", "from", "to")] + list(row["object"].get("inventory", []))
    out = []
    for i in ids:
        o = inventory.get(i)
        if o is None or o in out or o.kind in LABEL_SKIP or i.startswith("renderer/") or i == "site/setting" \
                or "-dusk" in i or "-night" in i:
            continue
        if any(math.dist((o.at[0], o.at[2]), (p.at[0], p.at[2])) < max(LABEL_SAME_M, 0.25 * (p.size or 0)) for p in out):
            continue                        # another view of a place already named (the hut and its front, say)
        out.append(o)
    return out[:MAX_LABELS]


async def labels_of(session, objects, eye, target, hour):
    """Where each named object is in a camera's view: [{id, title, seen, at}]. An object the camera stands within or
    beside (nearer than half its size) has no one place in the frame and is left out."""
    view, samples = await probe(session, eye, target, hour)
    out = []
    for o in objects:
        point = await point_of(session, o)
        if math.dist(point, eye) < (o.size or 0.0) / 2:
            continue
        seen, at = sighting(view, samples, point, o.size or 0.0)
        out.append({"id": o.id, "title": o.title, "seen": seen, "at": at})
    return out


def label_line(im):
    parts = []
    for lab in im.get("labels", []):
        if lab["seen"] == "out of frame":
            parts.append(f"{lab['title']} is out of frame")
        else:
            where = f"{round(100 * lab['at'][0])}% across, {round(100 * lab['at'][1])}% down"
            parts.append(f"{lab['title']} is at {where}" if lab["seen"] == "visible"
                         else f"{lab['title']} is behind something nearer, at {where}")
    return f"  - In {im['path']}: " + "; ".join(parts) + "." if parts else None


async def render(session, eye, target, hour, path):
    from tools.inspection import frame, shoot
    yaw, pitch = frame.aim(eye, target)
    frames = await session.page.evaluate(
        "([p, yaw, pitch, h]) => { __hog.camera(p, yaw, pitch); __hog.tod(h); return __hog.frames; }",
        [list(eye), yaw, pitch, hour])
    await session.settle(frames, shoot.SETTLE_FRAMES)
    image = await session.page.screenshot(type="png")
    await check_alive(session, image=image)
    write_atomic(path, image)


MAX_CRASHES = 5                     # page crashes a shoot survives by opening the page again


class PageCrash(RuntimeError):
    pass


ALIVE = """() => { const c = document.querySelector('canvas'), gl = c && (c.getContext('webgl2') || c.getContext('webgl'));
    const lost = !gl || gl.isContextLost();
    return [!!window.__hog && !lost, (window.__hog || {}).error || (lost ? 'the WebGL context was lost' : null)]; }"""


async def check_alive(session, path=None, image=None):
    """RuntimeError when the page has crashed: it no longer answers, reports an error, or rendered a plain white
    frame (a crashed tab's page; no scene is one flat white). A crash must stop the run: every still after it would be
    blank, and every placement probe of it wrong."""
    from PIL import Image, ImageStat
    try:
        state = await asyncio.wait_for(session.page.evaluate(ALIVE), 30)
    except Exception as e:
        state = [False, f"{type(e).__name__}: {e}"]
    white = False
    if path is not None or image is not None:
        import io
        with Image.open(io.BytesIO(image) if image is not None else path) as im:
            stat = ImageStat.Stat(im.convert("L").reduce(8))
            white = stat.mean[0] > 250 and stat.stddev[0] < 1.0
    if not state[0] or state[1] or white:
        if path is not None:
            Path(path).unlink(missing_ok=True)
        raise PageCrash(f"the page crashed while shooting ({state[1] or 'a white frame'})")


async def probe(session, eye, target, hour):
    """(view, samples) of a camera: the probe's view ({res, rot, tanH, jit, pos}) and its grid [(x, y, hit distance,
    material)], x right and y up from the bottom row of the internal resolution."""
    from tools.inspection import frame, shoot
    yaw, pitch = frame.aim(eye, target)
    frames = await session.page.evaluate(
        "([p, yaw, pitch, h]) => { __hog.camera(p, yaw, pitch); __hog.tod(h); return __hog.frames; }",
        [list(eye), yaw, pitch, hour])
    await session.settle(frames, shoot.PROBE_FRAMES)
    grid = await session.page.evaluate(shoot.GRID)
    await check_alive(session)
    return grid["view"], grid["out"]


def near_of(samples):
    return round(sum(1 for _, _, t, m in samples if m != 0 and t < NEAR_M) / max(1, len(samples)), 3)


async def near_share(session, eye, target, hour):
    """The share of a camera's frame (the probe's grid) that ends on something other than sky within NEAR_M."""
    return near_of((await probe(session, eye, target, hour))[1])


def project(view, point):
    """(across, down, distance) of a world point in a probed view: its position as shares of the frame's width from
    the left and height from the top, and its distance from the camera; None behind the camera. The inverse of
    tools.inspection.frame.rays, whose direction through a pixel is [u, v, 1] @ rot."""
    pos, (w, h) = view["pos"], view["res"]
    r = [view["rot"][3 * i:3 * i + 3] for i in range(3)] if len(view["rot"]) == 9 else view["rot"]
    d = [point[k] - pos[k] for k in range(3)]
    dist = math.sqrt(sum(v * v for v in d))
    q = [sum(d[j] * r[i][j] for j in range(3)) for i in range(3)]     # rot is a rotation: its inverse is its transpose
    if q[2] <= 1e-6:
        return None
    u, v = q[0] / q[2], q[1] / q[2]
    x = (u * h / view["tanH"] + w) / 2 - 0.5 - view["jit"][0]
    y = (v * h / view["tanH"] + h) / 2 - 0.5 - view["jit"][1]
    return x / w, 1 - y / h, dist


def sighting(view, samples, point, size=0.0):
    """Where a point is in a probed view: "visible" with (across, down), "hidden" (something nearer ends the ray
    through it) with (across, down), or "out of frame". A point is an object's centre, so a hit within about half the
    object's size before it is the object itself."""
    p = project(view, point)
    if p is None or not (0 <= p[0] <= 1 and 0 <= p[1] <= 1):
        return "out of frame", None
    w, h = view["res"]
    px, py = p[0] * w, (1 - p[1]) * h
    _, _, t, m = min(samples, key=lambda s: (s[0] - px) ** 2 + (s[1] - py) ** 2)
    seen = m == 0 or t >= p[2] - max(4.0, 0.6 * size) or t >= HIDDEN_RATIO * p[2]
    return ("visible" if seen else "hidden"), (round(p[0], 2), round(p[1], 2))


async def clear_eye(session, eye, target, hour):
    """(eye, near share) of a sightline: its eye, else the first eye STEPS_M along the line towards the target (at most
    halfway, EYE_M above the ground) that is not blocked; else the least blocked. An eye at a window or a door stands
    in the wall's mass, and one in a wood among its trunks."""
    return await place(session, eye, target, hour, forward=True)


async def place(session, eye, target, hour, forward=False, need_target=False, size=0.0):
    """(eye, near share): where a still's camera stands. Every still is placed here before it is kept: the eye as
    chosen if its view is clear (under BLOCKED within NEAR_M); else, along its line, first STEPS_M towards the target
    (at most halfway) and then BACK_OFF times as far from it (`forward`: a sightline's eye, which stands in a wall or a
    wood), or the other way round (a framed view, whose subject's own mass may fill a close frame); else the least
    blocked. An eye never goes below EYE_M above the ground. With `need_target`, a view is clear only if its target
    (of `size` metres) is visible from it too, and the eye may also rise RAISE_M."""
    d = [target[k] - eye[k] for k in range(3)]
    length = math.sqrt(sum(v * v for v in d)) or 1.0
    ahead = [(s / length, 0.0) for s in STEPS_M[1:] if s <= length / 2]
    back = [(1.0 - k, 0.0) for k in BACK_OFF]
    up = [(0.0, r) for r in RAISE_M] if need_target else []
    moves = [(f, r) for f, r in (ahead + back if forward else back + ahead) + up if abs(f) * length + r <= MAX_MOVE_M]
    best = None
    for f, rise in [(0.0, 0.0)] + moves:
        x, z = eye[0] + d[0] * f, eye[2] + d[2] * f
        await session.fetch_ground((x, z))
        at = (round(x, PRECISION), round(max(eye[1] + d[1] * f, session.ground(x, z) + EYE_M) + rise, PRECISION),
              round(z, PRECISION))
        view, samples = await probe(session, at, target, hour)
        share = near_of(samples)
        seen = not need_target or sighting(view, samples, target, size)[0] == "visible"
        score = share + (0 if seen else 1)
        if best is None or score < best[2]:
            best = (at, share, score)
        if share < BLOCKED and seen:
            break
    return best[:2]


async def absolute(session, view):
    """(eye, target) of an inspection view on the page, as tools.inspection.shoot resolves it."""
    from tools.inspection import shoot
    x, z = (view.eye[0], view.eye[2]) if view.eye[0] is not None else session.lake
    await session.fetch_ground((x, z), (view.target[0], view.target[2]))
    eye, target = shoot.resolve(view, session.ground, session.lake)
    return tuple(round(v, PRECISION) for v in eye), tuple(round(v, PRECISION) for v in target)


async def frame_object(session, obj, sun, code, hour):
    """(close eye, target), (context eye, target) of an inventory object, framed as the inspection frames it."""
    from tools.inspection import shoot
    if obj.kind == "species":
        try:
            obj, _ = await session.tree(obj, code)
        except RuntimeError as e:           # no tree of its form near its seed: frame the seed's point instead
            print(f"{obj.id}: {e}; framed on its seed", flush=True)
    close = obj.views[0] if obj.views else (await shoot.frame_close(session, obj, sun))[0]
    close_at = await absolute(session, close._replace(hour=hour))     # fetches the ground context_view reads
    context = shoot.context_view(obj, close, session.ground, session.lake)
    return close_at, await absolute(session, context._replace(hour=hour))


VANTAGE_KINDS = ("terrain", "surface")    # objects that are a view of the landscape: their own view's camera is where
                                          # they are seen from, and their `at` may be only the view's target


async def point_of(session, obj, eye=False):
    """An inventory object's point in world metres: its east and north, its height above the ground there; as an eye,
    a landscape view's own camera."""
    if eye and obj.kind in VANTAGE_KINDS and obj.views:
        return (await absolute(session, obj.views[0]))[0]
    x, h, z = obj.at
    await session.fetch_ground((x, z))
    return (x, session.ground(x, z) + h, z)


async def shoot_rows(doc, rows, inventory, gpu, out, reframe=False, reshoot=False):
    """Give each row its stills and shoot them, into out ({row id: [image record]}) as each row is done, so a failed
    run keeps what it did."""
    from playwright.async_api import async_playwright
    from tools.inspection import inventory as inv_mod, review, shoot
    SHOTS.mkdir(parents=True, exist_ok=True)
    framed, near = {}, {}
    async with async_playwright() as pw:
        async def open_session():
            browser, session, _, errors = await shoot.open_page(pw, PAGE, gpu, shoot.SCALE)
            for h in [x / 20 for x in range(17 * 20, 23 * 20)]:
                if (await session.page.evaluate("(h) => __hog.light(h)", h))["el"] <= LOW_SUN_DEG:
                    session.named["low sun"] = h
                    break
            return browser, session, errors

        browser, session, errors = await open_session()
        lake = await session.page.evaluate("DATA.meta.lake")
        sun = (await session.page.evaluate("(h) => __hog.light(h)", inv_mod.DAY))["az"]
        code = shoot.tree_code(PAGE.read_text(encoding="utf-8", errors="replace"))

        def hour_num(h):
            return session.named[h] if isinstance(h, str) else h

        async def one_row(row):
            anchor = anchor_of(row, inventory)
            if anchor is None:
                print(f"{row['id']}: no inventory anchor; no camera", flush=True)
                out[row["id"]] = []
                return
            obj = inventory[anchor]
            xz = (obj.at[0], obj.at[2])
            if reframe or not any(c.get("by") == AUTO_BY for c in row["check"]):
                row["check"] = [c for c in row["check"] if c.get("by") != AUTO_BY]
                hour = round(hour_num(hour_of(row, hour_num(obj.hour))), 2)
                look, new = look_for(row), []
                line = sightline(row, inventory)
                if line:
                    a, b = inventory[line[0]], inventory[line[1]]
                    pa, pb = await point_of(session, a, eye=True), await point_of(session, b)
                    await session.fetch_ground((pa[0], pa[2]))
                    pa = (pa[0], max(pa[1], session.ground(pa[0], pa[2]) + EYE_M), pa[2])
                    pa, _ = await place(session, pa, pb, hour, forward=True)
                    new.append(to_still(anchor, xz, lake, pa, pb, hour, look, "sightline"))
                key = (anchor, hour)
                if key not in framed:
                    framed[key] = await frame_object(session, obj, sun, code, hour)
                (ce, ct), (xe, xt) = framed[key]
                ce, _ = await place(session, ce, ct, hour)
                xe, _ = await place(session, xe, xt, hour)
                new.append(to_still(anchor, xz, lake, ce, ct, hour, look, "close"))
                new.append(to_still(anchor, xz, lake, xe, xt, hour, look, "context"))
                day = round(hour_num(obj.hour), 2)
                if hour != day:                 # a dark view can show little: the same close-up by day as well
                    if (anchor, day) not in framed:
                        framed[(anchor, day)] = await frame_object(session, obj, sun, code, day)
                    (de, dt), _ = framed[(anchor, day)]
                    de, _ = await place(session, de, dt, day)
                    new.append(to_still(anchor, xz, lake, de, dt, day, look, "close-day"))
                row["check"].extend(new)
            records = []
            for still in stills_of(row):
                a_obj = inventory.get(still["anchor"], obj)
                eye, target = resolve_still(still, (a_obj.at[0], a_obj.at[2]), lake)
                hour = hour_num(still["hour"])
                if await in_water(session, eye):
                    print(f"{row['id']}: skipped still {still.get('role', 'own')}: the renderer has no underwater view",
                          flush=True)
                    continue
                name = camera_file(eye, target, hour)
                if reshoot or not (SHOTS / name).exists() or review.blank(SHOTS / name):
                    await render(session, eye, target, hour, SHOTS / name)
                if name not in near:
                    near[name] = await near_share(session, eye, target, hour)
                records.append({"file": name, "eye": list(eye), "at": list(target), "hour": hour,
                                "role": still.get("role", "own"), "look_for": still["look_for"],
                                "blank": review.blank(SHOTS / name), "near": near[name],
                                "blocked": near[name] >= BLOCKED})
                if still.get("brief"):
                    records[-1]["brief"] = True
                if still.get("labelled"):
                    records[-1]["labels"] = await labels_of(session, named_objects(row, inventory), eye, target, hour)
            out[row["id"]] = records
            for r in records:
                if r["blocked"]:
                    print(f"WARNING {row['id']}: still {r['role']} ({r['file']}) is blocked after placing; the judges "
                          "will not see it", flush=True)
            print(f"{row['id']}: {', '.join(r['file'] for r in records)}", flush=True)

        crashes = 0
        for row in rows:
            while True:
                before = set(framed)
                try:
                    await one_row(row)
                    break
                except PageCrash as e:          # a lost WebGL context: open the page again and redo the row
                    for k in set(framed) - before:      # framed on a page that may already have been failing
                        del framed[k]
                    crashes += 1
                    print(f"{row['id']}: {e}; reopening the page ({crashes} of {MAX_CRASHES})", flush=True)
                    if crashes > MAX_CRASHES:
                        raise
                    try:
                        await browser.close()
                    except Exception:
                        pass
                    browser, session, errors = await open_session()
        await browser.close()
    if errors:
        raise RuntimeError(f"page errors: {errors}")
    return out


def cmd_shoot(args):
    from tools import locks
    from tools.inspection import inventory as inv_mod
    doc = canon.load(canon.CANON)
    inventory = {o.id: o for o in inv_mod.load(args.inventory or inv_mod.OUT_DIR / "inventory.json")}
    rows = chosen(doc["rows"], args.only)
    views = {}
    try:
        with locks.gpu_work(args.gpu, f"canon stills ({len(rows)} rows)"):
            asyncio.run(shoot_rows(doc, rows, inventory, args.gpu, views, args.reframe, args.reshoot))
    finally:
        canon.dump(canon.CANON, doc)
        old = json.loads(VIEWS.read_text(encoding="utf-8")) if VIEWS.exists() else {}
        tag = page_tag()
        keep = old.get("rows", {}) if old.get("page_hash") == tag else {}
        keep.update(views)
        write_atomic(VIEWS, json.dumps({"page_hash": tag, "rows": keep}, indent=1).encode("utf-8"))
        print(f"{len(views)} rows shot; {len(keep)} rows in {VIEWS}")
    return 0


# ---------------------------------------------------------------------------------------------------- judging
def passage(loc):
    return " ".join(canon.span_words(loc["page"], loc["lines"], loc.get("cite"))[loc["span"][0]:loc["span"][1] + 1])


def row_brief(row, images):
    """A judge's brief for one row: never its holds, failure, note or the audits' results."""
    lines = [f"### {row['id']}", "", f"- Assertion: {row['assertion']}",
             f"- Reading followed: {row['reading']['by']}" + (" (differs from White Hound)"
                                                              if row["reading"].get("differs_from_wh") else "")]
    if row["reading"].get("text"):
        lines.append("- Accepted interpretation: " + row["reading"]["text"])
    for alt in row["alternatives"]:
        status = "not followed" if alt.get("followed") is False else "context only"
        lines.append(f"- Other reading ({alt.get('by')}; {status}): {alt.get('reading')}")
    for loc in row["quote"]:
        lines.append(f"- Book passage {loc['cite']}: \"{passage(loc)}\"")
    for loc in row["wh"]:
        if loc.get("role") == "asserts":
            lines.append(f"- White Hound states ({loc['page']}): \"{passage(loc)}\"")
    lines.append(f"- Look for: {look_for(row)}")
    lines.append("- Images (attached): " + ", ".join(f"{im['path']} ({im['role']}, {im['hour']:g}h)" for im in images))
    where = [x for x in (label_line(im) for im in images) if x]
    if where:
        lines.append("- Where the row's places are in each image (from the scene's own model; positions are of each "
                     "place's centre):")
        lines += where
    return lines


RULES = """You are judging rendered frames of an offline WebGL flyover of Hogwarts and its grounds against an assertion
drawn from the Harry Potter books. The row's images are attached (each 1920x1080, from the finished page). Read its
assertion, the book passages and the readings, and decide what the images show. Judge only from the images.

The books' quoted words must be met. Evaluate the stated assertion under the followed reading; other readings are
context, not permission to replace the assertion with an easier one. Verdicts:
- "holds": the images show the scene meets the assertion.
- "shows": the images show something the assertion or passage rules out.
- "omits": the thing the assertion describes should be visible in these images, and is not there.
- "cannot-tell": the images cannot settle it (a distance or route too long for a frame, an interior, an event, a view
  that does not show the thing). Prefer this to a guess.

Give a confidence from 0 to 1, and in "images" the file names of the images you relied on. Write the reason in your own
words, at most 40 words; never copy five or more words in a row from a passage.

Assess coverage separately: "sufficient", "partial", or "none". A holds verdict needs evidence for every necessary
clause, object, relationship and specified observing position or lighting. A shows/omits verdict needs a decisive
visible contradiction or an omission in a sufficiently observed expected location, not merely an object outside
the frame. Otherwise answer cannot-tell. Do not infer interiors, a whole route from one endpoint, events from a
static view, or numerical distances without a demonstrated scale. An assertion of possibility requires visible
support for that possibility, not merely no visible contradiction.

List missing requirements in "missing", and concrete image observations in "observations", each with an "image"
file and "detail" in at most 25 of your own words. Distinguish an observation from an inference. A sufficient
positive verdict must have no missing requirements. A decisive failure may leave other clauses unobserved.

When the brief says where a place is in an image, take that as which thing it is; judge from the image itself what it
looks like and whether it meets the assertion.

In "view", say whether these images settle the row:
- "settled": they do (always so for "holds" and "shows").
- "another-view": they do not, but a still from another camera or hour could (the thing is out of frame, too far,
  hidden behind something, or in the dark); list in "better_views" one to three cameras that together would settle
  it, each its own entry of at most 25 words: where to stand, what to aim at and when.
- "no-view": no still could (an interior, an event or motion, a sound or smell, a distance or route too long for any
  frame, a fact about time); leave "better_views" empty.
"""

VIEW_CAUSES = ("settled", "another-view", "no-view")


ACCEPTANCE = """What the images must show:
- An assertion of what can happen, may seem so or is possible (a path that can seem steep, a window one could climb
  from) holds when the scene allows it: the place and its shape are there and nothing shown rules it out. The event
  itself need not be in the frame.
- Judge a qualitative word (steep, narrow, tall, near, dark) by ordinary sense against things of known size in the
  frame: doors, windows, people, trees.
- A distance, order or route is settled when the images show its ends and the way between them; a view from above
  shows layout.
"""


def judge_prompt(row, images):
    rules = RULES + ("\n" + ACCEPTANCE if any(im.get("brief") for im in images) else "")
    return rules + "\n" + "\n".join(row_brief(row, [dict(im, path=im["file"]) for im in images]))


def image_pixels(path):
    """(digest, size, mode) of decoded pixels, independent of PNG encoding and metadata."""
    from PIL import Image
    source = io.BytesIO(path) if isinstance(path, bytes) else path
    with Image.open(source) as source:
        image = source.convert("RGBA")
    header = json.dumps([image.width, image.height, image.mode], separators=(",", ":")).encode("ascii")
    return hashlib.sha256(header + b"\0" + image.tobytes()).hexdigest(), list(image.size), image.mode


def verified_image_bytes(request, images):
    """Image payloads whose decoded pixels still match the request fingerprint."""
    expected = request["images"]
    if len(expected) != len(images):
        raise ValueError("the judge request image list changed")
    payloads = []
    for spec, image in zip(expected, images):
        if spec["file"] != image["file"]:
            raise ValueError("the judge request image order changed")
        payload = (SHOTS / image["file"]).read_bytes()
        digest, size, mode = image_pixels(payload)
        if (digest, size, mode) != (spec["pixels_sha256"], spec["size"], spec["mode"]):
            raise ValueError(f"{image['file']} changed after the judge request was fingerprinted")
        payloads.append(payload)
    return payloads


def output_schema(files):
    """Versioned description of the structured response contract used by verdict_type."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["verdict", "confidence", "images", "reason", "view", "better_views",
                     "coverage", "missing", "observations"],
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "confidence": {"type": "number"},
            "images": {"type": "array", "items": {"type": "string", "enum": list(files)}},
            "reason": {"type": "string"},
            "view": {"type": "string", "enum": list(VIEW_CAUSES)},
            "better_views": {"type": "array", "items": {"type": "string"}},
            "coverage": {"type": "string", "enum": list(E.COVERAGE)},
            "missing": {"type": "array", "items": {"type": "string"}},
            "observations": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["image", "detail"],
                "properties": {"image": {"type": "string", "enum": list(files)}, "detail": {"type": "string"}}}},
        },
    }


def judge_request(row, images, model, effort, pixel_cache=None):
    """The complete input identity for one actual vision-judge call."""
    files = [im["file"] for im in images]
    prompt = judge_prompt(row, images)
    pixel_cache = pixel_cache if pixel_cache is not None else {}
    image_inputs = []
    for im in images:
        if im["file"] not in pixel_cache:
            pixel_cache[im["file"]] = image_pixels(SHOTS / im["file"])
        digest, size, mode = pixel_cache[im["file"]]
        image_inputs.append({"file": im["file"], "pixels_sha256": digest, "size": size, "mode": mode})
    request = {
        "version": REQUEST_VERSION,
        "policy_version": JUDGE_POLICY_VERSION,
        "requirement_key": E.requirement_key(row),
        "model": model,
        "effort": effort,
        "prompt": prompt,
        "schema": output_schema(files),
        "images": image_inputs,
    }
    return {"key": request_key(request), "request": request, "prompt": prompt}


def request_key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def sample(rows, n, seed=7):
    """A stratified sample: holds, shows and omits rows in proportion to the register's, spread over check kinds."""
    rnd = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(register_verdict(r), live(r)[0]["kind"])].append(r)
    for v in strata.values():
        rnd.shuffle(v)
    picked, order = [], sorted(strata, key=lambda s: -len(strata[s]))
    while len(picked) < min(n, len(rows)):
        for s in order:
            if strata[s] and len(picked) < n:
                picked.append(strata[s].pop())
    return sorted(picked, key=lambda r: r["id"])


def check_verdict(v, rows, views):
    """A seat's verdict made usable; ValueError on one that cannot be, including a reason the no-text scan refuses."""
    rid = v.get("row")
    if rid not in rows:
        raise ValueError(f"a verdict for an unknown row: {rid}")
    if v.get("verdict") not in VERDICTS:
        raise ValueError(f"{rid}: verdict {v.get('verdict')!r}")
    c = v.get("confidence")
    if not isinstance(c, (int, float)) or not 0 <= c <= 1:
        raise ValueError(f"{rid}: confidence {c!r} is not between 0 and 1")
    own = {im["file"] for im in views.get(rid, [])}
    cited = {Path(str(x)).stem + ".png" for x in v.get("images") or []} & own    # a neighbour row's shot is no evidence
    if v["verdict"] != "cannot-tell" and not cited:
        raise ValueError(f"{rid}: a verdict needs images among its own {sorted(own)}")
    if not isinstance(v.get("reason"), str) or not v["reason"].strip():
        raise ValueError(f"{rid}: no reason")
    view = v.get("view")
    if view is not None and view not in VIEW_CAUSES:
        raise ValueError(f"{rid}: view {view!r}")
    if v["verdict"] in ("holds", "shows"):
        view = "settled" if view is not None else None
    wanted = v.get("better_views")
    if wanted is None:
        wanted = [v.get("better_view")]
    if not isinstance(wanted, list):
        raise ValueError(f"{rid}: better_views must be a list")
    better = [" ".join(str(b).split()) for b in wanted if b and str(b).strip()][:3] if view == "another-view" else []
    rep = canon.Report()
    canon.scan_text(v["reason"], rid, rep, "reason")
    for b in better:
        canon.scan_text(b, rid, rep, "better_views")
    if rep.fails:
        raise ValueError(f"{rid}: the reason or a better view copies five or more words in a row from a passage; say it "
                         "in your own words")
    out = {"verdict": v["verdict"], "confidence": float(c), "images": sorted(cited),
           "reason": " ".join(v["reason"].split())}
    if any(k in v for k in ("coverage", "missing", "observations")):
        coverage, missing, observations = v.get("coverage"), v.get("missing"), v.get("observations")
        if coverage not in E.COVERAGE or not isinstance(missing, list) or not isinstance(observations, list):
            raise ValueError(f"{rid}: incomplete coverage assessment")
        if not all(isinstance(s, str) and s.strip() for s in missing):
            raise ValueError(f"{rid}: missing requirements must be nonempty descriptions")
        for obs in observations:
            if (not isinstance(obs, dict) or obs.get("image") not in cited
                    or not isinstance(obs.get("detail"), str) or not obs["detail"].strip()):
                raise ValueError(f"{rid}: observations must cite their own evidence images and describe what is visible")
        if v["verdict"] != "cannot-tell" and (coverage != E.SUFFICIENT or not observations):
            raise ValueError(f"{rid}: a committed verdict requires sufficient observed evidence")
        if v["verdict"] == "holds" and missing:
            raise ValueError(f"{rid}: a pass cannot leave required parts unobserved")
        if v["verdict"] == "cannot-tell" and coverage == E.SUFFICIENT:
            raise ValueError(f"{rid}: cannot-tell is not sufficient coverage")
        canon.scan_text(missing, rid, rep, "missing")
        canon.scan_text(observations, rid, rep, "observations")
        if rep.fails:
            raise ValueError(f"{rid}: describe missing requirements and observations in your own words")
        out.update(coverage=coverage, missing=missing, observations=observations)
    if view is not None:
        out.update(view=view, better_views=better)
    return out


async def settle(ask, rid, prompt, rows, views, retries):
    """(verdict, retries used) from ask(prompt) -> the model's answer, asking again in the same session, with why, while
    check_verdict refuses it; ValueError once `retries` are spent."""
    answer = await ask(prompt)
    for k in range(retries + 1):
        try:
            return check_verdict(dict(answer, row=rid), rows, views), k
        except ValueError as e:
            if k == retries:
                raise
            answer = await ask(f"That verdict was refused: {e}. Give the row's verdict again.")


def verdict_type(files):
    """The structured answer for a row with these image files (pydantic, which only the judge's environment has). No
    numeric bounds: Claude's output schema refuses them, and check_verdict checks the confidence."""
    from typing import Literal
    from pydantic import ConfigDict, create_model
    observation = create_model("Observation", __config__=ConfigDict(extra="forbid"),
                               image=(Literal[tuple(files)], ...), detail=(str, ...))
    return create_model("Verdict", __config__=ConfigDict(extra="forbid"),
                        verdict=(Literal[VERDICTS], ...), confidence=(float, ...),
                        images=(list[Literal[tuple(files)]], ...), reason=(str, ...),
                        view=(Literal[VIEW_CAUSES], ...), better_views=(list[str], ...),
                        coverage=(Literal[E.COVERAGE], ...), missing=(list[str], ...),
                        observations=(list[observation], ...))


def usable(images):
    """The images a judge is shown: neither blank nor blocked."""
    return [im for im in images if not im.get("blank") and not im.get("blocked")]


NO_STILL = {"code": E.NO_USABLE_STILLS, "verdict": "cannot-tell", "confidence": 1.0, "images": [],
            "reason": E.NO_USABLE_STILLS_REASON}


def judge_client():
    import shutil
    from copilot import CopilotClient, RuntimeConnection

    cli = shutil.which("copilot")
    if cli is None:
        raise FileNotFoundError("The judge needs a compatible Copilot CLI on PATH.")
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_spawned_stdio(path=cli, base_directory=str(JUDGE_HOME.resolve())),
        github={"use_logged_in_user": True})


async def judge_rows(jobs, views, page_hash, model, effort, workers, retries, requests, record):
    """Judge each job (row, times) in sessions of its own, `times` over; record(row id, verdict, retries, AI credits,
    seconds) as each settles. The rows that could not be judged, with why."""
    import base64
    import time
    from importlib.metadata import version
    if not jobs:
        return []
    image_jobs = []
    for row, times in jobs:
        if usable(views[row["id"]]):
            image_jobs.append((row, times))
        else:
            for _ in range(times):
                record(row["id"], dict(NO_STILL, source_page_hash=page_hash), 0, 0.0, 0.0)
    if not image_jobs:
        return []
    jobs = image_jobs
    ids = {r["id"] for r, _ in jobs}
    gate, failed = asyncio.Semaphore(workers), []
    async with judge_client() as client:
        status = await client.get_status()
        execution = {"sdk": "microsoft-copilot-sdk", "sdk_version": version("microsoft-copilot-sdk"),
                     "runtime_version": status.version, "protocol_version": status.protocol_version}
        async def one(row):
            images = usable(views[row["id"]])
            request = requests[row["id"]]
            try:
                image_payloads = verified_image_bytes(request["request"], images)
            except Exception as e:
                failed.append((row["id"], f"{type(e).__name__}: {e}"))
                return
            schema = verdict_type([im["file"] for im in images])
            attach = [{"type": "blob", "mimeType": "image/png", "displayName": im["file"],
                       "data": base64.b64encode(payload).decode()}
                      for im, payload in zip(images, image_payloads)]
            nano = []

            def on_event(e):
                usage = getattr(e.data, "copilot_usage", None)
                if usage is not None and usage.total_nano_aiu:
                    nano.append(usage.total_nano_aiu)

            async with gate:
                start = time.monotonic()
                session = await client.create_session(
                    model=model, inference={"reasoning_effort": effort}, tools={"available_tools": []},
                    events={"on_event": on_event})

                async def ask(prompt):
                    nonlocal attach
                    reply = await session.send_and_wait_typed(prompt, schema, attachments=attach, timeout=TURN_S)
                    attach = None
                    return reply.model_dump()
                try:
                    verdict, tries = await settle(ask, row["id"], request["prompt"], ids, views, retries)
                except Exception as e:      # one row's failure must not stop the others; it is reported and re-run
                    failed.append((row["id"], f"{type(e).__name__}: {e}"))
                    return
                finally:
                    await session.disconnect()
                record(row["id"], verdict, tries, sum(nano) / 1e9, time.monotonic() - start, execution=execution)
        await asyncio.gather(*(one(r) for r, times in jobs for _ in range(times)))
    return failed


def labelled(images):
    """Whether a row's judges are told where its places are: a run judged without labels is not one with them."""
    return any(im.get("labels") for im in usable(images))


def read_log(path, page_hash, views, request_keys=None):
    """{row id: [record, ...]} of a seat's log: the runs judged on this page with the images the row shows now."""
    got = collections.defaultdict(list)
    seen_samples = collections.defaultdict(dict)
    if not path.exists():
        return got
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rid = rec["row"]
            if rec["page_hash"] != page_hash or rid not in views or \
                    rec.get("files") != sorted(im["file"] for im in usable(views[rid])) or \
                    rec.get("labelled", False) != labelled(views[rid]):
                continue
            if request_keys is not None and rec.get("request_key") != request_keys.get(rid):
                continue
            if not rec.get("files") and E.is_no_usable_stills(rec.get("verdict", {})):
                rec = dict(rec, verdict=dict(rec["verdict"], code=E.NO_USABLE_STILLS))
            sample_id = rec.get("sample_id")
            if sample_id and sample_id in seen_samples[rid]:
                previous = seen_samples[rid][sample_id]
                if any(previous.get(k) != rec.get(k) for k in
                       ("verdict", "model", "effort", "requirement_key", "request_key")):
                    raise ValueError(f"{rid}: conflicting duplicate sample {sample_id}")
                continue
            if sample_id:
                seen_samples[rid][sample_id] = rec
            got[rid].append(rec)
    return got


def request_cache_dir(log_dir, seat, key):
    """The seat's own name, not a hash of it: an arm's cache paths must stay under Windows' 260-character limit."""
    if not re.fullmatch(r"[a-z0-9-]+", seat):
        raise ValueError(f"seat name {seat!r}: use lower-case letters, digits and hyphens")
    return log_dir / REQUEST_CACHE / seat / key


def read_cached_samples(log_dir, seat, key, request, exclude=(), fresh=False):
    """Captured independent calls for this exact request, excluding samples already in the current page log."""
    if fresh:
        return []
    directory = request_cache_dir(log_dir, seat, key)
    if not directory.exists():
        return []
    excluded = set(exclude)
    out = []
    for path in sorted(directory.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("record_version") != REQUEST_VERSION or path.stem != rec.get("sample_id") or \
                rec.get("request_key") != key or rec.get("request") != request or request_key(rec["request"]) != key:
            raise ValueError(f"{path}: invalid or incompatible captured judge record")
        if rec["sample_id"] not in excluded:
            out.append(rec)
    return sorted(out, key=lambda rec: (rec.get("captured_at", ""), rec["sample_id"]))


def replay_cached_samples(rows, views, requests, done, log_dir, seat, runs, record, fresh=False):
    """Append exact-request captures to this page's log without counting a sample twice."""
    if fresh:
        return 0
    replayed = 0
    for row in rows:
        rid = row["id"]
        context = requests.get(rid)
        if not context:
            continue
        current = done.get(rid, [])
        remaining = max(0, runs - len(current))
        used = {run["sample_id"] for run in current if run.get("sample_id")}
        captures = read_cached_samples(log_dir, seat, context["key"], context["request"], used)[:remaining]
        if captures:
            verified_image_bytes(context["request"], usable(views[rid]))
        for captured in captures:
            verdict = check_verdict(dict(captured["verdict"], row=rid), {rid}, {rid: usable(views[rid])})
            record(rid, verdict, captured["retries"], captured["aic"], captured["seconds"],
                   sample_id=captured["sample_id"], cache_hit=True, source_page_hash=captured["page_hash"],
                   execution=captured.get("execution"))
            replayed += 1
    return replayed


def save_capture(log_dir, seat, key, request, record):
    directory = request_cache_dir(log_dir, seat, key)
    directory.mkdir(parents=True, exist_ok=True)
    payload = dict(record, record_version=REQUEST_VERSION, request_key=key, request=request)
    path = directory / f"{record['sample_id']}.json"
    write_atomic(path, (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


def majority(runs):
    """A seat's verdict on a row from its runs: the verdict of a strict majority of them (its latest such run, with
    every run's verdict in "runs"), else cannot-tell with no reason of its own beyond that."""
    verdicts = [r["verdict"]["verdict"] for r in runs]
    top, n = collections.Counter(verdicts).most_common(1)[0]
    if n * 2 > len(verdicts):
        chosen_run = next(r for r in reversed(runs) if r["verdict"]["verdict"] == top)["verdict"]
    else:
        chosen_run = {"verdict": "cannot-tell", "confidence": 0.0, "images": [],
                      "reason": "Its runs disagree with no majority: " + ", ".join(verdicts) + "."}
    out = dict(chosen_run, runs=verdicts)
    if any("files" in run for run in runs):
        out["files"] = sorted({file for run in runs for file in run.get("files", [])})
    said = [r["verdict"] for r in runs if r["verdict"].get("view")]
    if said:
        causes = collections.Counter(s["view"] for s in said)
        top, n = causes.most_common(1)[0]
        out["view"] = top if n * 2 > len(said) else "mixed"
        out["better_views"] = list(dict.fromkeys(b for s in reversed(said) for b in views_of(s)))[:6]
    identities = {(r.get("requirement_key"), r.get("request_key"), r.get("page_hash"), r.get("model")) for r in runs}
    if (len(identities) == 1 and all(r.get("requirement_key") and r.get("request_key") and r.get("sample_id")
                                   and r["verdict"].get("coverage") in E.COVERAGE for r in runs)):
        requirement, request, page, model = identities.pop()
        out["evaluation"] = {
            "version": E.EVALUATION_VERSION, "requirement_key": requirement, "request_key": request,
            "page_hash": page, "model": model,
            "samples": [{"id": r["sample_id"], "verdict": r["verdict"]} for r in runs],
        }
    return out


def views_of(verdict):
    """A verdict's suggested cameras: its better_views, or the single better_view of an earlier run."""
    return verdict.get("better_views") or ([verdict["better_view"]] if verdict.get("better_view") else [])


def fix(seat_verdicts):
    """What would settle a row the council could not, from its seats: "camera" when any seat says another camera or
    hour could, "structural" when every seat that said says no still could, else None."""
    said = [v.get("view") for v in seat_verdicts if v.get("view") and v.get("view") != "settled"]
    if "another-view" in said or "mixed" in said:
        return "camera"
    if said and all(s == "no-view" for s in said):
        return "structural"
    return None


UNDERWATER = re.compile(r"\b(underwater|under ?water|beneath the (lake|water|surface)|lake ?bed|submerged|under the "
                        r"lake|bottom of the lake|merpeople|merfolk|grindylows?)\b", re.I)
# the page draws the lake's surface from above wherever the camera is, so no still shows what lies under it


UNSETTLED = ("agree-fails", "unseen", "disagree", "split", "register-split")    # the council and the register conflict


def by_agreement(agreements, path=SCORECARD):
    """The rows of the scorecard whose agreement is one of `agreements`."""
    card = json.loads(path.read_text(encoding="utf-8"))
    return [rid for rid, r in card["rows"].items() if r.get("agreement") in agreements]


def place_of(arm):
    """(views file, judge log directory, verdict directory) of the scorecard's stills, or of an experiment arm's."""
    if not arm:
        return VIEWS, JUDGE_LOG, VERDICT_DIR
    d = OUT / "arms" / arm
    return d / "views.json", d / "judge", d / "verdicts"


def cmd_judge(args):
    doc = canon.load(canon.CANON)
    views_path, log_dir, verdict_dir = place_of(args.arm)
    views = json.loads(views_path.read_text(encoding="utf-8"))
    if views["page_hash"] != page_tag():
        raise SystemExit(f"the shots are of page {views['page_hash']}, not {page_tag()}: shoot again")
    if args.arm:
        retired_rows = {row["id"] for row in doc["rows"] if retired_stills(row)} & set(views["rows"])
        if retired_rows:
            inventory = load_inventory_positions()
            views = exclude_retired_arm_frames(doc, views, inventory, lake_level(views["page_hash"]))
    wanted = (UNSETTLED if args.unsettled else ()) + tuple(args.agreement or ())
    only = (args.only or []) + (by_agreement(wanted) if wanted else [])
    rows = [r for r in chosen(doc["rows"], only or None) if r["id"] in views["rows"]]
    if args.sample:
        rows = sample(rows, args.sample)
    log = log_dir / f"{args.seat}.jsonl"
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        log.unlink(missing_ok=True)
    page_done = read_log(log, views["page_hash"], views["rows"])
    other = {r["model"] for runs in page_done.values() for r in runs} - {args.model}
    if other:
        raise SystemExit(f"{log} holds verdicts of {sorted(other)}: --fresh to start the seat again with {args.model}")

    canon.grams()
    pixel_cache = {}
    requests = {}
    for row in doc["rows"]:
        rid = row["id"]
        if rid not in views["rows"]:
            continue
        images = usable(views["rows"][rid])
        if images:
            requests[rid] = judge_request(row, images, args.model, args.effort, pixel_cache)
    request_keys = {rid: context["key"] for rid, context in requests.items()}
    done = read_log(log, views["page_hash"], views["rows"], request_keys)

    with log.open("a", encoding="utf-8") as out:
        def record(rid, verdict, tries, aic, seconds, sample_id=None, cache_hit=False, source_page_hash=None,
                   execution=None):
            context = requests.get(rid)
            sample_id = sample_id or uuid.uuid4().hex
            entry = {
                "row": rid, "page_hash": views["page_hash"], "model": args.model, "effort": args.effort,
                "files": sorted(im["file"] for im in usable(views["rows"][rid])),
                "labelled": labelled(views["rows"][rid]), "verdict": verdict, "retries": tries,
                "aic": round(aic, 3), "seconds": round(seconds, 1), "sample_id": sample_id,
                "cache_hit": cache_hit,
            }
            if context:
                entry["request_key"] = context["key"]
                entry["requirement_key"] = context["request"]["requirement_key"]
            if source_page_hash:
                entry["source_page_hash"] = source_page_hash
            if execution:
                entry["execution"] = execution
            if context and not cache_hit:
                save_capture(log_dir, args.seat, context["key"], context["request"], {
                    "sample_id": sample_id, "row": rid, "page_hash": views["page_hash"], "model": args.model,
                    "requirement_key": context["request"]["requirement_key"],
                    "effort": args.effort, "verdict": verdict, "retries": tries, "aic": round(aic, 3),
                    "seconds": round(seconds, 1),
                    "execution": execution,
                    "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            print(f"  {rid}: {verdict['verdict']} ({'cache hit, ' if cache_hit else ''}{aic:.1f} credits"
                  f"{', retried' * bool(tries)})", flush=True)

        replay_cached_samples(rows, views["rows"], requests, done, log_dir, args.seat, args.runs, record,
                              fresh=args.fresh)

        done = read_log(log, views["page_hash"], views["rows"], request_keys)
        jobs = [(r, args.runs - len(done.get(r["id"], []))) for r in rows
                if len(done.get(r["id"], [])) < args.runs]
        print(f"{args.seat} ({args.model}, {args.effort}): {sum(n for _, n in jobs)} runs on {len(jobs)} rows to judge, "
              f"{len(rows) - len(jobs)} rows already have {args.runs}", flush=True)
        failed = asyncio.run(judge_rows(jobs, views["rows"], views["page_hash"], args.model, args.effort,
                                        args.workers, args.retries,
                                        requests, record))
    done = read_log(log, views["page_hash"], views["rows"], request_keys)
    seat = refresh_seat(args.seat, args.model, args.effort, doc, views, log_dir, verdict_dir, requests,
                        [{"row": rid, "code": E.ERROR, "detail": why} for rid, why in failed])
    verdicts = seat["verdicts"]
    runs = [r for rs in done.values() for r in rs]
    print(f"{args.seat}: {len(verdicts)} rows {dict(collections.Counter(v['verdict'] for v in verdicts.values()))}; "
          f"{sum(len(set(v['runs'])) > 1 for v in verdicts.values())} unstable; {len(runs)} runs, "
          f"{sum(r['aic'] for r in runs if not r.get('cache_hit')):.0f} credits, "
          f"{sum(r['retries'] > 0 for r in runs)} retried, {sum(bool(r.get('cache_hit')) for r in runs)} cache hits")
    missing = sorted(set(views["rows"]) - set(verdicts))
    if missing:
        print(f"no verdict yet for {len(missing)} rows: {missing[:10]}")
    for rid, why in failed:
        print(f"not judged: {rid}: {why}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------------------- the scorecard
def register_verdict(row):
    """The register's value in the verdicts' terms."""
    if row["holds"] is True:
        return "holds"
    if row["holds"] is False:
        return row["failure"]
    return "split"


def council(seats):
    """The council's verdict from its seats' verdicts: what every seat that could tell agrees on; with three or more
    such seats, a strict majority; else "split". "cannot-tell" when no seat could tell."""
    told = [v for v in seats if v != "cannot-tell"]
    if not told:
        return "cannot-tell"
    top, n = collections.Counter(told).most_common(1)[0]
    if n == len(told) or (len(told) >= 3 and n * 2 > len(told)):
        return top
    return "split"


def agreement(council_verdict, register):
    """How the council's verdict meets the register's. "unseen": the register measures that the row holds, and the
    stills do not show the thing (a lead, not a miss: the thing may be there but not in these frames)."""
    if council_verdict in ("cannot-tell", "split") or register == "split":
        return council_verdict if council_verdict in ("cannot-tell", "split") else "register-split"
    if council_verdict == register:
        return "agree"
    if register == "holds" and council_verdict == "omits":
        return "unseen"
    if council_verdict in canon.FAILURES and register in canon.FAILURES:
        return "agree-fails"            # both find it fails, by a different failure
    return "disagree"


def load_seats(names):
    seats = []
    for n in names:
        seats.append(json.loads((VERDICT_DIR / f"{n}.json").read_text(encoding="utf-8")))
    return seats


def refresh_seat(name, model, effort, doc, views, log_dir, verdict_dir, requests=None, errors=None):
    """Rebuild from exact captured calls, retaining older summaries as explicitly historical or stale evidence."""
    if requests is None:
        pixels = {}
        requests = {r["id"]: judge_request(r, usable(views["rows"][r["id"]]), model, effort, pixels)
                    for r in doc["rows"] if usable(views["rows"].get(r["id"], []))}
    done = read_log(log_dir / f"{name}.jsonl", views["page_hash"], views["rows"],
                    {rid: context["key"] for rid, context in requests.items()})
    path = verdict_dir / f"{name}.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    verdicts = dict(previous.get("verdicts", {}))
    for rid, verdict in verdicts.items():
        verdict.setdefault("source_page_hash", previous.get("page_hash"))
        verdict.setdefault("source_model", previous.get("model"))
        evaluation = verdict.get("evaluation")
        if evaluation:
            evaluation["stale"] = (
                evaluation["request_key"] != requests.get(rid, {}).get("key")
                or evaluation["page_hash"] != views["page_hash"])
    verdicts.update({rid: majority(runs) for rid, runs in done.items()})
    rows = {r["id"]: r for r in doc["rows"]}
    for rid in done:                # their requests are current, so they were asked the row's current instructions
        if "evaluation" in verdicts[rid] and rid in rows:
            verdicts[rid]["evaluation"]["instruction_key"] = E.instruction_key(rows[rid])
    seat = {"seat": name, "model": model, "effort": effort, "page_hash": views["page_hash"],
            "verdicts": verdicts, "errors": previous.get("errors", []) if errors is None else errors}
    verdict_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(path, (json.dumps(seat, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return seat


def assess_row(row, stored, page, inputs, seat_models, today, last):
    """Assess a scorecard row on the current page from the evidence it stores, keeping the last judged result (`last`) unless
    this one replaces it."""
    stored["assessment"] = E.assess(row, stored["seats"], page, stored.get("measurement"), inputs, stored.get("image_review"))
    if (E.has_required_model_error(stored.get("errors", []), seat_models)
            and stored["assessment"]["outcome"] == E.UNRESOLVED):
        stored["assessment"]["reason"] = E.ERROR
    stored["last_judged"] = scorecard.judged_result(stored, today) if scorecard.is_judged(stored["assessment"]) else last


def write_card(card, path):
    rep = canon.Report()
    canon.grams()
    canon.scan_text(card, "scorecard", rep)
    if rep.fails:
        raise SystemExit("\n".join(rep.fails[:20]))
    write_atomic(path, (json.dumps(card, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def cmd_remeasure(args):
    """Run every measurement on the current page and put the results into the scorecard, saying which rows changed."""
    from tools import canon_measurements, locks                        # its NumPy is not in the judges' environment
    doc = canon.load(canon.CANON)
    rows = {r["id"]: r for r in doc["rows"]}
    card = json.loads(args.out.read_text(encoding="utf-8"))
    E.validate_version(card)
    with locks.heavy("measuring the scorecard's rows"):
        measurements = canon_measurements.measure(jobs=args.jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    write_atomic(OUT / "measurements.json", (json.dumps(measurements, indent=1) + "\n").encode("utf-8"))
    page, inputs, today = page_tag(), E.measurement_inputs(ROOT), datetime.date.today().isoformat()
    seat_models = {seat["seat"]: seat["model"] for seat in card["seats"]}
    changed, first = [], 0
    for rid, record in measurements["rows"].items():
        stored = card["rows"][rid]
        last, before = scorecard.last_judged(stored, card), stored["assessment"].get("measurement", {}).get("outcome")
        stored["measurement"] = json.loads(json.dumps(record))
        assess_row(rows[rid], stored, page, inputs, seat_models, today, last)
        now = stored["assessment"]["measurement"]["outcome"]
        first += before is None
        if before not in (None, now):
            changed.append(f"  {rid}: {E.LABELS[before]} -> {E.LABELS[now]}")
    write_card(card, args.out)
    outcomes = collections.Counter(r["assessment"]["outcome"] for r in scorecard.rows_data(doc, card, page))
    print(f"wrote {args.out}: {len(measurements['rows'])} rows measured on page {page}")
    print("current results on the public page: " + ", ".join(f"{E.LABELS[k]} {outcomes[k]}" for k in E.LABELS))
    if first:
        print(f"{first} rows measured for the first time")
    print("\n".join([f"{len(changed)} rows came out DIFFERENTLY from their stored measurement; find out why before publishing:",
                     *changed]) if changed else "every row measured before came out the same")
    return 0


def cmd_assemble(args):
    doc = canon.load(canon.CANON)
    views = json.loads(VIEWS.read_text(encoding="utf-8"))
    seats = [refresh_seat(s["seat"], s["model"], s.get("effort", EFFORT), doc, views, JUDGE_LOG, VERDICT_DIR)
             for s in load_seats(args.seats)]
    current_page = page_tag()
    measurement_path = VIEWS.with_name("measurements.json")
    measurements = json.loads(measurement_path.read_text(encoding="utf-8")) if measurement_path.exists() else {}
    if measurements and measurements.get("version") != E.MEASUREMENT_VERSION:
        raise ValueError("unsupported measurement file version")
    measured = measurements.get("rows", {})
    inputs = E.measurement_inputs(ROOT) if measured else None
    previous = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    today = datetime.date.today().isoformat()
    review_path = VIEWS.with_name("image_reviews.json")
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    rows = {}
    for row in doc["rows"]:
        mine = {s["seat"]: s["verdicts"][row["id"]] for s in seats if row["id"] in s["verdicts"]}
        verdict = council([v["verdict"] for v in mine.values()]) if mine else None
        reg = register_verdict(row)
        rows[row["id"]] = {
            "views": [dict({k: im[k] for k in ("eye", "at", "hour", "role", "look_for")}, blocked=im.get("blocked", False))
                      for im in views["rows"].get(row["id"], [])],
            "cites": [{"cite": q["cite"], "url": canon.page_url(q["page"])} for q in row["quote"]],
            "seats": mine, "council": verdict, "register": reg,
            "agreement": agreement(verdict, reg) if verdict else None,
            "unstable": any(len(set(v.get("runs", [v["verdict"]]))) > 1 for v in mine.values()),
        }
        if rows[row["id"]]["agreement"] in ("cannot-tell", "unseen", "split"):
            rows[row["id"]]["fix"] = fix(mine.values())
        r = rows[row["id"]]
        if r["agreement"] == "cannot-tell" and (r.get("fix") == "structural" or UNDERWATER.search(row["assertion"])):
            r["agreement"] = "measured-only"        # legacy diagnostic; not proof of a measurement
        told = [v["verdict"] for v in mine.values() if v["verdict"] != "cannot-tell"]
        r["seats_told"] = len(told)
        r["trustworthy"] = bool(mine) and len(told) == len(mine) and len(set(told)) == 1 and not r["unstable"]
        if row["id"] in measured:
            r["measurement"] = measured[row["id"]]
        if row["id"] in reviews:
            r["image_review"] = reviews[row["id"]]
        r["errors"] = [dict(error, seat=s["seat"]) for s in seats for error in s.get("errors", [])
                       if error["row"] == row["id"]]
        assess_row(row, r, current_page, inputs, {seat["seat"]: seat["model"] for seat in seats}, today,
                   scorecard.last_judged(previous.get("rows", {}).get(row["id"], {}), previous))
    out = {"version": E.VERSION, "page_hash": views["page_hash"], "register_page_tag": doc["page_tag"],
           "generated": today,
           "seats": [{"seat": s["seat"], "model": s["model"]} for s in seats], "rows": rows}
    write_card(out, args.out)
    print(f"wrote {args.out}: " + str(dict(collections.Counter(r["agreement"] for r in rows.values()))))
    print("current evidence: " + str(dict(collections.Counter(r["assessment"]["outcome"] for r in rows.values()))))
    print("what would settle the rest: " + str(dict(collections.Counter(
        (r["agreement"], r.get("fix")) for r in rows.values() if "fix" in r))))
    return 0


def cmd_compare(args):
    doc = canon.load(canon.CANON)
    reg = {r["id"]: register_verdict(r) for r in doc["rows"]}
    seats = load_seats(args.seats)
    common = set.intersection(*(set(s["verdicts"]) for s in seats)) if seats else set()
    print(f"{len(common)} rows judged by every seat")
    for s in seats:
        vs = {k: s["verdicts"][k]["verdict"] for k in common}
        told = [k for k in common if vs[k] != "cannot-tell"]
        exact = sum(vs[k] == reg[k] for k in told)
        pf = sum((vs[k] == "holds") == (reg[k] == "holds") for k in told)
        fails = [k for k in told if reg[k] in canon.FAILURES]
        holds = [k for k in told if reg[k] == "holds"]
        print(f"{s['seat']:>14} ({s['model']}): cannot-tell {len(common) - len(told)}/{len(common)}; of the rest, "
              f"exact {exact}/{len(told)}, holds-or-not {pf}/{len(told)}; register's misses found "
              f"{sum(vs[k] in canon.FAILURES for k in fails)}/{len(fails)}, its holds confirmed "
              f"{sum(vs[k] == 'holds' for k in holds)}/{len(holds)}")
    for a in seats:
        for b in seats:
            if a["seat"] < b["seat"]:
                same = sum(a["verdicts"][k]["verdict"] == b["verdicts"][k]["verdict"] for k in common)
                print(f"  {a['seat']} ~ {b['seat']}: same verdict on {same}/{len(common)}")
    return 0


def main(argv):
    p = argparse.ArgumentParser(prog="python -X utf8 -m tools.canon_views", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shoot")
    s.add_argument("--gpu", choices=("nvidia", "amd"), default="nvidia")
    s.add_argument("--only", type=lambda v: [x for x in v.split(",") if x])
    s.add_argument("--reframe", action="store_true")
    s.add_argument("--reshoot", action="store_true")
    s.add_argument("--inventory", type=Path, help="default: build/inspection/inventory.json")
    s = sub.add_parser("judge")
    s.add_argument("seat")
    s.add_argument("model")
    s.add_argument("--effort", default=EFFORT)
    s.add_argument("--only", type=lambda v: [x for x in v.split(",") if x])
    s.add_argument("--sample", type=int)
    s.add_argument("--workers", type=int, default=WORKERS)
    s.add_argument("--retries", type=int, default=2)
    s.add_argument("--fresh", action="store_true", help="clear this seat's log and bypass captured calls")
    s.add_argument("--arm", help="judge an experiment arm's stills (tools.canon_arms), not the scorecard's")
    s.add_argument("--runs", type=int, default=1, help="judge each row until it has this many runs")
    s.add_argument("--unsettled", action="store_true", help="the rows where the council and the register conflict")
    s.add_argument("--agreement", type=lambda v: [x for x in v.split(",") if x],
                   help="the scorecard's rows of these agreements, e.g. cannot-tell,unseen")
    s = sub.add_parser("assemble", aliases=["refresh"], help="refresh stored evidence without model calls")
    s.add_argument("seats", nargs="+")
    s.add_argument("--out", type=Path, default=SCORECARD)
    s = sub.add_parser("remeasure", help="measure every measured row again and put the results into the scorecard")
    s.add_argument("--out", type=Path, default=SCORECARD)
    s.add_argument("--jobs", type=int, default=1, help="processes to share the work between (default 1)")
    s = sub.add_parser("compare")
    s.add_argument("seats", nargs="+")
    ns = p.parse_args(argv)
    return {"shoot": cmd_shoot, "judge": cmd_judge, "assemble": cmd_assemble, "refresh": cmd_assemble,
            "remeasure": cmd_remeasure, "compare": cmd_compare}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
