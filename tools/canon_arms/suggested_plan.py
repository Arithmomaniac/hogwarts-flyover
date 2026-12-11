"""Plan the `suggested` arm's cameras: for each row, one Copilot SDK call maps the judges' better_view suggestions to
up to MAX_CAMERAS cameras (an inventory target, or an offset from one, with bearing, elevation, distance and hour), into
build/canon/arms/suggested/plan.json as {"rows": {row id: [camera]}, "credits": {row id: AI credits}}.

    build\\judge-venv\\Scripts\\python.exe -X utf8 -m tools.canon_arms.suggested_plan [--rows dev|ID,...] [--fresh]
"""
import argparse
import asyncio
import json
import math
import sys
import time
from types import SimpleNamespace

from tools import canon, canon_views as V
from tools.canon_arms import ARMS, sample_rows, suggestions
from tools.paths import BUILD, write_atomic

PLAN = ARMS / "suggested" / "plan.json"
INVENTORY = BUILD / "inspection" / "inventory.json"     # read raw: tools.inspection.inventory needs numpy, which this env lacks
MODEL = "claude-opus-5.5"
EFFORT = "medium"
MAX_CAMERAS = 3
NEAR_M = 600.0
MAX_OBJECTS = 40
WORKERS = 6
TURN_S = 230
RETRIES = 2

RULES = """You place cameras in an offline 3D model of Hogwarts and its grounds. World coordinates are metres: east, \
height, north. Vision judges looked at stills of the model for an assertion and could not tell whether it holds; each \
wrote where a better camera should stand, aim and when. Turn those suggestions into at most 3 cameras.

Each camera aims at a target point: an inventory object's point (its east, north and its height above the ground \
there), moved by offset de (east), dn (north), h (up) in metres if the suggestion aims somewhere other than an object's \
own point (e.g. between two objects, or down at the ground: use a negative h to reach the ground). The camera stands \
`distance` metres from the target, in compass direction `bearing` from the target to the camera (0 north, 90 east, \
180 south, 270 west), `elevation` degrees above the target's horizontal (negative to look up at it; about 85-89 for \
straight down). A ground-level camera at eye height a few metres from a target 2 m high has elevation near 0. The \
camera is kept at least 1.7 m above the ground. Hour is 0-24 (12 midday, 15 mid-afternoon, 21.5 dusk with lamps lit).

To frame two objects together, aim at a point between them (an offset from one) and stand far enough back and high \
enough that both fit in a 16:9 frame with a horizontal field of view of about 60 degrees (distance at least about the \
span between them; more for high aerials). An object farther than about 20 times its size looks tiny, and a camera \
nearer than about its size is filled by it (a still whose frame is mostly within 6 m of the camera is discarded), so \
stand at a distance that shows the subject clearly. For a view from one object toward another, put the camera near the first: \
target the second object and set bearing toward the first, with distance the separation. Use the objects' positions \
to compute bearings; do not guess them. Prefer the suggestions most judges agree on; each camera's role is a short \
label (e.g. "suggested-aerial"). The existing control cameras are listed so you can see what was already tried."""


def camera_type(ids):
    from typing import Literal, Optional
    from pydantic import BaseModel, ConfigDict

    class Camera(BaseModel):
        model_config = ConfigDict(extra="forbid")
        role: str
        target: Literal[tuple(ids)]
        de: float
        dn: float
        h: float
        bearing: float
        elevation: float
        distance: float
        hour: float
        why: str

    class Plan(BaseModel):
        model_config = ConfigDict(extra="forbid")
        cameras: list[Camera]
        note: Optional[str]
    return Plan


def refused(cam):
    """Why a camera cannot be shot (an empty list if it can)."""
    out = []
    if not cam["role"].strip():
        out.append("no role")
    if not 0.5 <= cam["distance"] <= 5000:
        out.append(f"distance {cam['distance']} outside 0.5-5000 m")
    if not -89.5 <= cam["elevation"] <= 89.5:
        out.append(f"elevation {cam['elevation']} outside -89.5..89.5")
    if not 0 < cam["hour"] <= 24:
        out.append(f"hour {cam['hour']} outside 0-24")
    return out


def candidates(row, inventory, anchor):
    own = list(dict.fromkeys(
        [i for i in row["object"].get("inventory", []) if i in inventory]
        + [c[k] for c in V.live(row) for k in ("anchor", "from", "to") if c.get(k) in inventory]))
    if anchor is None and own:
        anchor = own[0]
    near = []
    if anchor is not None:
        ax, _, az = inventory[anchor].at
        near = sorted((math.hypot(o.at[0] - ax, o.at[2] - az), o.id) for o in inventory.values()
                      if o.id not in own and o.kind != "tour")
        near = [i for d, i in near if d <= NEAR_M]
    return (own + near)[:max(MAX_OBJECTS, len(own))]


def bearing_of(eye, at):
    d = [eye[k] - at[k] for k in range(3)]
    flat = math.hypot(d[0], d[2])
    return (round(math.degrees(math.atan2(d[0], d[2])) % 360, 1), round(math.degrees(math.atan2(d[1], flat)), 1),
            round(math.hypot(flat, d[1]), 1))


def failures(rid):
    """Why the scorecard's judges could not settle a row on its current stills: each seat's verdict, reason and the
    evidence it said the stills lack."""
    card = json.loads(V.SCORECARD.read_text(encoding="utf-8"))["rows"].get(rid, {})
    return [f"{n}: {s['verdict']}: {s['reason']}" + (f" Missing: {'; '.join(s['missing'])}" if s.get("missing") else "")
            for n, s in card.get("seats", {}).items()]


def prompt(row, texts, ids, inventory, control, feedback=False):
    objs = "\n".join(f"- {i} ({inventory[i].kind}) \"{inventory[i].title}\": east {inventory[i].at[0]:.0f}, north "
                     f"{inventory[i].at[2]:.0f}, {inventory[i].at[1]:.0f} m above ground, about {inventory[i].size:.0f} m across"
                     for i in ids)
    cams = []
    for c in control:
        b, e, d = bearing_of(c["eye"], c["at"])
        cams.append(f"- {c.get('role')}: aimed at east {c['at'][0]:.0f}, north {c['at'][2]:.0f}; camera bearing {b}, "
                    f"elevation {e}, distance {d} m; hour {c['hour']}{' (blocked)' if c.get('blocked') else ''}")
    sugg = "\n".join(f"- {t}" for t in texts)
    why = ""
    if feedback:
        why = ("\n\nThe control cameras below were judged and did not settle the row. The judges said:\n"
               + "\n".join(f"- {t}" for t in failures(row["id"])) +
               "\nDo not repeat a camera that failed for the same reason; fix what they say is missing (wrong spot, "
               "the subject out of frame or too small, the endpoints not both in view, the wrong hour).")
    return (f"Assertion: {row['assertion']}\n\nJudges' suggested better views:\n{sugg}{why}\n\nInventory objects "
            f"(targets):\n{objs}\n\nControl cameras already shot:\n" + ("\n".join(cams) or "- none") +
            f"\n\nGive up to {MAX_CAMERAS} cameras.")


async def plan_rows(rows, inventory, control, plan, save, feedback=False):
    gate = asyncio.Semaphore(WORKERS)
    failed = []
    async with V.judge_client() as client:
        async def one(row):
            texts = suggestions(row["id"])
            ids = candidates(row, inventory, V.anchor_of(row, inventory))
            if not texts or not ids:            # not saved: a later run plans it once the judges suggest views
                return
            nano = []

            def on_event(e):
                usage = getattr(e.data, "copilot_usage", None)
                if usage is not None and usage.total_nano_aiu:
                    nano.append(usage.total_nano_aiu)
            async with gate:
                start = time.monotonic()
                session = await client.create_session(
                    model=MODEL, inference={"reasoning_effort": EFFORT}, tools={"available_tools": []},
                    events={"on_event": on_event})
                try:
                    text = RULES + "\n\n" + prompt(row, texts, ids, inventory, control.get(row["id"], []), feedback)
                    for attempt in range(RETRIES + 1):
                        reply = await session.send_and_wait_typed(text, camera_type(ids), timeout=TURN_S)
                        cams = [c.model_dump() for c in reply.cameras][:MAX_CAMERAS]
                        bad = [f"camera {k + 1}: {why}" for k, c in enumerate(cams) for why in refused(c)]
                        if cams and not bad:
                            break
                        text = (f"Those cameras were refused: {'; '.join(bad) or 'no camera given'}. "
                                f"Give the cameras again, every field filled in.")
                    else:
                        raise ValueError(f"refused cameras: {bad}")
                except Exception as e:
                    failed.append((row["id"], f"{type(e).__name__}: {e}"))
                    plan.setdefault("failed_credits", {})[row["id"]] = round(
                        plan.get("failed_credits", {}).get(row["id"], 0.0) + sum(nano) / 1e9, 3)
                    save()
                    return
                finally:
                    await session.disconnect()
                plan["rows"][row["id"]] = cams
                plan["credits"][row["id"]] = round(sum(nano) / 1e9, 3)
                save()
                print(f"{row['id']}: {len(cams)} cameras, {sum(nano) / 1e9:.1f} credits, "
                      f"{time.monotonic() - start:.0f} s", flush=True)
        await asyncio.gather(*(one(r) for r in rows))
    return failed


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="dev")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--arm", default="suggested", help="write the plan of this arm (its own plan.json)")
    p.add_argument("--feedback", action="store_true", help="tell the planner why the current stills failed")
    a = p.parse_args(argv)
    global PLAN
    PLAN = ARMS / a.arm / "plan.json"
    ids = set(sample_rows(a.rows))
    plan = {"rows": {}, "credits": {}}
    if PLAN.exists() and not a.fresh:
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = [r for r in canon.load(canon.CANON)["rows"] if r["id"] in ids and not plan["rows"].get(r["id"])]
    inventory = {o["id"]: SimpleNamespace(**o) for o in json.loads(INVENTORY.read_text(encoding="utf-8"))}
    control = json.loads(V.VIEWS.read_text(encoding="utf-8"))["rows"]
    PLAN.parent.mkdir(parents=True, exist_ok=True)

    def save():
        plan["total_credits"] = round(sum(plan["credits"].values()) + sum(plan.get("failed_credits", {}).values()), 3)
        write_atomic(PLAN, json.dumps(plan, indent=1).encode("utf-8"))
    failed = asyncio.run(plan_rows(rows, inventory, control, plan, save, a.feedback))
    save()
    for rid, why in failed:
        print(f"{rid}: failed: {why}")
    print(f"{len(plan['rows'])} rows planned, {plan['total_credits']:.1f} credits")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
