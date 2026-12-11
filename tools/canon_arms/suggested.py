"""The `suggested` arm: the judges' better_view suggestions turned into cameras by tools.canon_arms.suggested_plan
(build/canon/arms/suggested/plan.json); a planned camera in water is dropped (the renderer has no underwater view),
and a row left without planned cameras keeps the control's stills."""
import json
import math

from tools import canon_views as V
from tools.canon_arms import ARMS, MAX_STILLS

PLAN = ARMS / "suggested" / "plan.json"
_plan = None


def plan():
    global _plan
    if _plan is None:
        _plan = json.loads(PLAN.read_text(encoding="utf-8"))["rows"]
    return _plan


def usable(cam):
    return cam["role"].strip() and 0.5 <= cam["distance"] and -89.5 <= cam["elevation"] <= 89.5 and 0 < cam["hour"] <= 24


def control(ctx, row):
    return [{"eye": r["eye"], "at": r["at"], "hour": r["hour"], "role": r["role"]}
            for r in ctx.control.get(row["id"], []) if not r.get("blank") and not r.get("blocked")][:MAX_STILLS]


async def planned(ctx, row):
    """The row's planned cameras, each placed clear of the ground; empty if the plan has none out of the water."""
    cams = [c for c in plan().get(row["id"], []) if usable(c) and c["target"] in ctx.inventory]
    out = []
    for c in cams[:MAX_STILLS]:
        px, py, pz = await ctx.point(ctx.inventory[c["target"]])
        at = (px + c["de"], py + c["h"], pz + c["dn"])
        a, e, d = math.radians(c["bearing"]), math.radians(c["elevation"]), c["distance"]
        x, z = at[0] + d * math.cos(e) * math.sin(a), at[2] + d * math.cos(e) * math.cos(a)
        y = at[1] + d * math.sin(e)
        bed, surface = await ctx.water(x, z)
        if V.is_underwater((x, y, z), bed, surface):
            continue
        hour = c["hour"]
        eye, _ = await ctx.place((x, max(y, surface + V.EYE_M), z), at, hour)
        out.append({"eye": eye, "at": at, "hour": hour, "role": "suggested-" + c["role"].removeprefix("suggested-"),
                    "size": ctx.inventory[c["target"]].size or 0.0})
    return out


async def stills(ctx, row):
    return await planned(ctx, row) or control(ctx, row)
