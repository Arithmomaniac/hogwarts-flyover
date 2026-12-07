"""The `suggested` arm: the judges' better_view suggestions turned into cameras by tools.canon_arms.suggested_plan
(build/canon/arms/suggested/plan.json); a row the plan has no cameras for keeps the control's stills."""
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


async def stills(ctx, row):
    cams = [c for c in plan().get(row["id"], []) if usable(c) and c["target"] in ctx.inventory]
    if not cams:
        return [{"eye": r["eye"], "at": r["at"], "hour": r["hour"], "role": r["role"]}
                for r in ctx.control.get(row["id"], [])][:MAX_STILLS]
    out = []
    for c in cams[:MAX_STILLS]:
        px, py, pz = await ctx.point(ctx.inventory[c["target"]])
        at = (px + c["de"], py + c["h"], pz + c["dn"])
        a, e, d = math.radians(c["bearing"]), math.radians(c["elevation"]), c["distance"]
        x, z = at[0] + d * math.cos(e) * math.sin(a), at[2] + d * math.cos(e) * math.cos(a)
        y, floor = at[1] + d * math.sin(e), await ctx.ground(x, z)
        if not (y < ctx.lake - 0.5 and abs(floor - ctx.lake) < 0.5):    # the page's ground is the lake's surface on
            y = max(y, floor + V.EYE_M)                                   # water: an underwater camera stays under it
        eye = (x, y, z)
        hour = c["hour"]
        if y >= floor + V.EYE_M:          # an underwater camera stays where planned; any other is placed as all stills are
            eye, _ = await ctx.place(eye, at, hour)
        out.append({"eye": eye, "at": at, "hour": hour, "role": "suggested-" + c["role"].removeprefix("suggested-")})
    return out
