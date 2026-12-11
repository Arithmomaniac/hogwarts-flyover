"""The `plan` arm: the scorecard's stills, with one high, steep still in daylight that frames every place the row names,
so a distance, an order or a route has both ends and the ground between them in one frame."""
import math

from tools import canon_views as V
from tools.canon_arms import MAX_STILLS
from tools.inspection import inventory as inv_mod

MIN_SPAN_M = 60.0


async def stills(ctx, row):
    keep = [{k: im[k] for k in ("eye", "at", "hour", "role")} for im in ctx.control.get(row["id"], [])
            if not im.get("blank") and not im.get("blocked")][:MAX_STILLS - 1]
    places = [await ctx.point(o) for o in V.named_objects(row, ctx.inventory)]
    if not places:
        return keep
    cx = sum(p[0] for p in places) / len(places)
    cz = sum(p[2] for p in places) / len(places)
    span = max([MIN_SPAN_M] + [math.dist((a[0], a[2]), (b[0], b[2])) for a in places for b in places]
               + [o.size or 0.0 for o in V.named_objects(row, ctx.inventory)])
    centre = (cx, await ctx.ground(cx, cz), cz)
    rise = 1.3 * span + 60.0
    eye = (cx, centre[1] + rise, cz - 0.45 * rise)
    return keep + [{"eye": eye, "at": centre, "hour": inv_mod.DAY, "role": "plan"}]
