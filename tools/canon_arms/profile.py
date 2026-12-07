"""The `profile` arm: the `plan` arm's stills, with one more in daylight from the side at eye level, square to the line
between the two places the row names farthest apart (or across its one place), so a rise or a slope shows in profile. The `level` arms move a blocked eye along its line rather than raising it."""
import math

from tools import canon_views as V
from tools.canon_arms import MAX_STILLS, plan
from tools.inspection import inventory as inv_mod

EYE_M = 1.7
LEVEL = {"level-brief": True}                   # arms that keep the eye level, moving it along its line until clear


async def stills(ctx, row):
    out = await plan.stills(ctx, row)
    if len(out) >= MAX_STILLS:                  # keep the plan still, drop the last of the control's
        out = out[:MAX_STILLS - 2] + out[-1:]
    places = [await ctx.point(o) for o in V.named_objects(row, ctx.inventory)]
    if not places:
        return out
    a, b = max(((p, q) for p in places for q in places), key=lambda pq: math.dist(pq[0], pq[1]))
    dx, dz = b[0] - a[0], b[2] - a[2]
    span = math.hypot(dx, dz)
    if span < 1.0:
        dx, dz, span = 1.0, 0.0, max(plan.MIN_SPAN_M, 1.0)
    mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
    at = (mx, await ctx.ground(mx, mz) + EYE_M, mz)
    back = max(span, plan.MIN_SPAN_M)
    ex, ez = mx - dz / span * back, mz + dx / span * back
    start = (ex, await ctx.ground(ex, ez) + EYE_M, ez)
    eye, _ = await (ctx.clear(start, at, inv_mod.DAY) if LEVEL.get(getattr(ctx, "arm", "")) else
                    ctx.place(start, at, inv_mod.DAY, need_target=True))
    return out + [{"eye": eye, "at": at, "hour": inv_mod.DAY, "role": "profile"}]
