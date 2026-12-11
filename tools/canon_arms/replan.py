"""The `replan` arm: the suggested arm's cameras planned again with feedback (tools.canon_arms.suggested_plan --arm
replan --feedback), so the planner knows why the current stills failed; each camera placed until its target is
visible. A row the plan has no cameras for keeps the control's stills."""
import json

from tools.canon_arms import ARMS, suggested

PLAN = ARMS / "replan" / "plan.json"


async def stills(ctx, row):
    own = ARMS / getattr(ctx, "arm", "replan") / "plan.json"       # a later pass (replan2...) plans into its own arm
    suggested._plan = json.loads((own if own.exists() else PLAN).read_text(encoding="utf-8"))["rows"]
    planned = await suggested.planned(ctx, row)
    if not planned:
        return suggested.control(ctx, row)
    size = (ctx.obj.size or 0.0) if ctx.obj else 0.0
    placed = []
    for s in planned:
        eye, _ = await ctx.place(s["eye"], s["at"], s["hour"], need_target=True, size=size)
        placed.append(dict(s, eye=eye))
    return placed
