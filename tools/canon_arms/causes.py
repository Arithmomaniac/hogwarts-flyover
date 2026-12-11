"""Sort the reasons of the scorecard's unsettled rows into named causes, with one Copilot SDK call (structured output),
so the next experiment round's arms come from the largest causes rather than a guess. Runs in the judge environment:

    build\\judge-venv\\Scripts\\python.exe -X utf8 -m tools.canon_arms.causes [--out build/canon/arms/causes.json]

The rows are the scorecard's cannot-tell, split and unseen rows and every unstable row. The model sees each row's id,
assertion and the judges' reasons and better views (never the book's text), and returns causes, each with the rows it
covers, whether another camera could fix it, and the camera change that would.
"""
import argparse
import asyncio
import json
import sys

from tools import canon, canon_views as V
from tools.paths import write_atomic

OUT = V.OUT / "arms" / "causes.json"
PROMPT = """These are rows of a register of assertions about a 3D model of Hogwarts and its grounds. For each, vision
judges looked at rendered camera stills of the model and could not settle whether the assertion holds, or wavered.
Their reasons and their suggested better views follow. Sort the rows into at most 8 causes of failure, each a short
name and a one-sentence description. Every row goes in exactly one cause. For each cause say whether a different
camera, hour or extra information for the judges could fix it ("camera", "brief" or "none"), and in one sentence the
concrete change to the stills or the brief that would fix most of its rows. Name causes by what is wrong with the
stills or the brief, not by subject (good: "camera inside a wall"; bad: "castle rows").

Rows:
"""


async def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)
    from typing import Literal
    from pydantic import BaseModel, ConfigDict

    class Cause(BaseModel):
        model_config = ConfigDict(extra="forbid")
        name: str
        description: str
        fix: Literal["camera", "brief", "none"]
        change: str
        rows: list[str]

    class Causes(BaseModel):
        model_config = ConfigDict(extra="forbid")
        causes: list[Cause]

    doc = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
    card = json.loads(V.SCORECARD.read_text(encoding="utf-8"))["rows"]
    rows = [k for k, r in card.items() if r["agreement"] in ("cannot-tell", "split", "unseen") or r.get("unstable")]
    lines = []
    for k in rows:
        seats = card[k]["seats"]
        reasons = " | ".join(f"{n}: {s['verdict']}: {s['reason']}" for n, s in seats.items())
        better = "; ".join(b for s in seats.values() for b in V.views_of(s))[:400]
        lines.append(f"- {k}: {doc[k]['assertion']}\n  judges: {reasons}\n  better views: {better or '-'}")
    nano = []
    async with V.judge_client() as client:
        session = await client.create_session(
            model="gpt-6.2-astra", inference={"reasoning_effort": "medium"}, tools={"available_tools": []},
            events={"on_event": lambda e: nano.append(
                getattr(getattr(e.data, "copilot_usage", None), "total_nano_aiu", 0) or 0)})
        prompt = PROMPT + "\n".join(lines)
        for _ in range(3):
            got = await session.send_and_wait_typed(prompt, Causes, timeout=900)
            assigned = [r for c in got.causes for r in c.rows]
            if (0 < len(got.causes) <= 8 and all(c.name.strip() and c.rows for c in got.causes)
                    and sorted(assigned) == sorted(rows)):
                break
            prompt = ("That answer did not sort every listed row exactly once. Sort the rows listed above into at most 8 "
                      "named causes, each with its rows, every row in exactly one cause, using only the listed ids.")
        else:
            await session.disconnect()
            print("no usable sorting after three tries; nothing written", file=sys.stderr)
            return 1
        await session.disconnect()
    known = set(rows)
    causes = [dict(c.model_dump(), rows=[r for r in c.rows if r in known]) for c in got.causes]
    causes.sort(key=lambda c: -len(c["rows"]))
    out = {"rows": len(rows), "credits": round(sum(nano) / 1e9, 1), "causes": causes,
           "unassigned": sorted(known - {r for c in causes for r in c["rows"]})}
    write_atomic(__import__("pathlib").Path(args.out), (json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    for c in causes:
        print(f"{len(c['rows']):4}  {c['fix']:6}  {c['name']}: {c['change']}")
    print(f"{len(rows)} rows, {len(out['unassigned'])} unassigned, {out['credits']} credits")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
