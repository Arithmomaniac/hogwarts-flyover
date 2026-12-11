"""Experiment arms for the book scorecard's cameras (/lever arms): each arm is a camera strategy, a module
tools/canon_arms/NAME.py with

    async def stills(ctx, row) -> list[dict]     # each {"eye": (e, h, n), "at": (e, h, n), "hour": float, "role": str}

shot on a sample of rows into build/canon/arms/NAME/views.json (canon.json is never touched), then judged there with
`tools.canon_views judge SEAT MODEL --arm NAME --runs 3` and measured against the control arm (the scorecard's own
stills, judged afresh in the same round).

    python -X utf8 -m tools.canon_arms shoot NAME --rows dev|holdout|ID,ID... [--gpu nvidia|amd]
    python -X utf8 -m tools.canon_arms measure control NAME ... --rows dev|holdout [--out FILE]
    python -X utf8 -m tools.canon_arms round control NAME ... --rows dev|holdout   # shoot, judge both seats x3, measure
    python -X utf8 -m tools.canon_arms adopt NAME

The metric is trustworthy rows (trustworthy): the council settles the row, both seats committed and each seat's runs
agreed; the settled share is reported beside it.

A strategy sees `ctx` (Ctx below): the page session, the inventory, the row's anchor object, the control's stills of
the row, and the judges' suggestions of better views (better_views) from the scorecard's runs.
"""
import argparse
import asyncio
import collections
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path

from tools import canon, canon_views as V
from tools.paths import PAGE, page_tag, write_atomic

ARMS = V.OUT / "arms"
SAMPLE = ARMS / "sample.json"
MAX_STILLS = 6
SEATS = ("opus", "astra")


def sample_rows(spec):
    if spec in ("dev", "holdout"):
        return json.loads(SAMPLE.read_text(encoding="utf-8"))[spec]
    return [x for x in spec.split(",") if x]


def suggestions(rid):
    """The better views the scorecard's judges suggested for a row, newest first."""
    views = json.loads(V.VIEWS.read_text(encoding="utf-8"))
    out = []
    for seat in SEATS:
        for run in reversed(V.read_log(V.JUDGE_LOG / f"{seat}.jsonl", views["page_hash"], views["rows"]).get(rid, [])):
            for text in V.views_of(run["verdict"]):
                if text not in out:
                    out.append(text)
    return out


class Ctx:
    """What a strategy works with. Coordinates are world metres (east, height, north); hours are numbers."""

    def __init__(self, session, inventory, lake, sun, code, control):
        self.session, self.inventory, self.lake, self.sun, self.code = session, inventory, lake, sun, code
        self.control = control              # {row id: [image record of the scorecard's stills]}
        self.row = self.anchor = self.obj = None

    def hour(self, h):
        return self.session.named[h] if isinstance(h, str) else h

    async def ground(self, x, z):
        await self.session.fetch_ground((x, z))
        return self.session.ground(x, z)

    async def water(self, x, z):
        """(bed, surface) of the ground at (x, z) (canon_views.water_at)."""
        return await V.water_at(self.session, x, z)

    async def frame(self, obj, hour):
        """((close eye, target), (context eye, target)) of an inventory object, as the scorecard frames it."""
        return await V.frame_object(self.session, obj, self.sun, self.code, hour)

    async def point(self, obj, eye=False):
        return await V.point_of(self.session, obj, eye)

    async def near(self, eye, target, hour):
        """Share of the frame ending on something (not sky) within canon_views.NEAR_M of the camera."""
        return await V.near_share(self.session, eye, target, hour)

    async def clear(self, eye, target, hour):
        """(eye, near share): the eye moved along its line until its view is clear (canon_views.clear_eye)."""
        return await V.clear_eye(self.session, eye, target, hour)

    async def place(self, eye, target, hour, forward=False, need_target=False, size=0.0):
        """(eye, near share): where the scorecard would stand this camera (canon_views.place)."""
        return await V.place(self.session, eye, target, hour, forward, need_target, size)

    async def probe(self, eye, target, hour):
        """The probe's grid of the view: [(x, y, hit distance, material)] (material 0 sky, 1 ground, 2 water, 3 trees)."""
        from tools.inspection import frame, shoot
        yaw, pitch = frame.aim(eye, target)
        frames = await self.session.page.evaluate(
            "([p, yaw, pitch, h]) => { __hog.camera(p, yaw, pitch); __hog.tod(h); return __hog.frames; }",
            [list(eye), yaw, pitch, hour])
        await self.session.settle(frames, shoot.PROBE_FRAMES)
        return (await self.session.page.evaluate(shoot.GRID))["out"]

    def suggestions(self, rid):
        return suggestions(rid)


async def shoot_arm(name, rows, inventory, gpu, strategy=None, labels=False, brief=False):
    from playwright.async_api import async_playwright
    from tools.inspection import inventory as inv_mod, review, shoot
    strategy = strategy or name
    mod = None if strategy == "control" else importlib.import_module(f"tools.canon_arms.{strategy}")
    control = json.loads(V.VIEWS.read_text(encoding="utf-8"))["rows"]
    out = {}
    if mod is None and not labels:
        return {r["id"]: [dict(im, brief=True) if brief else im for im in control.get(r["id"], [])] for r in rows}
    V.SHOTS.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as pw:
        browser, session, _, errors = await shoot.open_page(pw, PAGE, gpu, shoot.SCALE)
        lake = await session.page.evaluate("DATA.meta.lake")
        sun = (await session.page.evaluate("(h) => __hog.light(h)", inv_mod.DAY))["az"]
        for h in [x / 20 for x in range(17 * 20, 23 * 20)]:
            if (await session.page.evaluate("(h) => __hog.light(h)", h))["el"] <= V.LOW_SUN_DEG:
                session.named["low sun"] = h
                break
        ctx = Ctx(session, inventory, lake, sun, shoot.tree_code(PAGE.read_text(encoding="utf-8", errors="replace")),
                  control)
        ctx.arm = name
        for row in rows:
            ctx.row, ctx.anchor = row, V.anchor_of(row, inventory)
            ctx.obj = inventory.get(ctx.anchor)
            try:
                wanted = ([{k: im[k] for k in ("eye", "at", "hour", "role")} for im in control.get(row["id"], [])
                           if not im.get("blank") and not im.get("blocked")] if mod is None
                          else await mod.stills(ctx, row))[:MAX_STILLS]
            except Exception as e:      # a strategy that fails on a row leaves it without stills: it counts against the arm
                print(f"{row['id']}: strategy failed: {type(e).__name__}: {e}", flush=True)
                wanted = []
            records = []
            for w in wanted:
                eye = tuple(round(v, V.PRECISION) for v in w["eye"])
                at = tuple(round(v, V.PRECISION) for v in w["at"])
                hour = round(ctx.hour(w["hour"]), 2)
                if await V.in_water(session, eye):
                    print(f"{row['id']}: skipped camera {w.get('role', name)}: the renderer has no underwater view",
                          flush=True)
                    continue
                file = V.camera_file(eye, at, hour)
                if not (V.SHOTS / file).exists() or review.blank(V.SHOTS / file):
                    await V.render(session, eye, at, hour, V.SHOTS / file)
                near = await V.near_share(session, eye, at, hour)
                records.append({"file": file, "eye": list(eye), "at": list(at), "hour": hour,
                                "role": w.get("role", name), "look_for": V.look_for(row),
                                "blank": review.blank(V.SHOTS / file), "near": near, "blocked": near >= V.BLOCKED})
                if brief:
                    records[-1]["brief"] = True
                if labels:
                    records[-1]["labels"] = await V.labels_of(session, V.named_objects(row, inventory), eye, at, hour)
            out[row["id"]] = records
            print(f"{row['id']}: {', '.join(r['role'] + ('*' if r['blocked'] else '') for r in records)}", flush=True)
        await browser.close()
    if errors:
        raise RuntimeError(f"page errors: {errors}")
    return out


def cmd_shoot(args):
    from tools import locks
    from tools.inspection import inventory as inv_mod
    doc = canon.load(canon.CANON)
    ids = set(sample_rows(args.rows))
    views_path = V.place_of(args.name)[0]
    views_path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(views_path.read_text(encoding="utf-8")) if views_path.exists() else {}
    old = old.get("rows", {}) if old.get("page_hash") == page_tag() else {}
    rows = [r for r in doc["rows"] if r["id"] in ids and (args.again or r["id"] not in old)]
    inventory = {o.id: o for o in inv_mod.load(inv_mod.OUT_DIR / "inventory.json")}
    if not rows:
        out = {}
    elif (args.strategy or args.name) == "control" and not args.labels:
        out = asyncio.run(shoot_arm(args.name, rows, inventory, args.gpu, "control", brief=args.brief))
    else:
        with locks.gpu_work(args.gpu, f"canon arm {args.name} ({len(rows)} rows)"):
            out = asyncio.run(shoot_arm(args.name, rows, inventory, args.gpu, args.strategy, args.labels, args.brief))
    now = json.loads(views_path.read_text(encoding="utf-8")) if views_path.exists() else {}
    now = now.get("rows", {}) if now.get("page_hash") == page_tag() else {}     # read again: another shoot may have written
    write_atomic(views_path, json.dumps({"page_hash": page_tag(), "arm": args.name, "rows": dict(now, **out)},
                                        indent=1).encode("utf-8"))
    print(f"{args.name}: {len(out)} rows into {views_path}")
    return 0


def seat_verdicts(arm, rows):
    """[{row id: seat verdict}] per seat of an arm; rows a seat has not judged are left out."""
    _, _, vdir = V.place_of(arm)
    return [json.loads((vdir / f"{s}.json").read_text(encoding="utf-8"))["verdicts"] for s in SEATS]


def council_of(arm, rows):
    """{row id: council verdict} of an arm, from its seats' verdict files; rows a seat has not judged are left out."""
    seats = seat_verdicts(arm, rows)
    return {r: V.council([s[r]["verdict"] for s in seats]) for r in rows if all(r in s for s in seats)}


def trustworthy(seat_verdicts_of_row):
    """A row's verdict is trustworthy when every seat committed to the same holds/shows/omits and each seat's runs
    agreed: no seat abstained and none wavered."""
    vs = [v["verdict"] for v in seat_verdicts_of_row]
    return vs[0] != "cannot-tell" and len(set(vs)) == 1 and \
        all(len(set(v.get("runs", [v["verdict"]]))) == 1 for v in seat_verdicts_of_row)


def credits(arm, rows):
    _, log_dir, _ = V.place_of(arm)
    total = 0.0
    for s in SEATS:
        p = log_dir / f"{s}.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line)["row"] in rows:
                    total += json.loads(line)["aic"]
    return total


def bootstrap(deltas, n=10000, seed=1):
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choice(deltas) for _ in deltas) / len(deltas) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def measure(arms, rows):
    """{arm: {"settled", "trust", "match", "n", "credits_per_row", "verdicts", "trust_delta", "trust_ci",
    "settled_delta", "settled_ci"}} against arms[0], over the rows every arm has judged."""
    doc = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
    seats = {a: seat_verdicts(a, rows) for a in arms}
    common = [r for r in rows if all(r in s for a in arms for s in seats[a])]

    def stats(a):
        council = {r: V.council([s[r]["verdict"] for s in seats[a]]) for r in common}
        settled = {r: council[r] not in ("cannot-tell", "split") for r in common}
        trust = {r: settled[r] and trustworthy([s[r] for s in seats[a]]) for r in common}
        right = [r for r in common if settled[r] and
                 V.agreement(council[r], V.register_verdict(doc[r])) in ("agree", "agree-fails")]
        return council, settled, trust, right
    out, base = {}, stats(arms[0])
    for a in arms:
        council, settled, trust, right = stats(a)
        n = max(1, len(common))
        m = {"n": len(common), "settled": sum(settled.values()) / n, "trust": sum(trust.values()) / n,
             "match": len(right) / max(1, sum(settled.values())), "credits_per_row": credits(a, rows) / n,
             "verdicts": dict(collections.Counter(council.values()))}
        if a != arms[0]:
            for key, mine, theirs in (("trust", trust, base[2]), ("settled", settled, base[1])):
                deltas = [mine[r] - theirs[r] for r in common]
                m[key + "_delta"] = sum(deltas) / n
                m[key + "_ci"] = bootstrap(deltas) if deltas else (0.0, 0.0)
        out[a] = m
    return out


def cmd_measure(args):
    rows = sample_rows(args.rows)
    got = measure(args.arms, rows)
    print(f"{next(iter(got.values()))['n']} of {len(rows)} rows judged by every arm")
    for a, m in got.items():
        line = (f"{a:>16}: trustworthy {m['trust']:.3f}, settled {m['settled']:.3f}, matches register "
                f"{m['match']:.3f} of settled, {m['credits_per_row']:.1f} credits/row; {m['verdicts']}")
        if "trust_delta" in m:
            line += (f"\n{'':>18}trustworthy {m['trust_delta']:+.3f} (95% CI {m['trust_ci'][0]:+.3f} .. "
                     f"{m['trust_ci'][1]:+.3f}); settled {m['settled_delta']:+.3f} (95% CI {m['settled_ci'][0]:+.3f} .. "
                     f"{m['settled_ci'][1]:+.3f})")
        print(line)
    if args.out:
        write_atomic(Path(args.out), (json.dumps(got, indent=1) + "\n").encode("utf-8"))
    return 0


def cmd_adopt(args):
    """The arm's stills become the rows' stills: `still` checks in canon.json marked by canon_views.ADOPTED_BY (which
    shoot then shows instead of its own framing), their images in build/canon/views.json, and the arm's judge runs on
    those images copied into the scorecard's logs."""
    from tools.inspection import inventory as inv_mod
    doc = canon.load(canon.CANON)
    arm_views = json.loads(V.place_of(args.name)[0].read_text(encoding="utf-8"))
    views = json.loads(V.VIEWS.read_text(encoding="utf-8"))
    if arm_views["page_hash"] != views["page_hash"]:
        raise SystemExit(f"the arm's stills are of page {arm_views['page_hash']}, the scorecard's of {views['page_hash']}")
    lake = V.lake_level(arm_views["page_hash"])
    inventory = {o.id: o for o in inv_mod.load(inv_mod.OUT_DIR / "inventory.json")}
    by = V.ADOPTED_BY.format(arm=args.name)
    adopted = []
    for row in doc["rows"]:
        anchor = V.anchor_of(row, inventory)
        if anchor is None:
            continue
        obj = inventory[anchor]
        xz = (obj.at[0], obj.at[2])
        # an adopted or auto-framed still marked superseded was retired (the renderer has no underwater view): an arm
        # shot before then may still hold its camera, which adopting must not bring back
        live = [r for r in arm_views["rows"].get(row["id"], [])
                if not any(V.frame_matches_retired_still(r, still, inventory, lake)
                           for still in V.retired_stills(row))]
        records = [r for r in live if not r.get("blank") and not r.get("blocked")]
        if not records:
            continue
        row["check"] = [c for c in row["check"] if not V.is_adopted(c) or c.get("superseded")]   # an arm's stills replace any adopted before
        for check in row["check"]:
            if check["kind"] == "still" and check.get("by") != V.AUTO_BY:
                check["superseded"] = True
        row["check"].extend(V.to_still(anchor, xz, lake, r["eye"], r["at"], r["hour"], r["look_for"],
                                       r["role"]) | {"by": by, "brief": bool(r.get("brief")),
                                                     "labelled": bool(r.get("labels"))} for r in records)
        views["rows"][row["id"]] = live
        adopted.append(row["id"])
    canon.dump(canon.CANON, doc)
    write_atomic(V.VIEWS, json.dumps(views, indent=1).encode("utf-8"))
    copied = 0
    for seat in SEATS:
        src = V.place_of(args.name)[1] / f"{seat}.jsonl"
        if src.exists():
            lines = [l for l in src.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["row"] in adopted]
            dst = V.JUDGE_LOG / f"{seat}.jsonl"
            have = set(dst.read_text(encoding="utf-8").splitlines()) if dst.exists() else set()
            lines = [l for l in lines if l not in have]       # adopting again copies only runs not yet copied
            with dst.open("a", encoding="utf-8") as out:
                out.write("".join(l + "\n" for l in lines))
            copied += len(lines)
    print(f"{args.name}: adopted on {len(adopted)} rows; {copied} judge runs copied into the scorecard's logs")
    return 0


JUDGE_PY = V.ROOT / "build" / "judge-venv" / "Scripts" / "python.exe"
MODELS = {"opus": "claude-opus-5.5", "astra": "gpt-6.2-astra"}
ARM_SPECS = {                       # arm name -> (strategy module, labels); other names are their own module, unlabelled
    "control": ("control", False), "labels": ("control", True), "visible": ("visible", False),
    "visible-labels": ("visible", True), "brief": ("control", False), "control4": ("control", False), "plan-brief": ("plan", False), "profile-brief": ("profile", False), "level-brief": ("profile", False),
}


def briefed(arm):
    """Whether an arm's judges are given canon_views.ACCEPTANCE, what the images must show."""
    return arm == "brief" or arm.endswith("-brief")


def spec_of(arm):
    return ARM_SPECS.get(arm, (arm, arm.endswith("-labels")))


def cmd_round(args):
    """One round of the experiment: shoot every arm on the rows (both GPUs at once, an arm each, under their locks),
    judge every arm with both seats `--runs` times (resuming), then measure against the first arm. A shoot or a judge
    that fails is run once more; a second failure stops the round."""
    py = sys.executable
    logs = V.OUT / "arms" / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def run_all(cmds):
        procs = [(name, subprocess.Popen(cmd, stdout=open(logs / f"{name}.out", "a", encoding="utf-8"),
                                         stderr=subprocess.STDOUT, cwd=V.ROOT)) for name, cmd in cmds]
        return [name for name, p in procs if p.wait() != 0]

    gpus = ("nvidia", "amd")
    shoots = []
    gpu_arms = [a for a in args.arms if spec_of(a) != ("control", False)]     # the control copies stills: no GPU
    for arm in args.arms:
        strategy, labels = spec_of(arm)
        gpu = gpus[gpu_arms.index(arm) % 2] if arm in gpu_arms else "nvidia"
        cmd = [py, "-X", "utf8", "-m", "tools.canon_arms", "shoot", arm, "--rows", args.rows, "--strategy", strategy,
               "--gpu", gpu] + (["--labels"] if labels else []) + (["--brief"] if briefed(arm) else [])
        shoots.append((f"shoot-{arm}", cmd))
    for attempt in range(2):
        failed = run_all(shoots)            # every shoot at once: those on one GPU queue on its lock
        shoots = [s for s in shoots if s[0] in failed]
        if not shoots:
            break
    if shoots:
        raise SystemExit(f"shoots failed twice: {[n for n, _ in shoots]} (logs in {logs})")
    print(f"shot {len(args.arms)} arms", flush=True)
    judges = [(f"judge-{arm}-{seat}", [str(JUDGE_PY), "-X", "utf8", "-m", "tools.canon_views", "judge", seat, model,
                                       "--arm", arm, "--runs", str(args.runs), "--workers", str(args.workers)])
              for arm in args.arms for seat, model in MODELS.items()]
    for attempt in range(2):
        failed = run_all(judges)            # every arm and seat at once; each resumes from its own log
        judges = [j for j in judges if j[0] in failed]
        if not judges:
            break
    if judges:
        raise SystemExit(f"judges failed twice: {[n for n, _ in judges]} (logs in {logs})")
    out = args.out or str(V.OUT / "arms" / f"round-{'-'.join(args.arms)}-{args.rows}.json")
    return cmd_measure(argparse.Namespace(arms=args.arms, rows=args.rows, out=out))


def main(argv):
    p = argparse.ArgumentParser(prog="python -X utf8 -m tools.canon_arms", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shoot")
    s.add_argument("name")
    s.add_argument("--rows", default="dev")
    s.add_argument("--gpu", choices=("nvidia", "amd"), default="nvidia")
    s.add_argument("--strategy", help="the camera strategy module, if not NAME (control: the scorecard's stills)")
    s.add_argument("--labels", action="store_true", help="tell the judges where the row's places are in each image")
    s.add_argument("--brief", action="store_true", help="tell the judges what the images must show (canon_views.ACCEPTANCE)")
    s.add_argument("--again", action="store_true", help="shoot rows the arm already has again")
    s = sub.add_parser("measure")
    s.add_argument("arms", nargs="+")
    s.add_argument("--rows", default="dev")
    s.add_argument("--out")
    s = sub.add_parser("round")
    s.add_argument("arms", nargs="+")
    s.add_argument("--rows", default="dev")
    s.add_argument("--runs", type=int, default=3)
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--out")
    s = sub.add_parser("adopt")
    s.add_argument("name")
    ns = p.parse_args(argv)
    return {"shoot": cmd_shoot, "measure": cmd_measure, "round": cmd_round, "adopt": cmd_adopt}[ns.cmd](ns)
