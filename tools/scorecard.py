"""Current evidence for every requirement in canon.json, in plain English, with live cameras for image-based results.

    python3 -X utf8 -m tools.scorecard [--out _site/scorecard.html] [--flyover index.html]

Standard library only, so the Pages workflow runs it without the build's environment. The page holds the register's
own words (its assertions and readings, which canon.py's no-text scan has passed), the judges' reasons (scanned
by canon_views.assemble), the closing citations and links to White Hound's pages, and no book text. A result counts only
evidence that is current for the scene and the requirement. A row without a current result also shows its last judged one,
labelled with the page version it was judged on and counted separately; older reviewers' words are left out. For image-based
results the overlay loads the flyover (`--flyover`, beside the scorecard) and moves its camera with __hog.view; its link opens
the same camera in a new tab (?eye=E,H,N&at=E,H,N&tod=H). A banner shows when the scorecard's shots were taken on a page
other than the one beside it.
"""
import argparse
import datetime
import hashlib
import html
import json
import sys
from collections import Counter
from pathlib import Path

from tools import canon_evidence as E

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "canon.json"
SCORECARD = ROOT / "canon_scorecard.json"
REMEASURE = "python -X utf8 -m tools.canon_views remeasure"
PAGE = ROOT / "hogwarts-flyover.html"
RESULT_LABELS = {E.PASS: "Passes", E.FAIL: "Fails", E.UNRESOLVED: "Not settled"}
LAST_LABELS = {E.PASS: "Passed then", E.FAIL: "Failed then", E.UNRESOLVED: "Not settled then"}
CHANGED_LABEL = "Wording or ruling changed since"
BOTH_PASS, BOTH_FAIL, DIFFERENT, ABSTAINS = "both-pass", "both-fail", "different", "abstains"
IMAGE_LABELS = {BOTH_PASS: "All say it passes", BOTH_FAIL: "All say it fails",
                DIFFERENT: "They disagree", ABSTAINS: "At least one can't tell or hasn't looked"}
NO_METHOD = "none"
METHOD_LABELS = {"images": "AI looked at pictures", "measurement": "Measured in the 3D scene",
                 "images + measurement": "Pictures and measurement", NO_METHOD: "Not checked yet"}
REVIEWER_NAMES = {"opus": "Claude Opus", "astra": "GPT Astra"}
READERS = {"book": "the books", "ours": "the authors", "user": "the site owner", "wh": "White Hound"}
REGISTER_HEADING = "Authors' recorded verdict"
VERDICT_LABELS = {"holds": "Passes", "shows": "Shows the opposite", "omits": "Missing",
                  "cannot-tell": "Can't tell", "split": "Undecided"}
CURRENT_IMAGE_REASONS = (E.TOO_FEW, E.INCOMPLETE, E.UNSTABLE, E.SUFFICIENT)
SEAT_LABELS = {E.TOO_FEW: "Too few looks", E.INCOMPLETE: "Can't tell", E.UNSTABLE: "Changes its answer"}
# Plain-English page text for canon_evidence's codes. Kept here: canon_evidence.py is a measurement input, so
# rewording it there would mark every measurement out of date.
REASON_TEXT = {
    E.MISSING: "At least one of the two AI reviewers has not looked at the current scene, and no measurement settles it.",
    E.LEGACY: "The picture reviews on file were made under older checking rules, so they don't count.",
    E.STALE: "The scene or the requirement changed after the last check, so it needs checking again.",
    E.NO_USABLE_STILLS: "Every saved picture was blank or blocked, so the AI reviewers had nothing to look at.",
    E.TOO_FEW: f"Each AI reviewer must look at least {E.MIN_SAMPLES} times; at least one hasn't yet.",
    E.INCOMPLETE: "The AI reviewers looked, but the pictures don't show enough to decide.",
    E.UNSTABLE: "An AI reviewer gave different answers on different looks.",
    E.CONFLICT: "The evidence points both ways, so it isn't settled.",
    E.ERROR: "The AI check failed to run. This is a tooling problem, not a problem with the scene.",
    E.SUFFICIENT: f"Both AI reviewers looked at least {E.MIN_SAMPLES} times and gave the same answer each time.",
    E.MEASURED: "Measured in the 3D scene.",
    E.PARTIAL_MEASUREMENT: "Measured in the 3D scene, but the measurement alone can't settle it.",
}
# The page's wording for a measurement, where it differs from its policy's own (canon_evidence.MEASUREMENTS).
MEASUREMENT_TEXT = {
    E.HUT_MEASUREMENT: {
        "title": "Height of Hagrid's hut",
        "scope": "Height of the roof above the floor at the front door, for the hut's outside walls and roof.",
        "values": {"ridge_above_floor": "Roof ridge above the floor", "eaves_above_floor": "Roof edge above the floor"},
        "limitations": "The inside of the hut isn't modelled, so this says nothing about rooms or ceilings.",
    },
    E.SHACK_MEASUREMENT: {
        "title": "How high the Shrieking Shack stands above Hogsmeade",
        "scope": "Compares the ground under the Shack with the ground under every other building in the village.",
        "values": {"above_highest_other_building": "Shack above the highest other building",
                   "above_three_broomsticks": "Shack above the Three Broomsticks"},
        "limitations": "Only compares where the buildings stand; the path up to the Shack isn't checked.",
    },
    E.SHIP_MEASUREMENT: {
        "title": "Distance from the Durmstrang ship to dry land",
        "scope": "Finds where the hull meets the lake and the nearest dry bank, checking every half metre within "
                 "30 m of the ship.",
        "values": {"gap_to_dry_ground": "Gap from the hull to dry ground",
                   "deck_above_lake": "Height of the deck above the lake there",
                   "plank_length": "Plank needed from the deck to the bank"},
        "limitations": "The ship is a fixed model: no gangway, steps or people getting off are modelled.",
    },
    E.LONDON_MEASUREMENT: {
        "title": "Direction and distance from London",
        "scope": "The straight course over the globe from King's Cross station to the castle's real-world location.",
        "values": {"distance": "Distance from King's Cross",
                   "north_lead": "How far north the course heads beyond its sideways drift (positive means within 45 "
                                 "degrees of north)"},
        "limitations": "Checks where the school is, not the railway's own route.",
    },
    E.HOLLOW_MEASUREMENT: {
        "title": "Rain pooling on the vegetable patch",
        "scope": "How deep rain would stand on the patch if it couldn't drain, and how much of the shortest clear walk "
                 "starting at the main doors' steps and ending at the closest greenhouse in the north group crosses "
                 "the patch.",
        "values": {"median_depth_over_patch": "Typical depth of standing rain on the patch",
                   "deepest_over_patch": "Deepest standing rain on the patch",
                   "walk_on_patch": "Distance walked on the patch", "walk_length": "Length of the walk"},
        "limitations": "Rain soaking in or drains aren't modelled, and the walk is the shortest clear one, not a "
                       "drawn path.",
    },
    E.APPROACH_MEASUREMENT: {
        "title": "Walking to the greenhouses across the vegetable beds",
        "scope": "The shortest clear walks from the castle doors and from Hagrid's hut to each group of greenhouses; "
                 "the group whose walk crosses the beds most counts.",
        "values": {"castle_walk_on_patch": "From the castle, distance walked on the beds",
                   "cabin_walk_on_patch": "From the hut, distance walked on the beds"},
        "limitations": "The shortest clear walk stands in for the path people take; gaps in the patch's low wall "
                       "aren't modelled.",
    },
    E.DESCENT_MEASUREMENT: {
        "title": "Descent on foot from the castle steps to a low lake bank",
        "scope": "Searches every walk from the foot of the castle steps over open ground, never steeper than 30%, to "
                 "the lake's edge, and follows the shortest one that reaches a low bank.",
        "values": {"bank_above_lake": "Height of the bank above the lake",
                   "lawn_lead": "How much more of the walk is on lawn than off it",
                   "walk_length": "Length of the walk", "net_descent": "Total drop from the steps to the bank",
                   "greatest_climb": "Biggest uphill stretch on the way"},
        "limitations": "Slopes are read on a 2 m grid, and trees from how dense the woods are rather than single "
                       "trunks.",
    },
    E.RING_MEASUREMENT: {
        "title": "Open ground about 200 yards from Hagrid's hut",
        "scope": "Looks at all ground 170-196 m from the hut's front door and counts what is open lawn or meadow, "
                 "free of trees, buildings, walls and water.",
        "values": {"open_on_mid_ring": "Open share, as a length of a circle 183 m out (40% is 460 m)"},
        "limitations": "Trees are read from how dense the woods are; no carriage is placed.",
    },
    E.LAWN_MEASUREMENT: {
        "title": "A flat lawn for the first flying lesson",
        "scope": "Finds open lawns flatter than a 5% slope that, seen from the castle, lie away from the Forbidden "
                 "Forest, and measures the biggest.",
        "values": {"largest_side": "Size of the biggest one, as the side of a square of the same area (1,600 m2 is "
                                   "40 m)"},
        "limitations": "Only the slope of the ground is checked, not how smooth the grass is.",
    },
    E.ROAD_MEASUREMENT: {
        "title": "Road from Hogsmeade's High Street up to the school gates",
        "scope": "Ground height every 2 m along the road from where it leaves the High Street to the gates, and along "
                 "the High Street itself.",
        "values": {"highest_above_junction": "Highest point of the road above the High Street end",
                   "gates_above_junction": "Gates above the High Street end",
                   "total_ascent": "Total uphill along the road",
                   "lowest_relative_to_junction": "Lowest point compared with the High Street end",
                   "platform_above_high_street": "Castle platform above the highest part of the High Street"},
        "limitations": "The road is read from the map's road layer on a 2 m grid.",
    },
}


def page_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def camera_query(view):
    """The page's camera link to a view, with the later books' pieces shown, as in the stills (inspection.shoot.QUERY)."""
    f = lambda v: ",".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in v)
    return f"?pause=1&eye={f(view['eye'])}&at={f(view['at'])}&tod={view['hour']:g}&later=1"


def is_judged(assessment):
    """Whether an assessment settled its row, or weighed everything it rests on and could not. Until one does, the row's
    last judged result stands beside it."""
    if assessment["outcome"] != E.UNRESOLVED:
        return True
    return (assessment["reason"] != E.ERROR and (assessment.get("measurement") or {}).get("reason") != E.STALE
            and all(s["reason"] in (E.INCOMPLETE, E.UNSTABLE, E.SUFFICIENT) for s in assessment["seats"].values()))


def judged_result(stored, assembled):
    """A judged row's result as the scorecard keeps it: its outcome, the page version, the date the results were assembled
    (the reviewers' own dates are not recorded) and the keys of the wording its evidence answered."""
    assessment = stored["assessment"]
    judged_against, pages = {}, []
    if "images" in assessment["route"]:
        evaluation = stored["seats"][next(iter(E.MODELS))]["evaluation"]
        judged_against.update({k: evaluation[k] for k in ("requirement_key", "instruction_key")})
        pages.append(evaluation["page_hash"])
    if "measurement" in assessment["route"]:
        judged_against["measurement_key"] = stored["measurement"]["requirement_key"]
        pages.append(stored["measurement"]["page_hash"])
    return dict({k: assessment[k] for k in ("outcome", "route", "reason")}, page_hash=pages[0], assembled=assembled,
                judged_against=judged_against)


def last_judged(stored, card):
    """A stored row's last judged result: the one its refresh kept, else (cards assembled before refreshes kept it) the
    card's own assessment if that was judged. None when there is none."""
    if "last_judged" in stored:
        return stored["last_judged"]
    if stored.get("assessment") and is_judged(stored["assessment"]):
        return judged_result(stored, card["generated"])
    return None


def wording_changed(row, last):
    now = {"requirement_key": E.requirement_key(row), "instruction_key": E.instruction_key(row),
           "measurement_key": E.measurement_key(row)}
    return any(now[k] != key for k, key in last["judged_against"].items())


def long_date(iso):
    day = datetime.date.fromisoformat(iso)
    return f"{day.day} {day:%B %Y}"


def image_agreement(states, seat_names):
    """What the configured reviewers' current pictures reviews say; older verdicts count as not having looked."""
    outcomes = [states.get(name, {}).get("outcome") for name in seat_names]
    if not outcomes or None in outcomes:
        return ABSTAINS
    if all(o == E.PASS for o in outcomes):
        return BOTH_PASS
    return DIFFERENT if E.PASS in outcomes else BOTH_FAIL


def measurements_due(canon, card, page_tag):
    """The measured rows whose stored measurement is missing or was made on another page or with other code or wording, in
    the register's order."""
    stored, inputs = (card or {}).get("rows", {}), E.measurement_inputs(ROOT)
    due = []
    for r in canon["rows"]:
        if r["id"] in {policy["row"] for policy in E.MEASUREMENTS.values()}:
            record = stored.get(r["id"], {}).get("measurement")
            if not record or E.measurement_state(r, record, page_tag, inputs)["reason"] == E.STALE:
                due.append(r["id"])
    return due


def due_message(due):
    return (f"{len(due)} of {len(E.MEASUREMENTS)} scorecard measurements are out of date: the page, the scene's sources, the "
            f"register or the measuring code has changed since they were made. The public scorecard shows their rows as not "
            f"settled. Run `{REMEASURE}` (under three minutes) and commit canon_scorecard.json with the change.")


def rows_data(canon, card, page_tag=None):
    """The rows the page shows, in the register's order."""
    E.validate_version(card)
    scored = card.get("rows", {}) if card else {}
    inputs = E.measurement_inputs(ROOT) if any(s.get("measurement") for s in scored.values()) else None
    current_page = page_tag or (card or {}).get("page_hash")
    configured_seats = [seat for seat in (card or {}).get("seats", []) if seat.get("seat") and seat.get("model")]
    seat_models = {seat["seat"]: seat["model"] for seat in configured_seats} or E.MODELS
    out = []
    for r in canon["rows"]:
        s = scored.get(r["id"], {})
        seats = {name: dict(verdict) for name, verdict in s.get("seats", {}).items()}
        for verdict in seats.values():
            if E.is_no_usable_stills(verdict):
                verdict["code"] = E.NO_USABLE_STILLS
            elif verdict.get("code") == E.NO_USABLE_STILLS:
                verdict.pop("code")
        register = "holds" if r["holds"] is True else (r["failure"] if r["holds"] is False else "split")
        assessment = E.assess(r, seats, current_page, s.get("measurement"), inputs, s.get("image_review"))
        if (E.has_required_model_error(s.get("errors", []), seat_models)
                and assessment["outcome"] == E.UNRESOLVED):
            assessment["reason"] = E.ERROR
        displayed_states = {name: E.seat_state(r, seats.get(name), current_page, model)
                            for name, model in seat_models.items()}
        for state in displayed_states.values():
            state["current"] = state["reason"] in CURRENT_IMAGE_REASONS
        has_current_images = any(state["reason"] in CURRENT_IMAGE_REASONS
                                 for state in [*assessment["seats"].values(), *displayed_states.values()])
        uses_images = assessment["route"] in ("images", "images + measurement") and has_current_images
        for name, model in seat_models.items():
            displayed_states[name]["used_for_result"] = (
                E.is_required_seat(name, model) and uses_images and displayed_states[name]["current"])
        has_model_review = any((verdict.get("evaluation") or "verdict" in verdict)
                               and not E.is_no_usable_stills(verdict) for verdict in seats.values())
        coverage_review = (bool(assessment.get("image_review_current")) and assessment["route"] == "images"
                           and assessment["reason"] == E.INCOMPLETE and has_model_review)
        measured = assessment.get("measurement")
        if assessment["route"] != "images" and measured and measured["reason"] != E.STALE:
            method = assessment["route"]
        elif uses_images or coverage_review:
            method = "images"
        else:
            method = NO_METHOD
        last = None if is_judged(assessment) else last_judged(s, card)
        if last:
            last = {**{k: last[k] for k in ("outcome", "route", "reason", "page_hash", "assembled")},
                    "changed": wording_changed(r, last)}
        out.append({
            "id": r["id"], "assertion": r["assertion"], "reading": r["reading"]["by"], "last_judged": last,
            "reading_text": r["reading"].get("text"),
            "alternatives": [{"by": a.get("by"), "reading": a.get("reading"), "followed": a.get("followed")}
                             for a in r["alternatives"]],
            "objects": r["object"].get("inventory", []), "register": register,
            "status": r["status"], "cites": s.get("cites") or [{"cite": q["cite"]} for q in r["quote"]],
            "views": [dict(v, query=camera_query(v)) for v in s.get("views", [])],
            "seats": seats, "assessment": assessment, "measurement": s.get("measurement"),
            "image_review": s.get("image_review"), "displayed_seats": displayed_states,
            "method": method, "uses_images": uses_images, "coverage_review": coverage_review,
            "display_result": assessment["outcome"],
            "image_agreement": image_agreement(displayed_states, [seat["seat"] for seat in configured_seats]),
            "errors": s.get("errors", []),
        })
    return out


STYLE = """
:root { color-scheme: light dark; --bg: #fff; --fg: #1f2328; --muted: #59636e; --line: #d1d9e0; --chip: #eff2f5;
  --ok: #1a7f37; --bad: #cf222e; --warn: #9a6700; --info: #0969da; }
@media (prefers-color-scheme: dark) { :root { --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --line: #3d444d;
  --chip: #212830; --ok: #3fb950; --bad: #f85149; --warn: #d29922; --info: #4493f8; } }
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); }
header { padding: 16px 24px; border-bottom: 1px solid var(--line); }
h1 { font-size: 20px; margin: 0 0 6px; }
h2 { font-size: 14px; margin: 12px 0 4px; }
p { margin: 4px 0; color: var(--muted); max-width: 110ch; }
.banner { background: color-mix(in srgb, var(--warn) 18%, transparent); border: 1px solid var(--warn); padding: 8px 12px;
  border-radius: 6px; margin-top: 8px; color: var(--fg); }
.summary { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.controls { display: flex; gap: 12px; flex-wrap: wrap; padding: 10px 24px; border-bottom: 1px solid var(--line);
  position: sticky; top: 0; background: var(--bg); z-index: 2; align-items: center; }
select, input { font: inherit; padding: 4px 6px; background: var(--bg); color: var(--fg); border: 1px solid var(--line);
  border-radius: 6px; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); position: sticky; top: var(--controls-height, 49px); background: var(--bg); }
tbody tr { cursor: pointer; }
tbody tr:hover { background: var(--chip); }
code { font: 12px ui-monospace, Consolas, monospace; }
.chip { display: inline-block; padding: 1px 8px; border-radius: 10px; background: var(--chip); font-size: 12px;
  white-space: nowrap; margin: 1px 2px 1px 0; }
.holds, .agree { color: var(--ok); } .shows, .omits, .disagree { color: var(--bad); }
.agree-fails, .unseen, .unstable, .camera { color: var(--warn); } .structural { color: var(--muted); } .cannot-tell, .split, .none, .register-split, .measured-only, .one-model { color: var(--muted); } .both-models { color: var(--ok); }
#overlay { position: fixed; inset: 0; background: rgb(0 0 0 / .55); display: none; z-index: 10; }
#overlay.open { display: flex; }
#panel { margin: auto; width: min(1500px, 96vw); height: min(860px, 92vh); background: var(--bg); border-radius: 10px;
  display: grid; grid-template-columns: minmax(0, 1fr) 380px; overflow: hidden; border: 1px solid var(--line); }
#live { position: relative; background: #000; }
#live iframe { border: 0; width: 100%; height: 100%; }
#live .hint { position: absolute; left: 10px; bottom: 10px; color: #fff; background: rgb(0 0 0 / .5); padding: 4px 8px;
  border-radius: 6px; font-size: 12px; }
#side { overflow: auto; padding: 14px 16px; border-left: 1px solid var(--line); }
#panel.details-only { display: block; width: min(760px, 96vw); height: auto; }
#panel.details-only #side { box-sizing: border-box; max-height: 92vh; border: 0; }
#side h2 { font-size: 15px; margin: 0 0 8px; }
#side h3 { font-size: 13px; margin: 14px 0 4px; color: var(--muted); }
#side .seat { margin: 6px 0; } .muted { color: var(--muted); } #side .reason { color: var(--fg); }
.seat-match { color: var(--ok); } .seat-clash { color: var(--bad); font-weight: 600; } .seat-neutral { color: var(--muted); }
.supported-pass { color: var(--ok); } .supported-failure { color: var(--bad); } .unresolved { color: var(--muted); }
.both-pass { color: var(--ok); } .both-fail { color: var(--bad); } .different { color: var(--warn); }
.abstains { color: var(--muted); } .small { font-size: 12px; }
.then { color: var(--muted); background: none; border: 1px dashed var(--line); } .changed { color: var(--warn); }
.views button { font: inherit; margin: 2px 4px 2px 0; padding: 3px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--chip); color: var(--fg); cursor: pointer; }
.views button.on { border-color: var(--info); color: var(--info); }
#close { float: right; font-size: 18px; background: none; border: 0; color: var(--fg); cursor: pointer; }
a { color: var(--info); }
"""

SCRIPT = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const C = D.codes;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const controls = document.querySelector(".controls");
const updateControlsHeight = () => document.documentElement.style.setProperty("--controls-height", `${controls.getBoundingClientRect().height}px`);
updateControlsHeight();
new ResizeObserver(updateControlsHeight).observe(controls);
const chip = (cls, label) => `<span class="chip ${esc(cls || "none")}">${esc(label)}</span>`;
const seatNames = D.seats.map((s) => s.seat);
const who = (n) => D.reviewer_names[n] || n;
const reader = (by) => D.readers[by] || by;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const both = D.required.map(who).join(" and ");
const clock = (h) => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const day = (t) => new Date(t).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const why = (code) => D.reasons[code] || "";
const resultLabel = (x) => D.labels[x.display_result];
const resultChip = (x) => chip(x.display_result, resultLabel(x));
const thenChip = (l) => `<span class="chip then">${esc(D.last_labels[l.outcome])}</span>`;
const judgedOn = (l) => `Judged on flyover version ${l.page_hash}, in results assembled on ${day(l.assembled)}.`;
const isCurrent = (x, n) => Boolean(x.seats[n] && x.displayed_seats[n]?.current);
const REMEASURE = "The scene or the measuring code changed after it was measured, so it needs measuring again.";
const NOT_CHECKED = [C.missing, C.legacy, C.stale, C.no_usable_stills, C.error];
function summary(x) {
  const r = x.assessment.reason, out = resultLabel(x).toLowerCase();
  if (x.method === "none") {
    if (x.assessment.measurement?.reason === C.stale) return "Not checked against the current scene. " + REMEASURE;
    const noStills = Object.values(x.displayed_seats).some((s) => s.reason === C.no_usable_stills);
    return "Not checked against the current scene. "
      + why(NOT_CHECKED.includes(r) ? r : noStills ? C.no_usable_stills : C.missing);
  }
  if (x.display_result === "unresolved") {
    return x.coverage_review ? "The AI reviewers looked, and a follow-up check found the pictures can't settle this." : why(r);
  }
  if (x.method === "measurement") return `Measured in the 3D scene: ${out}.`;
  if (x.method === "images + measurement") return `The pictures and the measurement agree: ${out}.`;
  return `${both} each looked at the pictures at least ${D.min_samples} times and agreed: ${out}.`;
}
function seatChip(x, n) {
  if (!isCurrent(x, n)) return `<span class="chip none" title="No current review">—</span>`;
  const state = x.displayed_seats[n], v = x.seats[n];
  if (state.reason !== C.sufficient) return chip("cannot-tell", D.seat_labels[state.reason]);
  const verdict = state.outcome === "supported-pass" ? "holds" : ["shows", "omits"].includes(v.verdict) ? v.verdict : "shows";
  return chip(verdict, D.verdicts[verdict]);
}
const betterViews = (v) => v.better_views || (v.better_view ? [v.better_view] : []);
function reviewer(x, n) {
  const v = x.seats[n], state = x.displayed_seats[n], seen = v.observations || [];
  const times = state.samples ?? 0;
  return `<div class="seat"><b>${esc(who(n))}</b> ${seatChip(x, n)} <span class="small muted">looked ${times} time${times === 1 ? "" : "s"}`
    + `${x.uses_images && !state.used_for_result ? "; not counted in the result" : ""}</span>`
    + (v.reason ? `<div class="reason">${esc(v.reason)}</div>` : "")
    + (v.missing || []).map((s) => `<div class="small">Couldn't see: ${esc(s)}</div>`).join("")
    + (seen.length ? `<details class="small"><summary>What it saw (${seen.length})</summary>`
      + seen.map((o) => `<div><code>${esc(o.image)}</code>: ${esc(o.detail)}</div>`).join("") + `</details>` : "")
    + betterViews(v).slice(0, 2).map((b) => `<div class="small muted">A camera that might settle it: ${esc(b)}</div>`).join("")
    + `</div>`;
}
const hasLast = D.rows.some((x) => x.last_judged);
$("thead").innerHTML = "<tr><th>Row</th><th>Requirement</th><th>How checked</th><th>Result</th>"
  + (hasLast ? "<th>Last judged (not current)</th>" : "")
  + seatNames.map((n) => `<th>${esc(who(n))}</th>`).join("") + "</tr>";
function diagnostic(x, choice) {
  if (choice === "unstable") return Object.values(x.displayed_seats).some((s) => s.reason === C.unstable);
  if (choice === "same") return ["both-pass", "both-fail"].includes(x.image_agreement);
  return x.image_agreement === choice;
}
function shown() {
  const a = $("f-agree").value, r = $("f-reg").value, m = $("f-method").value, q = $("f-text").value.toLowerCase();
  const l = $("f-last")?.value;
  return D.rows.filter((x) => (!a || diagnostic(x, a)) && (!r || x.display_result === r) && (!m || x.method === m)
    && (!l || (l === "changed" ? x.last_judged?.changed : x.last_judged?.outcome === l))
    && (!q || (x.id + " " + x.assertion + " " + x.objects.join(" ")).toLowerCase().includes(q)));
}
function draw() {
  const rows = shown();
  $("count").textContent = `${rows.length} of ${D.rows.length} rows`;
  $("tbody").innerHTML = rows.map((x) => `<tr data-id="${esc(x.id)}"><td><code>${esc(x.id)}</code></td>`
    + `<td>${esc(x.assertion)}</td><td>${esc(D.methods[x.method])}</td>`
    + `<td title="${esc(summary(x))}">${resultChip(x)}</td>`
    + (!hasLast ? "" : x.last_judged ? `<td title="${esc(judgedOn(x.last_judged))}">${thenChip(x.last_judged)}${x.last_judged.changed ? `<div class="small changed">${esc(D.changed_label)}</div>` : ""}</td>` : "<td>—</td>")
    + seatNames.map((n) => `<td>${seatChip(x, n)}</td>`).join("") + "</tr>").join("");
}
for (const id of ["f-method", "f-agree", "f-reg", "f-last"]) $(id)?.addEventListener("change", draw);
$("f-text").addEventListener("input", draw);
$("tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr"); if (tr) open(tr.dataset.id); });
let frame = null, current = null, viewWait;
function place(v) {
  clearInterval(viewWait);
  $("newtab").href = D.flyover + v.query;
  const hog = frame && frame.contentWindow && frame.contentWindow.__hog;
  if (hog && hog.ready && hog.view) hog.view(v.eye, v.at, v.hour);
  else if (!frame) {
    frame = document.createElement("iframe");
    frame.title = "The flyover at this row's camera";
    frame.src = D.flyover + v.query + "&hud=0";
    $("live").prepend(frame);
  } else {                                          // still loading: aim it once it is ready
    viewWait = setInterval(() => { const h = frame.contentWindow.__hog; if (h && h.ready) { clearInterval(viewWait); h.view(v.eye, v.at, v.hour); } }, 500);
  }
}
function measured(x) {
  const m = x.measurement;
  if (!m) return "";
  if (x.assessment.measurement.reason === C.stale) return "";
  const p = D.measurements[m.procedure];
  const unit = (k, v) => { const u = p.units?.[k] ?? "m"; return u === "%" ? `${v}%` : `${v} ${u}`; };
  const shown = (k, v) => unit(k, p.units?.[k] ? +Number(v).toFixed(1) : Number(v).toFixed(2));
  const rule = p.conditions.map((c) => {
    const least = "minimum_m" in c || "minimum" in c, slack = c.uncertainty ?? p.uncertainty_m;
    return `<li>${esc(p.values[c.metric])}: ${least ? "at least" : "at most"} ${esc(unit(c.metric, +Number(c.minimum_m ?? c.maximum_m ?? c.minimum ?? c.maximum).toFixed(2)))}${slack ? ` (allowing ${esc(unit(c.metric, slack))} for measuring error)` : ""}${c.accepted ? `. ${esc(c.accepted)}` : ""}</li>`;
  }).join("");
  const some = p.pass_only ? "Missing this" : p.conditions.some((c) => c.pass_only) ? "Missing a part that was only searched for" : "";
  const verdict = rule ? `<p>To pass:</p><ul>${rule}</ul>${some ? `<p>${some} leaves the requirement unsettled rather than failed.</p>` : ""}` : "<p>No pass rule has been set yet, so this only reports what was measured.</p>";
  if (m.inconclusive) return `<h3>What was measured</h3><p><b>${esc(p.title)}.</b> ${esc(p.scope)}</p>`
    + `<p>The measurement could not finish: ${esc(m.inconclusive)}. It settles nothing.</p>`;
  return `<h3>What was measured</h3><p><b>${esc(p.title)}.</b> ${esc(p.scope)}</p><ul>`
    + Object.entries(m.observed).map(([k, v]) => `<li>${esc(p.values[k] || k)}: <b>${esc(shown(k, v))}</b></li>`).join("")
    + `</ul>${verdict}<p>${esc(p.limitations)}</p>`
    + `<p class="small muted">Measured ${esc(day(m.executed))}. This page checks that neither the scene nor the measuring code has changed since.</p>`;
}
function code(x, reviewed) {
  const at = (file, fn) => `<code>tools/${file}.py</code> <code>${fn}()</code>`;
  const lines = [];
  if (reviewed) {
    lines.push(`${at("canon_views", "judge_rows")} sends the saved pictures to the AI reviewers.`,
      `${at("canon_evidence", "assess_images")} decides whether their answers count.`);
  }
  if (x.image_review && x.assessment.image_review_current) {
    lines.push(`<code>build/canon/image_reviews.json</code> holds the follow-up picture check, applied by ${at("canon_evidence", "assess_images")}.`);
  }
  if (x.measurement) {
    lines.push(`${at("canon_measurements", "measure")} runs <code>${esc(x.measurement.procedure)}</code> on the 3D scene.`,
      `${at("canon_evidence", "measurement_state")} checks it is up to date and applies the pass rule.`);
  }
  if (x.last_judged) lines.push(`${at("scorecard", "last_judged")} takes the last judged result from <code>canon_scorecard.json</code>.`);
  lines.push(`${at("canon_evidence", "assess")} turns the evidence into the result. Opening this page reruns nothing.`);
  return `<details><summary>How this was checked (code)</summary><ul class="small">`
    + lines.map((l) => `<li>${l}</li>`).join("") + `</ul></details>`;
}
function lastJudged(x) {
  const l = x.last_judged;
  if (!l) return "";
  return `<h3>Last judged result (not current)</h3>${thenChip(l)} <span class="muted">${esc(D.methods[l.route])}</span>`
    + `<p class="reason">${esc(judgedOn(l))} The dates of the individual judgments weren't kept.</p><p>At the time: ${esc(why(l.reason))}</p>`
    + (l.changed ? "<p class='changed'>The requirement's wording, or a ruling on how to read it, has changed since, so this result answered an earlier version of the question.</p>" : "");
}
function open(id) {
  const x = D.rows.find((r) => r.id === id);
  current = x;
  const showCamera = x.uses_images && x.views.length > 0;
  const reviewers = seatNames.filter((n) => isCurrent(x, n)).map((n) => reviewer(x, n)).join("");
  const inspection = x.image_review && x.assessment.image_review_current
    ? `<p><b>Follow-up picture check (${esc(x.image_review.by)}):</b> ${esc(x.image_review.reason)}</p>` : "";
  const alts = x.alternatives.map((a) => `<li>${esc(a.reading)} <span class="chip">${esc(cap(reader(a.by)))}${a.followed === true ? ", used here" : a.followed === false ? ", not used" : ""}</span></li>`).join("");
  $("side-body").innerHTML = `<h2>${esc(x.assertion)}</h2><div class="small muted"><code>${esc(x.id)}</code></div>`
    + (x.reading_text ? `<p>How it's read: ${esc(x.reading_text)}</p>` : "")
    + `<h3>Current result</h3>${resultChip(x)} <span class="muted">${esc(D.methods[x.method])}</span><p class="reason">${esc(summary(x))}</p>`
    + inspection
    + lastJudged(x)
    + x.errors.map((e) => `<p class="shows">The AI check failed to run${e.seat ? ` for ${esc(who(e.seat))}` : ""}${e.detail ? ": " + esc(e.detail) : "."}</p>`).join("")
    + measured(x)
    + (x.uses_images ? `<h3>What the AI reviewers said</h3>${reviewers}`
      : reviewers ? `<details><summary>What the AI reviewers said (not used for this result)</summary>${reviewers}</details>` : "")
    + (showCamera ? `<h3>Pictures</h3><div class="views">` + x.views.map((v, k) => `<button data-k="${k}">${esc(v.role.replace(/^suggested-/, "").replace(/-/g, " "))} · ${clock(v.hour)}${v.blocked ? " · blocked" : ""}</button>`).join("")
      + `</div><p id="look"></p>` : x.uses_images ? "<p>No camera is saved for this row.</p>" : "")
    + `<h3>${esc(D.register_heading)}</h3>${chip(x.register, D.verdicts[x.register] || x.register)}`
    + ` <span class="muted">${x.reading === "user" ? "(the site owner ruled on how to read this, perhaps after this verdict)"
      : "following " + (x.reading === "book" ? "the books' own words" : "the reading by " + esc(reader(x.reading)))}</span>`
    + `<p class="small muted">Checked by hand by the authors when the list was made. Shown for comparison; not part of the result above.</p>`
    + (alts ? `<h3>Other ways to read the passage</h3><ul>${alts}</ul>` : "")
    + `<h3>Book passages</h3>` + x.cites.map((c) => c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.cite)}</a>` : esc(c.cite)).join(", ")
    + `<h3>Objects in the scene</h3>` + x.objects.map((o) => `<code>${esc(o)}</code>`).join(" ")
    + code(x, Boolean(reviewers));
  $("panel").classList.toggle("details-only", !showCamera);
  $("live").hidden = !showCamera;
  $("overlay").classList.add("open");
  $("side").scrollTop = 0;
  if (showCamera) pick(0);
  else {
    clearInterval(viewWait);
    frame?.remove();
    frame = null;
    $("newtab").removeAttribute("href");
  }
}
function pick(k) {
  const v = current.views[k];
  for (const b of document.querySelectorAll(".views button")) b.classList.toggle("on", +b.dataset.k === k);
  $("look").textContent = "Look for: " + v.look_for;
  place(v);
}
$("side-body").addEventListener("click", (e) => { const b = e.target.closest(".views button"); if (b) pick(+b.dataset.k); });
$("close").addEventListener("click", () => $("overlay").classList.remove("open"));
$("overlay").addEventListener("click", (e) => { if (e.target.id === "overlay") $("overlay").classList.remove("open"); });
addEventListener("keydown", (e) => { if (e.key === "Escape") $("overlay").classList.remove("open"); });
draw();
"""


CATEGORIES = (
    ("same", "AI reviewers agree", "every AI reviewer's current answer is the same pass or the same fail."),
    ("different", "AI reviewers disagree", "the AI reviewers' current answers differ."),
    ("abstains", IMAGE_LABELS[ABSTAINS], "at least one AI reviewer has no settled answer on the current pictures."),
    ("unstable", "An AI reviewer changes its answer", "an AI reviewer gave different answers on different looks."),
)


def last_judged_html(results):
    """The summary and the filter of the results that are no longer current, apart from the current totals; empty when
    every row has a current result."""
    if not results:
        return "", ""
    e = html.escape
    counts = Counter(r["outcome"] for r in results)
    changed = sum(r["changed"] for r in results)
    versions = "; ".join(f"on flyover version <code>{e(page)}</code>, in results assembled on {long_date(day)}"
                         for page, day in sorted({(r["page_hash"], r["assembled"]) for r in results}, key=lambda v: v[::-1]))
    chips = "".join(f'<span class="chip then">{e(label)}: {counts[k]}</span>' for k, label in LAST_LABELS.items())
    options = "".join(f'<option value="{e(k)}">{e(label)} ({counts[k]})</option>' for k, label in LAST_LABELS.items())
    return (f"""<h2>Last judged results (not current)</h2>
<div class="summary" id="last-judged-summary">{chips}<span class="chip then changed">{e(CHANGED_LABEL)}: {changed}</span></div>
<p>How the {len(results)} requirements with no current result came out the last time they were judged, {versions}. The dates of the individual judgments weren't kept. The flyover may have changed since, so these are not counted above.</p>""",
            f'<label>Last judged <select id="f-last"><option value="">All</option>{options}'
            f'<option value="changed">{e(CHANGED_LABEL)} ({changed})</option></select></label>')


def render(canon, card, page_tag, flyover="index.html"):
    rows = rows_data(canon, card, page_tag)
    seats = (card or {}).get("seats", [])
    counts = Counter(r["display_result"] for r in rows)
    image_counts = Counter(r["image_agreement"] for r in rows)
    method_counts = Counter(r["method"] for r in rows)
    e = html.escape
    stale = card and card.get("page_hash") != page_tag
    shot, verified = (card or {}).get("page_hash", "-"), canon.get("page_tag", "-")
    versions = (f"Pictures taken of flyover version <code>{e(shot)}</code>; this flyover is <code>{e(page_tag)}</code>. "
                f"The authors' verdicts were checked on <code>{e(verified)}</code>.") if card else ""
    measurements = {k: {**policy, **MEASUREMENT_TEXT.get(k, {})} for k, policy in E.MEASUREMENTS.items()}
    data = {"rows": rows, "seats": seats, "flyover": flyover, "labels": RESULT_LABELS, "methods": METHOD_LABELS,
            "reasons": REASON_TEXT, "verdicts": VERDICT_LABELS, "seat_labels": SEAT_LABELS,
            "reviewer_names": REVIEWER_NAMES, "readers": READERS, "required": list(E.MODELS), "register_heading": REGISTER_HEADING,
            "min_samples": E.MIN_SAMPLES, "measurements": measurements, "last_labels": LAST_LABELS, "changed_label": CHANGED_LABEL,
            "codes": {"missing": E.MISSING, "legacy": E.LEGACY, "stale": E.STALE, "no_usable_stills": E.NO_USABLE_STILLS,
                      "error": E.ERROR, "sufficient": E.SUFFICIENT, "unstable": E.UNSTABLE}}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    summary = "".join(f'<span class="chip {k}">{e(label)}: {counts[k]}</span>' for k, label in RESULT_LABELS.items())
    image_summary = "".join(f'<span class="chip {k}">{e(label)}: {image_counts[k]}</span>'
                            for k, label in IMAGE_LABELS.items())
    method_options = "".join(f'<option value="{e(k)}">{e(label)} ({method_counts[k]})</option>'
                             for k, label in METHOD_LABELS.items() if method_counts[k])
    last_section, last_filter = last_judged_html([r["last_judged"] for r in rows if r["last_judged"]])
    cameras = sum(bool(r["views"]) for r in rows)
    legend = "".join(f"<li><b>{e(t)}</b>: {e(d)}</li>" for _, t, d in CATEGORIES)
    models = ", ".join(f"{e(REVIEWER_NAMES.get(s['seat'], s['seat']))} (<code>{e(s['model'])}</code>)"
                       for s in seats) or "none yet"
    banner = ""
    if not card:
        banner = '<div class="banner">No AI picture reviews yet: canon_scorecard.json is missing.</div>'
    elif stale:
        banner = (f'<div class="banner">The pictures were taken of an older version of the flyover '
                  f'(<code>{e(card["page_hash"])}</code>; this one is <code>{e(page_tag)}</code>), so picture-based '
                  f'results need checking again.</div>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Book requirements scorecard: Hogwarts flyover</title><style>{STYLE}</style></head>
<body>
<header>
<h1>Book requirements scorecard</h1>
<p>Each row is something the books say about Hogwarts and its grounds, checked against the 3D flyover. AI reviewers look at pictures taken in the flyover; where pictures can't settle it, the 3D scene is measured directly. Only checks against the current scene count as results. Click a row to see why it got its result.</p>
{banner}
<h2>Current results</h2>
<div class="summary" id="verification-summary">{summary}</div>
<p><b>Not settled</b> means the current evidence can't decide it yet, or it hasn't been checked against the current scene.</p>
<div class="summary" id="image-summary"><b>AI reviewers on the current pictures:</b> {image_summary}</div>
<p>A pass or fail from pictures needs each AI reviewer to look at least {E.MIN_SAMPLES} times and give the same answer every time.</p>
{last_section}
<details><summary>Versions and filter help</summary><p>{cameras} of {len(rows)} rows have saved cameras. AI reviewers: {models}. {versions}</p><ul>{legend}</ul></details>
</header>
<div class="controls">
<label>How checked <select id="f-method"><option value="">All</option>{method_options}</select></label>
<label>Result <select id="f-reg"><option value="">All</option>{"".join(f'<option value="{v}">{e(t)}</option>' for v, t in RESULT_LABELS.items())}</select></label>
{last_filter}
<label>AI reviewers <select id="f-agree"><option value="">All</option>{"".join(f'<option value="{v}">{e(t)}</option>' for v, t, _ in CATEGORIES)}</select></label>
<label>Search <input id="f-text" type="search" placeholder="row, requirement or object"></label>
<span id="count"></span>
</div>
<table><thead id="thead"></thead><tbody id="tbody"></tbody></table>
<div id="overlay" role="dialog" aria-modal="true" aria-label="Row detail"><div id="panel">
<div id="live"><span class="hint">Live flyover: drag to look, F for free flight. <a id="newtab" target="_blank" rel="noopener" style="color:#fff">Open this camera in a new tab</a></span></div>
<div id="side"><button id="close" aria-label="Close">×</button><div id="side-body"></div></div>
</div></div>
<script type="application/json" id="data">{blob}</script>
<script>{SCRIPT}</script>
</body></html>
"""


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "_site" / "scorecard.html")
    p.add_argument("--flyover", default="index.html")
    p.add_argument("--canon", type=Path, default=CANON)
    p.add_argument("--scorecard", type=Path, default=SCORECARD)
    p.add_argument("--page", type=Path, default=PAGE)
    args = p.parse_args(argv)
    canon = json.loads(args.canon.read_text(encoding="utf-8"))
    card = json.loads(args.scorecard.read_text(encoding="utf-8")) if args.scorecard.exists() else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(canon, card, page_hash(args.page), args.flyover), encoding="utf-8")
    print(f"wrote {args.out} ({len(canon['rows'])} rows)")
    if card and (due := measurements_due(canon, card, page_hash(args.page))):       # an annotation on the Pages run
        print(f"::warning title=Scorecard measurements out of date::{due_message(due)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
