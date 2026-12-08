"""Current evidence for every requirement in canon.json, with historical findings in row details and live cameras.

    python3 -X utf8 -m tools.scorecard [--out _site/scorecard.html] [--flyover index.html]

Standard library only, so the Pages workflow runs it without the build's environment. The page holds the register's
own words (its assertions and readings, which canon.py's no-text scan has passed), the judges' reasons (scanned
by canon_views.assemble), the closing citations and links to White Hound's pages, and no book text. For image-based
results the overlay loads the flyover (`--flyover`, beside the scorecard) and moves its camera with __hog.view; its link opens
the same camera in a new tab (?eye=E,H,N&at=E,H,N&tod=H). A banner shows when the scorecard's shots were taken on a page
other than the one beside it.
"""
import argparse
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
PAGE = ROOT / "hogwarts-flyover.html"
NOT_RECHECKED = "not-rechecked"
RESULT_LABELS = {**E.LABELS, NOT_RECHECKED: "Not rechecked"}
BOTH_PASS, BOTH_FAIL, DIFFERENT, ABSTAINS = "both-pass", "both-fail", "different", "abstains"
IMAGE_LABELS = {BOTH_PASS: "All pass", BOTH_FAIL: "All report failure",
                DIFFERENT: "Disagree", ABSTAINS: "At least one cannot tell or did not review"}
NO_METHOD = "none"
HISTORICAL_IMAGES = "earlier-images"
METHOD_LABELS = {"images": "Image review", "measurement": "Measurement",
                 "images + measurement": "Images + measurement", HISTORICAL_IMAGES: "Earlier image review",
                 NO_METHOD: "Not evaluated"}
MEASUREMENT_CODE = {
    E.HUT_MEASUREMENT: "Uses the decoded hut walls and the foot of the front door to measure ridge and eaves height.",
    E.RISE_MEASUREMENT: "Samples the blended ground from the gates to the hut front and compares the two endpoint heights.",
}


def page_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def camera_query(view):
    f = lambda v: ",".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in v)
    return f"?pause=1&eye={f(view['eye'])}&at={f(view['at'])}&tod={view['hour']:g}"


def image_agreement(seats, seat_names):
    if not seat_names:
        return ABSTAINS
    reviewers = [seats.get(name, {}) for name in seat_names]
    votes = [reviewer.get("verdict") for reviewer in reviewers]
    if any(reviewer.get("code") == E.NO_USABLE_STILLS for reviewer in reviewers):
        return ABSTAINS
    if any(v not in ("holds", "shows", "omits") for v in votes):
        return ABSTAINS
    if all(v == "holds" for v in votes):
        return BOTH_PASS
    return DIFFERENT if "holds" in votes else BOTH_FAIL


def rows_data(canon, card, page_tag=None):
    """The rows the page shows, in the register's order."""
    E.validate_version(card)
    scored = card.get("rows", {}) if card else {}
    inputs = E.measurement_inputs(ROOT) if any(s.get("measurement") for s in scored.values()) else None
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
        assessment = E.assess(r, seats, page_tag or (card or {}).get("page_hash"),
                              s.get("measurement"), inputs, s.get("image_review"))
        configured_seats = [seat for seat in (card or {}).get("seats", [])
                            if seat.get("seat") and seat.get("model")]
        seat_models = ({seat["seat"]: seat["model"] for seat in configured_seats}
                       or E.MODELS)
        if (E.has_required_model_error(s.get("errors", []), seat_models)
                and assessment["outcome"] == E.UNRESOLVED):
            assessment["reason"] = E.ERROR
        state_reasons = [state["reason"] for state in assessment["seats"].values()]
        not_rechecked = (assessment["outcome"] == E.UNRESOLVED
                         and assessment["reason"] == E.LEGACY
                         and bool(state_reasons)
                         and all(reason == E.LEGACY for reason in state_reasons)
                         and (not page_tag or card.get("page_hash") == page_tag))
        current_page = page_tag or (card or {}).get("page_hash")
        displayed_states = {
            name: E.seat_state(r, seats.get(name), current_page, model)
            for name, model in seat_models.items()
        }
        current_image_reasons = (E.TOO_FEW, E.INCOMPLETE, E.UNSTABLE, E.SUFFICIENT)
        has_current_images = any(state["reason"] in current_image_reasons
                                 for state in assessment["seats"].values()) or any(
                                     state["reason"] in current_image_reasons
                                     for state in displayed_states.values())
        uses_images = (assessment["route"] in ("images", "images + measurement")
                       and has_current_images and not not_rechecked)
        for name, model in seat_models.items():
            displayed_states[name]["used_for_result"] = (
                E.is_required_seat(name, model) and uses_images
                and displayed_states[name]["reason"] in current_image_reasons
            )
        has_historical_review = any(
            state["reason"] in (E.LEGACY, E.STALE)
            and not E.is_no_usable_stills(seats.get(name, {}))
            for name, state in {**assessment["seats"], **displayed_states}.items()
        )
        has_model_review = any(
            (verdict.get("evaluation") or "verdict" in verdict)
            and not E.is_no_usable_stills(verdict)
            for verdict in seats.values()
        )
        historical_images = (assessment["route"] == "images" and bool(seats) and not uses_images
                             and has_historical_review)
        method = (HISTORICAL_IMAGES if not_rechecked or historical_images else
                  NO_METHOD if assessment["route"] == "images" and not uses_images and not has_model_review else
                  assessment["route"] if seats or s.get("measurement") or s.get("errors") else NO_METHOD)
        configured_seats = [seat.get("seat") for seat in configured_seats]
        out.append({
            "id": r["id"], "assertion": r["assertion"], "reading": r["reading"]["by"],
            "reading_text": r["reading"].get("text"),
            "alternatives": [{"by": a.get("by"), "reading": a.get("reading"), "followed": a.get("followed")}
                             for a in r["alternatives"]],
            "objects": r["object"].get("inventory", []), "register": register,
            "status": r["status"], "cites": s.get("cites") or [{"cite": q["cite"]} for q in r["quote"]],
            "views": [dict(v, query=camera_query(v)) for v in s.get("views", [])],
            "seats": seats, "council": s.get("council"), "agreement": s.get("agreement"),
            "unstable": s.get("unstable", False), "fix": s.get("fix"), "seats_told": s.get("seats_told"),
            "trustworthy": s.get("trustworthy", False),
            "assessment": assessment, "measurement": s.get("measurement"), "image_review": s.get("image_review"),
            "displayed_seats": displayed_states,
            "method": method, "uses_images": uses_images,
            "display_result": NOT_RECHECKED if not_rechecked else assessment["outcome"],
            "image_agreement": image_agreement(seats, configured_seats),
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
.abstains { color: var(--muted); } .not-rechecked { color: var(--info); } .no-usable-stills { color: var(--muted); }
.earlier { opacity: .7; } .small { font-size: 12px; }
.views button { font: inherit; margin: 2px 4px 2px 0; padding: 3px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--chip); color: var(--fg); cursor: pointer; }
.views button.on { border-color: var(--info); color: var(--info); }
#close { float: right; font-size: 18px; background: none; border: 0; color: var(--fg); cursor: pointer; }
a { color: var(--info); }
"""

SCRIPT = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const controls = document.querySelector(".controls");
const updateControlsHeight = () => document.documentElement.style.setProperty("--controls-height", `${controls.getBoundingClientRect().height}px`);
updateControlsHeight();
new ResizeObserver(updateControlsHeight).observe(controls);
const chip = (v, label) => `<span class="chip ${esc(v || "none")}">${esc(label ?? v ?? "not judged")}</span>`;
const seatNames = D.seats.map((s) => s.seat);
const clock = (h) => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const reason = (code) => D.reasons[code] || code || "Evidence has not been evaluated.";
const reviewerReason = (code) => code === D.sufficient
  ? "This reviewer reports sufficient current evidence."
  : reason(code);
const resultChip = (x) => chip(x.display_result, D.labels[x.display_result]);
const resultReason = (x) => x.display_result === "not-rechecked"
  ? "Earlier image judgments and cameras are retained; the newer coverage check has not been run on this row."
  : reason(x.assessment.reason);
function methodReason(x) {
  if (x.method === "none") return x.assessment.reason === D.no_usable_stills
    ? reason(x.assessment.reason) : "No image review or measurement is on file. A camera position alone is not an evaluation.";
  if (x.method === D.historical_images) {
    return "Earlier image judgments and cameras are retained, but the saved evidence does not qualify as current for this row.";
  }
  if (x.method === "measurement") {
    const noReviews = Object.values(x.seats).length
      && Object.values(x.seats).every((v) => v.code === D.no_usable_stills);
    const why = Object.keys(x.seats).length && !noReviews
      ? "The image reviews did not settle this requirement." : "No usable image review is on file.";
    return why + " " + resultReason(x);
  }
  if (x.method === "images + measurement") {
    return x.assessment.outcome === "unresolved"
      ? "The image reviews and the measurement were considered together. " + resultReason(x)
      : "The image reviews and the measurement support the same result.";
  }
  return resultReason(x);
}
const betterViews = (v) => v.better_views || (v.better_view ? [v.better_view] : []);
$("thead").innerHTML = "<tr><th>Row</th><th>Assertion</th><th>Evaluation method</th><th>Verification</th>"
  + seatNames.map((n) => `<th>${esc(n)}</th>`).join("") + "</tr>";
const verdictLabel = (v) => ({holds: "Pass", shows: "Contradiction", omits: "Omission", "cannot-tell": "Cannot tell"})[v] || v;
function seatChip(x, n) {
  const v = x.seats[n];
  if (!v) return chip(null, "-");
  const state = x.displayed_seats[n], earlier = !state || ["legacy-evidence", "stale-evidence"].includes(state.reason);
  const outdated = D.scene_changed || state?.reason === "stale-evidence";
  const wavers = v.runs && new Set(v.runs).size > 1;
  const noReview = v.code === D.no_usable_stills;
  const title = reviewerReason(noReview ? D.no_usable_stills : state?.reason) + (v.runs ? " Runs: " + v.runs.join(", ") : "");
  const label = noReview ? "Not reviewed" : verdictLabel(v.verdict);
  return `<span class="chip ${noReview ? "no-usable-stills" : esc(v.verdict)}${outdated ? " earlier" : ""}" title="${esc(title)}">${esc(label)}${wavers ? " ~" : ""}${outdated ? " · out of date" : earlier ? " · earlier" : ""}</span>`;
}
function diagnostic(x, choice) {
  const states = Object.values(x.displayed_seats);
  if (choice === "unstable") return x.unstable;
  if (choice === "stale" && D.scene_changed) return true;
  if (choice === "legacy" || choice === "stale") return states.some((s) => s.reason === choice + "-evidence");
  if (choice === "same") return ["both-pass", "both-fail"].includes(x.image_agreement);
  return x.image_agreement === choice;
}
function shown() {
  const a = $("f-agree").value, r = $("f-reg").value, m = $("f-method").value, q = $("f-text").value.toLowerCase();
  return D.rows.filter((x) => (!a || diagnostic(x, a)) && (!r || x.display_result === r) && (!m || x.method === m)
    && (!q || (x.id + " " + x.assertion + " " + x.objects.join(" ")).toLowerCase().includes(q)));
}
function draw() {
  const rows = shown();
  $("count").textContent = `${rows.length} of ${D.rows.length} rows`;
  $("tbody").innerHTML = rows.map((x) => `<tr data-id="${esc(x.id)}"><td><code>${esc(x.id)}</code></td>`
    + `<td>${esc(x.assertion)}</td><td>${esc(D.methods[x.method])}</td>`
    + `<td title="${esc(resultReason(x))}">${resultChip(x)}</td>`
    + seatNames.map((n) => `<td>${seatChip(x, n)}</td>`).join("") + "</tr>").join("");
}
for (const id of ["f-method", "f-agree", "f-reg"]) $(id).addEventListener("change", draw);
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
function open(id) {
  const x = D.rows.find((r) => r.id === id);
  current = x;
  const m = x.measurement, policy = m && D.measurements[m.procedure];
  const showCamera = x.uses_images && x.views.length > 0;
  if (!showCamera) {
    clearInterval(viewWait);
    if (frame) { frame.remove(); frame = null; }
  }
  const code = (x.uses_images
    ? `<p>For current image reviews, <code>tools/canon_views.py: judge_rows()</code> sends saved camera stills to the models. `
      + `<code>tools/canon_evidence.py: assess_images()</code> checks whether stored observations qualify as evidence. `
      + `Only the required Opus/Astra seats contribute to the result; other configured seats remain visible for inspection. `
      + `Opening this page does not rerun the models.</p>`
    : x.method === "earlier-images"
      ? `<p>Earlier saved verdicts came from <code>tools/canon_views.py: judge_rows()</code>. `
        + `<code>tools/canon_evidence.py: seat_state()</code> checks their requirement, request, scene version and coverage; `
        + `they do not qualify as current image evidence. Opening this page does not rerun the models.</p>` : "")
    + (m && x.method !== "images" ? `<p><code>tools/canon_measurements.py: measure()</code> runs `
      + `<code>${esc(m.procedure)}</code> on the scene geometry. ${esc(D.measurement_code[m.procedure])} `
      + `<code>tools/canon_evidence.py: measurement_state()</code> checks that the inputs still match and applies `
      + `the threshold, uncertainty and coverage rules to the saved values.</p>` : "")
    + (x.method === "images + measurement" ? `<p><code>tools/canon_evidence.py: assess()</code> combines the two `
      + `checks and leaves conflicting evidence unresolved.</p>` : "");
  const measurement = !m ? "" : `<h3>Measurement</h3><b>${esc(policy.title)}</b>`
    + `<p>${esc(reason(x.assessment.measurement.reason))}</p><p>${esc(policy.scope)}</p>`
    + Object.entries(m.observed).map(([name, value]) => `<div>${esc(policy.values[name] || name)}: <b>${esc(Number(value).toFixed(2))} m</b></div>`).join("")
    + `<p>Required: ${esc(policy.values[policy.metric])} at least ${esc(policy.minimum_m)} m; uncertainty ${esc(policy.uncertainty_m)} m.</p>`
    + `<p>${esc(policy.limitations)}</p><details><summary>Measurement provenance</summary>`
    + `<p>Procedure: <code>${esc(m.procedure)}</code>. Executed: ${esc(m.executed)}. Page: <code>${esc(m.page_hash)}</code>.</p>`
    + Object.entries(m.inputs).map(([name, hash]) => `<div class="small"><code>${esc(name)}</code>: ${esc(hash)}</div>`).join("") + `</details>`;
  const alts = x.alternatives.map((a) => `<li>${esc(a.reading)} <span class="chip">${esc(a.by)}${a.followed === true ? ", followed" : a.followed === false ? ", not followed" : ""}</span></li>`).join("");
  const seats = seatNames.map((n) => x.seats[n] ? `<div class="seat">${seatChip(x, n)} <b>${esc(n)}</b>`
    + `<div class="small muted">${esc(reviewerReason(x.displayed_seats[n]?.reason))}`
    + ` ${x.displayed_seats[n]?.samples ?? 0} independent current samples; ${x.seats[n].runs?.length ?? 1} stored runs.`
    + `${x.displayed_seats[n]?.used_for_result ? "" : " Not used in the required Opus/Astra result."}</div>`
    + (x.seats[n].runs && x.seats[n].runs.length > 1 ? ` <span class="muted">(runs: ${esc(x.seats[n].runs.join(", "))})</span>` : "")
    + `<div class="reason">${esc(x.seats[n].reason)}</div>`
    + (x.seats[n].coverage ? `<div class="small">Reported coverage: ${esc(x.seats[n].coverage)}.</div>` : "")
    + (x.seats[n].missing || []).map((s) => `<div class="small">Missing: ${esc(s)}</div>`).join("")
    + (x.seats[n].observations || []).map((o) => `<div class="small"><code>${esc(o.image)}</code>: ${esc(o.detail)}</div>`).join("")
    + betterViews(x.seats[n]).slice(0, 2).map((b) => `<div class="muted">A camera that might settle it: ${esc(b)}</div>`).join("")
    + `</div>` : "").join("");
  const savedCameras = !x.uses_images && x.views.length
    ? `<details><summary>Saved camera positions (not used for this result)</summary><ul>` + x.views.map((v) =>
      `<li><a href="${esc(D.flyover + v.query)}" target="_blank" rel="noopener">${esc(v.role)} · ${clock(v.hour)}</a>`
      + (v.look_for ? ` — ${esc(v.look_for)}` : "") + `</li>`).join("") + `</ul></details>` : "";
  const imageHistory = (x.image_review ? `<p><b>${x.assessment.image_review_current ? "Image coverage inspection" : "Earlier image inspection"} (${esc(x.image_review.by)}):</b> ${esc(x.image_review.reason)}</p>` : "") + seats;
  const noImageCalls = Object.values(x.seats).length
    && Object.values(x.seats).every((v) => v.code === D.no_usable_stills);
  const historySummary = noImageCalls ? "Image reviewer status" : "Image reviews (not used for this result)";
  $("side-body").innerHTML = `<h2><code>${esc(x.id)}</code></h2><div>${esc(x.assertion)}</div>`
    + (x.reading_text ? `<p>Accepted interpretation: ${esc(x.reading_text)}</p>` : "")
    + `<h3>Verification</h3>${resultChip(x)}`
    + `<p><b>Evaluation method:</b> ${esc(D.methods[x.method])}</p><p>${esc(methodReason(x))}</p>`
    + x.errors.map((e) => `<p class="shows">Execution error: ${esc(e.seat || "")} ${esc(e.detail)}</p>`).join("")
    + measurement
    + (code ? `<h3>Verification code</h3>${code}` : "")
    + `<h3>Historical conclusion</h3>${chip(x.register, x.register === "split" ? "undecided" : verdictLabel(x.register))}`
    + ` <span class="muted">following the ${x.reading === "book" ? "books' own words" : esc(x.reading) + "'s reading"}</span>`
    + `<p class="small">An earlier reconciled review, not an automatic measurement or another independent image vote.</p>`
    + (x.uses_images ? `<h3>Image reviewers</h3>${imageHistory || "<p>Not judged.</p>"}` : imageHistory
      ? `<details><summary>${historySummary}</summary>${imageHistory}</details>` : "")
    + savedCameras
    + (alts ? `<h3>Other readings of the passage</h3><ul>${alts}</ul>` : "")
    + `<h3>Book passages</h3>` + x.cites.map((c) => c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.cite)}</a>` : esc(c.cite)).join(", ")
    + `<h3>Scene objects</h3>` + x.objects.map((o) => `<code>${esc(o)}</code>`).join(" ")
    + (showCamera ? `<h3>Cameras</h3><div class="views">` + x.views.map((v, k) => `<button data-k="${k}">${esc(v.role.replace(/^suggested-/, "").replace(/-/g, " "))} · ${clock(v.hour)}${v.blocked ? " · blocked" : ""}</button>`).join("")
      + `</div><p id="look"></p>` : x.uses_images ? "<p>No camera is available for this review.</p>" : "");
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
    ("same", "Configured reviewers agree on pass/fail", "all configured reviewers' stored verdicts say pass, or all say failure; this includes earlier judgments."),
    ("different", "Configured reviewers disagree", "configured reviewers have different pass/fail verdicts."),
    ("abstains", "At least one cannot tell or did not review", "at least one configured reviewer has no committed verdict; this is not confirmation."),
    ("unstable", "A model's runs differ", "at least one model changed its answer across stored runs (~ in the table)."),
    ("legacy", "Earlier protocol", "earlier image judgments and cameras are retained; explicit coverage has not been rechecked."),
    ("stale", "Evidence no longer current", "a requirement, scene or exact request no longer matches."),
)
def render(canon, card, page_tag, flyover="index.html"):
    rows = rows_data(canon, card, page_tag)
    seats = (card or {}).get("seats", [])
    counts = Counter(r["display_result"] for r in rows)
    image_counts = Counter(r["image_agreement"] for r in rows)
    method_counts = Counter(r["method"] for r in rows)
    e = html.escape
    stale = card and card.get("page_hash") != page_tag
    shot, verified = (card or {}).get("page_hash", "-"), canon.get("page_tag", "-")
    versions = (f"Historical audit: <code>{e(verified)}</code>. Image set: <code>{e(shot)}</code>. "
                f"Current flyover: <code>{e(page_tag)}</code>.") if card else ""
    data = {"rows": rows, "seats": seats, "flyover": flyover, "labels": RESULT_LABELS, "methods": METHOD_LABELS, "reasons": E.REASONS,
            "image_labels": IMAGE_LABELS, "scene_changed": bool(stale), "measurements": E.MEASUREMENTS,
            "no_usable_stills": E.NO_USABLE_STILLS, "historical_images": HISTORICAL_IMAGES,
            "sufficient": E.SUFFICIENT,
            "measurement_code": MEASUREMENT_CODE}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    e = html.escape
    summary = "".join(f'<span class="chip {k}">{e(label)}: {counts[k]}</span>' for k, label in RESULT_LABELS.items())
    image_summary = "".join(f'<span class="chip {k}">{e(label)}: {image_counts[k]}</span>'
                            for k, label in IMAGE_LABELS.items())
    method_options = "".join(f'<option value="{e(k)}">{e(label)} ({method_counts[k]})</option>'
                             for k, label in METHOD_LABELS.items() if method_counts[k])
    cameras = sum(bool(r["views"]) for r in rows)
    legend = "".join(f"<li><b>{e(t)}</b>: {e(d)}</li>" for _, t, d in CATEGORIES)
    models = ", ".join(f"{e(s['seat'])} ({e(s['model'])})" for s in seats) or "none yet"
    banner = ""
    if not card:
        banner = '<div class="banner">No image evaluations yet: canon_scorecard.json is missing.</div>'
    elif stale:
        banner = (f'<div class="banner">The images show page <code>{e(card["page_hash"])}</code>; the flyover beside '
                  f'this page is <code>{e(page_tag)}</code>. Cameras and verdicts may be out of date.</div>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Book requirements scorecard: Hogwarts flyover</title><style>{STYLE}</style></head>
<body>
<header>
<h1>Book requirements scorecard</h1>
<p>Each book requirement gets one verification result. We start with camera images. When images alone cannot
answer the question, a measurement can settle it or show what is still unknown. If supported findings conflict, the
result stays unresolved. The <b>Evaluation method</b> column shows which evidence the result uses.</p>
{banner}
<h2>Verification results</h2>
<div class="summary" id="verification-summary">{summary}</div>
<p><b>Not rechecked</b> means the earlier image review is retained; <b>unresolved</b> means the available evidence
does not settle the requirement. Click a row to inspect its evidence and verification code. Image-based checks also show their cameras.</p>
<div class="summary" id="image-summary"><b>Image reviewers' verdicts:</b> {image_summary}</div>
<p>These are inputs to verification, not a second result. An image-supported result needs sufficient observations in
at least {E.MIN_SAMPLES} independent reviews from each model, without conflicting answers. The Opus and Astra columns
also keep earlier verdicts; <b>~</b> marks differing runs.</p>
<details><summary>Models, cameras and filters</summary><p>{cameras} of {len(rows)} rows have cameras. Models: {models}. {versions}</p><ul>{legend}</ul></details>
</header>
<div class="controls">
<label>Evaluation method <select id="f-method"><option value="">All methods</option>{method_options}</select></label>
<label>Verification <select id="f-reg"><option value="">All results</option>{"".join(f'<option value="{v}">{e(t)}</option>' for v, t in RESULT_LABELS.items())}</select></label>
<label>Models <select id="f-agree"><option value="">All</option>{"".join(f'<option value="{v}">{e(t)}</option>' for v, t, _ in CATEGORIES)}</select></label>
<label>Search <input id="f-text" type="search" placeholder="row, assertion or object"></label>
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
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
