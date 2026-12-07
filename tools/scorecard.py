"""The book register's scorecard page: every row of canon.json with the register's verdict, the vision council's verdicts
on the row's stills (canon_scorecard.json, from tools.canon_views) and whether they agree, and for each row an overlay
holding the live flyover at the row's camera.

    python3 -X utf8 -m tools.scorecard [--out _site/scorecard.html] [--flyover index.html]

Standard library only, so the Pages workflow runs it without the build's environment. The page holds the register's
own words (its assertions and readings, which canon.py's no-text scan has passed), the judges' reasons (scanned
by canon_views.assemble), the closing citations and links to White Hound's pages, and no book text. The overlay loads
the flyover once (`--flyover`, beside the scorecard on the site) and moves its camera with __hog.view; its link opens
the same camera in a new tab (?eye=E,H,N&at=E,H,N&tod=H). A banner shows when the scorecard's shots were taken on a page
other than the one beside it.
"""
import argparse
import hashlib
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "canon.json"
SCORECARD = ROOT / "canon_scorecard.json"
PAGE = ROOT / "hogwarts-flyover.html"


def page_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def camera_query(view):
    f = lambda v: ",".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in v)   # noqa: E731
    return f"?pause=1&eye={f(view['eye'])}&at={f(view['at'])}&tod={view['hour']:g}"


def rows_data(canon, card):
    """The rows the page shows, in the register's order."""
    scored = card.get("rows", {}) if card else {}
    out = []
    for r in canon["rows"]:
        s = scored.get(r["id"], {})
        register = "holds" if r["holds"] is True else (r["failure"] if r["holds"] is False else "split")
        out.append({
            "id": r["id"], "assertion": r["assertion"], "reading": r["reading"]["by"],
            "alternatives": [{"by": a.get("by"), "reading": a.get("reading"), "followed": a.get("followed")}
                             for a in r["alternatives"]],
            "objects": r["object"].get("inventory", []), "register": register,
            "status": r["status"], "cites": s.get("cites") or [{"cite": q["cite"]} for q in r["quote"]],
            "views": [dict(v, query=camera_query(v)) for v in s.get("views", [])],
            "seats": s.get("seats", {}), "council": s.get("council"), "agreement": s.get("agreement"),
            "unstable": s.get("unstable", False), "fix": s.get("fix"), "seats_told": s.get("seats_told"),
            "trustworthy": s.get("trustworthy", False),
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
th { font-weight: 600; color: var(--muted); position: sticky; top: 49px; background: var(--bg); }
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
#side h2 { font-size: 15px; margin: 0 0 8px; }
#side h3 { font-size: 13px; margin: 14px 0 4px; color: var(--muted); }
#side .seat { margin: 6px 0; } .muted { color: var(--muted); } #side .reason { color: var(--fg); }
.seat-match { color: var(--ok); } .seat-clash { color: var(--bad); font-weight: 600; } .seat-neutral { color: var(--muted); }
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
const chip = (v, label) => `<span class="chip ${esc(v || "none")}">${esc(label ?? v ?? "not judged")}</span>`;
const seatNames = D.seats.map((s) => s.seat);
const clock = (h) => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const CAT = D.categories;
const betterViews = (v) => v.better_views || (v.better_view ? [v.better_view] : []);
$("thead").innerHTML = "<tr><th>Row</th><th>Assertion</th><th>Register</th>"
  + seatNames.map((n) => `<th>${esc(n)}</th>`).join("") + "</tr>";
// a judge's verdict, coloured by whether it meets the register: green the same, red a conflict, grey no verdict;
// ~ marks a judge whose repeated runs disagreed
const FAILS = ["shows", "omits"];
function seatChip(x, n) {
  const v = x.seats[n];
  if (!v) return chip(null, "-");
  const r = x.register, w = v.verdict;
  const tone = w === "cannot-tell" || r === "split" ? "neutral" : w === r || (FAILS.includes(w) && FAILS.includes(r)) ? "match" : "clash";
  const wavers = v.runs && new Set(v.runs).size > 1;
  return `<span class="chip seat-${tone}" title="${esc(v.runs ? "runs: " + v.runs.join(", ") : "")}">${esc(w)}${wavers ? " ~" : ""}</span>`;
}
function shown() {
  const a = $("f-agree").value, r = $("f-reg").value, q = $("f-text").value.toLowerCase();
  return D.rows.filter((x) => (!a || (a === "unstable" ? x.unstable : a === "camera" || a === "structural" ? x.fix === a : (x.agreement || "none") === a)) && (!r || x.register === r)
    && (!q || (x.id + " " + x.assertion + " " + x.objects.join(" ")).toLowerCase().includes(q)));
}
function draw() {
  const rows = shown();
  $("count").textContent = `${rows.length} of ${D.rows.length} rows`;
  $("tbody").innerHTML = rows.map((x) => `<tr data-id="${esc(x.id)}"><td><code>${esc(x.id)}</code></td>`
    + `<td>${esc(x.assertion)}</td><td>${chip(x.register)}</td>`
    + seatNames.map((n) => `<td>${seatChip(x, n)}</td>`).join("") + "</tr>").join("");
}
for (const id of ["f-agree", "f-reg", "f-text"]) $(id).addEventListener("input", draw);
$("tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr"); if (tr) open(tr.dataset.id); });
let frame = null, current = null;
function place(v) {
  $("newtab").href = D.flyover + v.query;
  const hog = frame && frame.contentWindow && frame.contentWindow.__hog;
  if (hog && hog.ready && hog.view) hog.view(v.eye, v.at, v.hour);
  else if (!frame) {
    frame = document.createElement("iframe");
    frame.title = "The flyover at this row's camera";
    frame.src = D.flyover + v.query + "&hud=0";
    $("live").prepend(frame);
  } else {                                          // still loading: aim it once it is ready
    const wait = setInterval(() => { const h = frame.contentWindow.__hog; if (h && h.ready) { clearInterval(wait); h.view(v.eye, v.at, v.hour); } }, 500);
  }
}
function open(id) {
  const x = D.rows.find((r) => r.id === id);
  current = x;
  const alts = x.alternatives.map((a) => `<li>${esc(a.reading)} <span class="chip">${esc(a.by)}${a.followed === true ? ", followed" : a.followed === false ? ", not followed" : ""}</span></li>`).join("");
  const seats = seatNames.map((n) => x.seats[n] ? `<div class="seat">${chip(x.seats[n].verdict)} <b>${esc(n)}</b>`
    + ` confidence ${x.seats[n].confidence.toFixed(2)}`
    + (x.seats[n].runs && x.seats[n].runs.length > 1 ? ` <span class="muted">(runs: ${esc(x.seats[n].runs.join(", "))})</span>` : "")
    + `<div class="reason">${esc(x.seats[n].reason)}</div>`
    + betterViews(x.seats[n]).slice(0, 2).map((b) => `<div class="muted">A camera that might settle it: ${esc(b)}</div>`).join("")
    + `</div>` : "").join("");
  $("side-body").innerHTML = `<h2><code>${esc(x.id)}</code></h2><div>${esc(x.assertion)}</div>`
    + `<h3>Register (measured)</h3>${chip(x.register, x.register === "split" ? "undecided" : x.register)}`
    + ` <span class="muted">following the ${x.reading === "book" ? "books' own words" : esc(x.reading) + "'s reading"}</span>`
    + `<h3>The models</h3><p class="muted">Together: ${esc(CAT[x.agreement] || x.agreement || "not judged")}`
    + `${x.fix === "camera" && x.agreement !== "agree" ? "; a judge suggests another camera could settle it" : ""}.`
    + ` Confidence is the model's own, from 0 to 1.</p>${seats || "<p>Not judged.</p>"}`
    + (alts ? `<h3>Other readings of the passage</h3><ul>${alts}</ul>` : "")
    + `<h3>Book passages</h3>` + x.cites.map((c) => c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.cite)}</a>` : esc(c.cite)).join(", ")
    + `<h3>Scene objects</h3>` + x.objects.map((o) => `<code>${esc(o)}</code>`).join(" ")
    + `<h3>Cameras</h3><div class="views">` + x.views.map((v, k) => `<button data-k="${k}">${esc(v.role.replace(/^suggested-/, "").replace(/-/g, " "))} · ${clock(v.hour)}${v.blocked ? " · blocked" : ""}</button>`).join("")
    + `</div>` + (x.views.length ? `<p id="look"></p>` : "<p>No camera: the row's objects have no place to frame.</p>");
  $("overlay").classList.add("open");
  $("newtab").hidden = !x.views.length;
  if (x.views.length) pick(0);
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


CATEGORIES = (                      # (value, label, meaning): the summary counts and the Show filter share these
    ("agree", "matches the register", "the models' verdict is the register's."),
    ("disagree", "conflicts with the register", "the models' verdict contradicts the register's; a lead for a re-check."),
    ("unseen", "register holds, stills don't show it",
     "the register measured the thing as there, but the stills don't show it: the camera may miss it, or the scene "
     "may lack it."),
    ("split", "the two models conflict", "Opus and Astra give opposite verdicts."),
    ("cannot-tell", "neither model could tell", "the stills could not settle it; a better camera might."),
    ("measured-only", "no still can settle it",
     "a length, a route or what lies under the water: the register's measurement is the only evidence."),
    ("agree-fails", "both fail, differently",
     "the register and the models agree the scene falls short, but differ on how (shows versus omits)."),
    ("unstable", "a model's runs disagreed", "at least one model gave different verdicts on repeated runs (~ in the table)."),
)
def render(canon, card, page_tag, flyover="index.html"):
    rows = rows_data(canon, card)
    seats = (card or {}).get("seats", [])
    counts = {}
    for r in rows:
        counts.setdefault("register " + r["register"], 0)
        counts["register " + r["register"]] += 1
        k = "agreement " + (r["agreement"] or "not judged")
        counts[k] = counts.get(k, 0) + 1
        if r["unstable"]:
            counts["unstable"] = counts.get("unstable", 0) + 1
    e = html.escape
    stale = card and card.get("page_hash") != page_tag
    shot, verified = (card or {}).get("page_hash", "-"), canon.get("page_tag", "-")
    versions = (f"The register was measured on flyover version <code>{e(verified)}</code> and the stills were taken of "
                f"version <code>{e(shot)}</code>" + ("." if shot == verified else
                "; where the scene changed between the two, a model and the register may be looking at different "
                "things.")) if card else ""
    data = {"rows": rows, "seats": seats, "flyover": flyover, "categories": {v: t for v, t, _ in CATEGORIES}}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    e = html.escape
    summary = "".join(f'<span class="chip">{e(t)}: {counts[k]}</span>'
                      for v, t, _ in CATEGORIES if (k := "unstable" if v == "unstable" else "agreement " + v) in counts)
    legend = "".join(f"<li><b>{e(t)}</b>: {e(d)}</li>" for _, t, d in CATEGORIES)
    models = ", ".join(f"{e(s['seat'])} ({e(s['model'])})" for s in seats) or "none yet"
    banner = ""
    if not card:
        banner = '<div class="banner">No council verdicts yet: canon_scorecard.json is missing.</div>'
    elif stale:
        banner = (f'<div class="banner">The council judged page <code>{e(card["page_hash"])}</code>; the flyover beside '
                  f'this page is <code>{e(page_tag)}</code>. Cameras and verdicts may be out of date.</div>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Book register scorecard: Hogwarts flyover</title><style>{STYLE}</style></head>
<body>
<header>
<h1>Book register scorecard</h1>
<p>Each row is an assertion about how Hogwarts and its grounds should look, from the books (<code>canon.json</code>).
<b>Register</b> is our measured verdict: <i>holds</i>, or <i>shows</i> what the books rule out, or <i>omits</i> what
they describe. <b>Opus</b> and <b>Astra</b> are two vision models that judged the row's rendered stills alone. Their
verdicts are <span class="chip seat-match">green</span> when they match the register,
<span class="chip seat-clash">red</span> when they conflict and <span class="chip seat-neutral">grey</span> when the
model could not tell from the stills. <b>~</b> means that model's repeated runs did not all agree. Click a row to see
the live flyover at its cameras, with each model's reasons. The scorecard only reports; it changes nothing in the
flyover or the register.</p>
<p>Models: {models}. Each judged every row at least three times; its verdict is the majority of its runs.
{versions}</p>
{banner}
<div class="summary">{summary}</div>
<details><summary>What the counts and the Show filter mean</summary><ul>{legend}</ul></details>
</header>
<div class="controls">
<label>Show <select id="f-agree"><option value="">all rows</option>{"".join(f'<option value="{v}">{e(t)}</option>' for v, t, _ in CATEGORIES)}</select></label>
<label>Register <select id="f-reg"><option value="">all</option><option>holds</option><option>shows</option><option>omits</option><option value="split">undecided</option></select></label>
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
