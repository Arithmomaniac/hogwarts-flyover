"""The scorecard's evidence contract. Standard library only, including in the Pages reader."""
import hashlib
import json
import math
from pathlib import Path

VERSION = 4
EVALUATION_VERSION = 1
MIN_SAMPLES = 3
MODELS = {"opus": "claude-opus-5.5", "astra": "gpt-6.2-astra"}
PASS = "supported-pass"
FAIL = "supported-failure"
UNRESOLVED = "unresolved"
SUFFICIENT = "sufficient"
COVERAGE = (SUFFICIENT, "partial", "none")
MISSING = "missing-evidence"
LEGACY = "legacy-evidence"
STALE = "stale-evidence"
NO_USABLE_STILLS = "no-usable-stills"
NO_USABLE_STILLS_REASON = "No usable still: every frame of this row is blank or blocked by something close to the camera."
TOO_FEW = "too-few-samples"
INCOMPLETE = "incomplete-coverage"
UNSTABLE = "unstable"
CONFLICT = "conflicting-evidence"
ERROR = "execution-error"
MEASURED = "measured-evidence"
PARTIAL_MEASUREMENT = "partial-measurement"
MEASUREMENT_VERSION = 1
HUT_MEASUREMENT = "hut-shell-v1"
RISE_MEASUREMENT = "gates-hut-rise-v1"
SHACK_MEASUREMENT = "shack-above-village-v1"
SHIP_MEASUREMENT = "ship-plank-gap-v1"
LONDON_MEASUREMENT = "london-bearing-v1"
HOLLOW_MEASUREMENT = "vegetable-hollow-v1"
APPROACH_MEASUREMENT = "greenhouse-approach-beds-v1"
DESCENT_MEASUREMENT = "castle-lawn-descent-v1"
RING_MEASUREMENT = "hut-open-ring-v1"
LAWN_MEASUREMENT = "flying-lawn-v1"
ROAD_MEASUREMENT = "village-road-climb-v1"
MEASUREMENTS = {
    HUT_MEASUREMENT: {
        "row": "cos14-cabin-large-enough-hagrid",
        "requirement_key": "08f51225258f8fab08e79886f51f139387ec663f2f3a28f9fed42c43b69b9abf",
        "title": "Hut shell height above the foot of the front door",
        "conditions": [{"metric": "ridge_above_floor", "minimum_m": 4.0}], "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"ridge_above_floor": "Gable ridge above floor", "eaves_above_floor": "Side eaves above floor"},
        "scope": "The accepted exterior-shell reading and its existing 4 m ridge check.",
        "limitations": "Does not show an interior, a ceiling or an occupant; those are not modelled.",
    },
    RISE_MEASUREMENT: {
        "row": "gof24-rise-gates-towards-cabin",
        "requirement_key": "e29c0f85910e0bedf88c9d17126c07c5f74c61ab0cbf5b033b70750aa288d633",
        "title": "Blended ground from the gates to the hut front",
        "conditions": [{"metric": "net_rise", "minimum_m": 0.0}], "uncertainty_m": 0.25,
        "coverage": "partial",
        "values": {"net_rise": "Net rise", "distance": "Horizontal separation",
                   "lowest_relative_to_gates": "Lowest sample relative to the gates",
                   "maximum_water_depth": "Maximum sampled water depth"},
        "scope": "Ground sampled at intervals no greater than 4 m along a straight line to the hut front.",
        "limitations": "Net ascent alone does not establish a walkable route; vegetation and structure clearance remain unverified.",
    },
    SHACK_MEASUREMENT: {
        "row": "poa14-shack-stands-uphill-above",
        "requirement_key": "80d873441bb02b76c71863a28d0c414fe9924b9ec7b749b75a9dea9da14edd8e",
        "title": "Shrieking Shack floor above the village's buildings",
        "conditions": [{"metric": "above_highest_other_building", "minimum_m": 0.0},
                       {"metric": "above_three_broomsticks", "minimum_m": 10.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"above_highest_other_building": "Shack floor above the highest other building's floor",
                   "above_three_broomsticks": "Shack floor above the Three Broomsticks' floor"},
        "scope": "Every built village building's floor, taken as the highest ground along its front, as the village "
                 "tests take it.",
        "limitations": "Floors stand for the ground each building stands on; the path up to the Shack is not traced.",
    },
    SHIP_MEASUREMENT: {
        "row": "gof15-ship-able-approach-bank",
        "requirement_key": "7f852cdd857ad2fde14e3250d0665ad313f09ebf24b5a76703f80619d9b6c089",
        "title": "Gap from the ship's hull to dry ground",
        "conditions": [{"metric": "gap_to_dry_ground", "maximum_m": 10.0}],
        "uncertainty_m": 0.5,
        "coverage": SUFFICIENT,
        "values": {"gap_to_dry_ground": "Hull at the waterline to the nearest dry ground",
                   "deck_above_lake": "Highest hull within 3 m of that point, above the lake",
                   "plank_length": "Plank from the deck to that ground"},
        "scope": "Hull triangles within 1 m of the lake surface against the page's ground, sampled every 0.5 m within "
                 "30 m of the hull.",
        "limitations": "The moored hull is static; boarding steps, gangway fittings and a disembarkation pose are not "
                       "modelled.",
    },
    LONDON_MEASUREMENT: {
        "row": "poa5-journey-london-broadly-north",
        "requirement_key": "1ab05a77a03e947a548c51cc5236eae12b616351eb798b50d225caad6e3126fe",
        "title": "Great-circle course from King's Cross to the site",
        "conditions": [{"metric": "distance", "minimum_m": 300000.0}, {"metric": "north_lead", "minimum_m": 0.0}],
        "uncertainty_m": 1000.0,
        "coverage": SUFFICIENT,
        "values": {"distance": "Great-circle distance from King's Cross",
                   "north_lead": "Northward part of the initial course beyond its east-west part, over that distance"},
        "scope": "The initial great-circle bearing and distance from King's Cross station (51.5320 N, 0.1233 W) to the "
                 "castle's recorded latitude and longitude; the northward lead is positive exactly when the course is "
                 "within 45 degrees of due north.",
        "limitations": "Measures the regional placement only; the railway's own course and its last loop are not traced.",
    },
    HOLLOW_MEASUREMENT: {
        "row": "ootp18-water-gather-vegetable-patch",
        "requirement_key": "99bc0c71c164183dbbfb4a06a123dba602029f39b550819f498e55de296b6040",
        "title": "Rain standing on the vegetable patch, and the walk to the greenhouses across it",
        "conditions": [{"metric": "median_depth_over_patch", "minimum_m": 0.2},
                       {"metric": "walk_on_patch", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"median_depth_over_patch": "Median depth rain stands over the patch",
                   "deepest_over_patch": "Deepest rain over the patch",
                   "walk_on_patch": "Walk from the castle doors to the northern greenhouses on the patch",
                   "walk_length": "Length of that walk"},
        "scope": "A priority flood of the page's ground round the largest plot of beds, drained by the lake and every "
                 "watercourse; the shortest walk from the foot of the main doors' steps to the nearest northern "
                 "greenhouse that avoids buildings, castle masonry, walls, hedges and water, on 2 m texels.",
        "limitations": "Rain is ponded on the 2 m ground layer without infiltration or drains; the walk is the shortest "
                       "clear one, not a traced pupils' path.",
    },
    APPROACH_MEASUREMENT: {
        "row": "new-greenhouse-approach-layout",
        "requirement_key": "c6d0f8bf06597ad6fbebef92f809c6066f8f0837acb508c7816b0479fde6647b",
        "title": "Walks from the castle and the hut to the greenhouses across the vegetable beds",
        "conditions": [{"metric": "castle_walk_on_patch", "minimum_m": 0.0},
                       {"metric": "cabin_walk_on_patch", "minimum_m": 0.0}],
        "uncertainty_m": 2.0,
        "coverage": SUFFICIENT,
        "values": {"castle_walk_on_patch": "Walk from the castle doors to a greenhouse group on the beds",
                   "cabin_walk_on_patch": "Walk from the hut's front to a greenhouse group on the beds"},
        "scope": "For each start, the shortest walk to the nearest greenhouse of each group that avoids buildings, castle "
                 "masonry, walls, hedges and water, on 2 m texels; the group whose walk crosses the beds most counts.",
        "limitations": "The shortest clear walk stands for the route; worn paths and gates in the patch's low wall are "
                       "not modelled.",
    },
    DESCENT_MEASUREMENT: {
        "row": "ootp28-possible-walk-downhill-castle",
        "requirement_key": "6a116973a324abf7d6f19db3a0545a28b1e8d79d6b9efcea6c56ce233450cd11",
        "title": "Walk down from the castle steps to a low bank of the lake",
        "pass_only": True,         # one candidate walk is tested: it can show that such a walk exists, not that none does
        "conditions": [{"metric": "bank_above_lake", "maximum_m": 1.5}, {"metric": "lawn_lead", "minimum_m": 0.0},
                       {"metric": "net_descent", "minimum_m": 0.0}],
        "uncertainty_m": 0.5,
        "coverage": SUFFICIENT,
        "values": {"bank_above_lake": "Bank reached, above the lake",
                   "lawn_lead": "Lawn on the walk beyond the rest of it",
                   "walk_length": "Length of the walk",
                   "net_descent": "Fall from the steps' foot to the bank",
                   "greatest_climb": "Greatest climb along the way"},
        "scope": "Every walk from the foot of the main doors' steps over open ground (no building, castle masonry, wall, "
                 "hedge, water or trees), no step between neighbouring 2 m texels steeper than 30%, to dry lawn or "
                 "shingle within 4 m of the lake; the shortest walk to a bank within 1.5 m of the water, else to the "
                 "lowest reached.",
        "limitations": "Steps between texel centres stand for the slope; tree cover is read from the page's density "
                       "layer, not from individual trunks.",
    },
    RING_MEASUREMENT: {
        "row": "gof16-open-ground-lies-about",
        "requirement_key": "0f6dd0970a35054d6b0cdf642abc90fc414b2c574177f19dcee3e7aed6a3fbac",
        "title": "Open ground 170-196 m from the hut's front door",
        "conditions": [{"metric": "open_on_mid_ring", "minimum_m": 459.93}],
        "uncertainty_m": 23.0,
        "coverage": SUFFICIENT,
        "values": {"open_on_mid_ring": "Open share of the rings, as a length of the 183 m ring (40% is 459.9 m)"},
        "scope": "Every 2 m texel 170-196 m from the hut's front door, open when meadow or lawn with no trees, "
                 "building, wall, hedge or water.",
        "limitations": "Tree cover is read from the page's density layer; the carriage itself is not placed.",
    },
    LAWN_MEASUREMENT: {
        "row": "ps9-first-flying-lesson-held",
        "requirement_key": "e18c413d35f346963f6d3d050e83ca3cfe920ca4f71ed7460f6af30d20b2d5d2",
        "title": "Flat lawn on the far side of the castle from the Forest",
        "conditions": [{"metric": "largest_side", "minimum_m": 40.0}],
        "uncertainty_m": 2.0,
        "coverage": SUFFICIENT,
        "values": {"largest_side": "Side of a square as large as the biggest such lawn (1,600 m2 is 40 m)"},
        "scope": "Connected open lawn (no trees, building, wall, hedge or water) with a local grade under 5% on 2 m "
                 "texels, whose bearing from the castle differs by more than 90 degrees from that of the Forest body, "
                 "the largest dense stretch of the page's forest layer.",
        "limitations": "Smoothness is the ground's grade only; tussocks and the lawn's surface are not modelled.",
    },
    ROAD_MEASUREMENT: {
        "row": "gof27-walking-hogsmeade-towards-hogwarts",
        "requirement_key": "2010303b3a2d59ab398148bcb96f23a5145ea87ff19f4ed0f0c4754a85799d85",
        "title": "Road from the High Street up to the gates",
        "conditions": [{"metric": "highest_above_junction", "minimum_m": 0.0},
                       {"metric": "platform_above_high_street", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"highest_above_junction": "Highest point of the road above where it leaves the High Street",
                   "gates_above_junction": "Gates above where the road leaves the High Street",
                   "total_ascent": "Total climb along the road",
                   "lowest_relative_to_junction": "Lowest point of the road relative to the High Street",
                   "platform_above_high_street": "Castle platform above the High Street's highest ground"},
        "scope": "The page's ground every 2 m along the cheapest road-keeping path from just outside the gates to the "
                 "High Street's traced centre line, and along that centre line.",
        "limitations": "The road is the essay map's road layer on 2 m texels; carriageway surfacing is not modelled.",
    },
}

REASONS = {
    MISSING: "No current evidence for a required reviewer.",
    LEGACY: "Earlier judgments did not assess evidence coverage under this protocol.",
    STALE: "The evidence belongs to a different requirement, request or scene version.",
    NO_USABLE_STILLS: "No usable stills were available, so no model review was run.",
    TOO_FEW: "Fewer than three independent current samples from a reviewer.",
    INCOMPLETE: "The available observations do not cover the requirement or a decisive contradiction.",
    UNSTABLE: "A reviewer's repeated current judgments differ.",
    CONFLICT: "Current evidence supports conflicting outcomes.",
    ERROR: "An evaluation failed; this is not a scene failure.",
    SUFFICIENT: "Both image reviewers consistently report sufficient current evidence.",
    MEASURED: "A current, requirement-bound measurement settles the accepted condition.",
    PARTIAL_MEASUREMENT: "A measurement is available, but its coverage or uncertainty does not settle the requirement.",
}
LABELS = {PASS: "Supported pass", FAIL: "Supported failure", UNRESOLVED: "Unresolved"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def requirement_key(row):
    requirement = {k: row.get(k) for k in ("id", "assertion", "reading", "quote", "wh", "object", "waiver")}
    requirement["alternatives"] = [{k: a.get(k) for k in ("by", "reading", "followed", "basis")}
                                   for a in row.get("alternatives", [])]
    return digest(requirement)


def look_for(row):
    """What the image reviewers are told to look for: the first live check's expectation (or selection), else the
    assertion. A live check is one not superseded (all of them if every one is)."""
    live = [c for c in row["check"] if not c.get("superseded")] or row["check"]
    for c in live:
        for k in ("expect", "select"):
            if c.get(k):
                return c[k]
    return row["assertion"]


def instruction_key(row):
    """Binds image samples to the reviewers' instructions that the requirement key does not cover."""
    return digest({"look_for": look_for(row)})


def is_no_usable_stills(verdict):
    if verdict.get("evaluation") or verdict.get("files"):
        return False
    return verdict.get("code") == NO_USABLE_STILLS or (
        verdict.get("verdict") == "cannot-tell"
        and verdict.get("confidence") == 1.0
        and verdict.get("images") == []
        and verdict.get("reason") == NO_USABLE_STILLS_REASON
    )


def is_required_seat(seat, model):
    return seat in MODELS and MODELS[seat] == model


def has_required_model_error(errors, seat_models):
    return any(
        error.get("seat") is None
        or is_required_seat(error["seat"], seat_models.get(error["seat"]))
        for error in errors
    )


def validate_version(card):
    if card and card.get("version") not in (None, 1, 2, 3, VERSION):
        raise ValueError(f"unsupported scorecard version: {card.get('version')!r}")


def seat_state(row, verdict, page_hash, model):
    if not verdict:
        return {"reason": MISSING}
    evaluation = verdict.get("evaluation")
    if not evaluation:
        if verdict.get("source_page_hash") and verdict["source_page_hash"] != page_hash:
            return {"reason": STALE}
        if is_no_usable_stills(verdict):
            return {"reason": NO_USABLE_STILLS}
        return {"reason": LEGACY}
    if evaluation.get("version") != EVALUATION_VERSION:
        raise ValueError(f"{row['id']}: unsupported image evaluation version")
    if (evaluation.get("stale") or evaluation.get("requirement_key") != requirement_key(row)
            or evaluation.get("instruction_key") != instruction_key(row)
            or evaluation.get("page_hash") != page_hash or evaluation.get("model") != model
            or not evaluation.get("request_key")):
        return {"reason": STALE}
    samples = {}
    for sample in evaluation.get("samples", []):
        sid = sample.get("id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"{row['id']}: image sample has no identity")
        if sid in samples and samples[sid] != sample:
            raise ValueError(f"{row['id']}: conflicting duplicate sample {sid}")
        samples[sid] = sample
    result = {"samples": len(samples)}
    if len(samples) < MIN_SAMPLES:
        return dict(result, reason=TOO_FEW)
    answers = [s["verdict"] for s in samples.values()]
    for answer in answers:
        if answer.get("coverage") not in COVERAGE or answer.get("verdict") not in (
                "holds", "shows", "omits", "cannot-tell"):
            raise ValueError(f"{row['id']}: invalid image assessment")
        if any(o.get("image") not in answer.get("images", []) or not isinstance(o.get("detail"), str)
               or not o["detail"].strip() for o in answer.get("observations", [])):
            raise ValueError(f"{row['id']}: observation must describe a cited image")
        if (answer["coverage"] != SUFFICIENT or answer["verdict"] == "cannot-tell"
                or not answer.get("observations") or not answer.get("images")
                or (answer["verdict"] == "holds" and answer.get("missing"))):
            return dict(result, reason=INCOMPLETE)
    if len({a["verdict"] for a in answers}) != 1:
        return dict(result, reason=UNSTABLE)
    return dict(result, reason=SUFFICIENT, outcome=PASS if answers[0]["verdict"] == "holds" else FAIL)


def image_review_key(row, seats, page_hash):
    return digest({"requirement": requirement_key(row), "instructions": instruction_key(row), "page": page_hash,
                   "requests": {name: seats.get(name, {}).get("evaluation", {}).get("request_key") for name in MODELS}})


def assess_images(row, seats, page_hash, review=None):
    states = {name: seat_state(row, seats.get(name), page_hash, model) for name, model in MODELS.items()}
    reason = next((s["reason"] for s in states.values() if s["reason"] != SUFFICIENT), SUFFICIENT)
    outcome = UNRESOLVED
    if reason == SUFFICIENT:
        outcomes = {s["outcome"] for s in states.values()}
        if len(outcomes) == 1:
            outcome = outcomes.pop()
        else:
            reason = CONFLICT
    result = {"outcome": outcome, "route": "images", "reason": reason, "seats": states}
    if review is not None:
        if review.get("version") != 1 or not review.get("reason") or not review.get("by"):
            raise ValueError(f"{row['id']}: invalid image coverage review")
        current = review.get("evidence_key") == image_review_key(row, seats, page_hash)
        result["image_review_current"] = current
        if current:
            result.update(outcome=UNRESOLVED, reason=INCOMPLETE)
    return result


def measurement_key(row):
    checks = [{k: c.get(k) for k in ("kind", "anchor", "select", "sample", "expect", "from", "to", "tolerance")}
              for c in row.get("check", []) if c["kind"] != "still" and not c.get("superseded")]
    return digest({"requirement": requirement_key(row), "checks": checks})


def measurement_inputs(root):
    """Conservatively bind decoded geometry and its local Python procedures, without importing the renderer. Files are
    hashed with CRLF line endings read as LF, as Git stores this repository's text, so a Windows working copy whose
    files have CRLF endings fingerprints as the LF checkout that Pages builds."""
    root = Path(root)
    paths = [root / "build" / f"{name}.js" for name in ("data", "meshes")]
    paths += [root / "tools" / f"{name}.py" for name in ("canon_measurements", "canon_evidence")]
    paths += [root / "requirements.lock.txt", root / "georef.json"]
    paths += sorted(p for p in (root / "src").glob("*.py") if not p.name.startswith("test_"))
    paths += sorted((root / "src").glob("*.json"))
    paths += sorted(p for p in (root / "src" / "vendor" / "meshoptimizer").glob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if p.is_file() else None for p in paths}


def measurement_state(row, record, page_hash, inputs):
    if record.get("version") != MEASUREMENT_VERSION or record.get("procedure") not in MEASUREMENTS:
        raise ValueError(f"{row['id']}: unsupported measurement procedure or version")
    policy = MEASUREMENTS[record["procedure"]]
    if (row["id"] != policy["row"] or record.get("row") != row["id"]
            or measurement_key(row) != policy["requirement_key"]
            or record.get("requirement_key") != policy["requirement_key"]
            or record.get("page_hash") != page_hash
            or not inputs or not all(inputs.values()) or record.get("inputs") != inputs):
        return {"outcome": UNRESOLVED, "reason": STALE}
    values = record.get("observed", {})
    if (record.get("units") != "m" or set(values) != set(policy["values"])
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values.values())):
        raise ValueError(f"{row['id']}: measurement needs finite values in metres")
    value_of = {c["metric"]: values[c["metric"]] for c in policy["conditions"]}
    uncertainty = policy["uncertainty_m"]
    margins = [value_of[c["metric"]] - c["minimum_m"] if "minimum_m" in c else c["maximum_m"] - value_of[c["metric"]]
               for c in policy["conditions"]]
    outcome = UNRESOLVED
    if record.get("inconclusive"):
        pass
    elif any(m + uncertainty < 0 for m in margins):
        outcome = UNRESOLVED if policy.get("pass_only") else FAIL
    elif all(m - uncertainty >= 0 for m in margins) and policy["coverage"] == SUFFICIENT:
        outcome = PASS
    return {"outcome": outcome, "reason": MEASURED if outcome != UNRESOLVED else PARTIAL_MEASUREMENT}


def assess(row, seats, page_hash, measurement=None, inputs=None, image_review=None):
    images = assess_images(row, seats, page_hash, image_review)
    if measurement is None:
        return images
    measured = measurement_state(row, measurement, page_hash, inputs)
    result = dict(images, measurement=measured)
    if images["reason"] == CONFLICT:
        return dict(result, route="images + measurement")
    if images["outcome"] != UNRESOLVED:
        if measured["outcome"] == UNRESOLVED:
            return result
        if measured["outcome"] != images["outcome"]:
            return dict(result, outcome=UNRESOLVED, reason=CONFLICT, route="images + measurement")
        return dict(result, route="images + measurement")
    if measured["reason"] == STALE and any(s["reason"] in (INCOMPLETE, UNSTABLE, TOO_FEW, SUFFICIENT)
                                           for s in images["seats"].values()):
        return result           # current images stay the evidence shown; the stale measurement only needs rerunning
    return dict(result, outcome=measured["outcome"], reason=measured["reason"], route="measurement")
