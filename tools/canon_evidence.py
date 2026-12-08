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
MEASUREMENTS = {
    HUT_MEASUREMENT: {
        "row": "cos14-cabin-large-enough-hagrid",
        "requirement_key": "08f51225258f8fab08e79886f51f139387ec663f2f3a28f9fed42c43b69b9abf",
        "title": "Hut shell height above the foot of the front door",
        "metric": "ridge_above_floor", "minimum_m": 4.0, "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"ridge_above_floor": "Gable ridge above floor", "eaves_above_floor": "Side eaves above floor"},
        "scope": "The accepted exterior-shell reading and its existing 4 m ridge check.",
        "limitations": "Does not show an interior, a ceiling or an occupant; those are not modelled.",
    },
    RISE_MEASUREMENT: {
        "row": "gof24-rise-gates-towards-cabin",
        "requirement_key": "e29c0f85910e0bedf88c9d17126c07c5f74c61ab0cbf5b033b70750aa288d633",
        "title": "Blended ground from the gates to the hut front",
        "metric": "net_rise", "minimum_m": 0.0, "uncertainty_m": 0.25,
        "coverage": "partial",
        "values": {"net_rise": "Net rise", "distance": "Horizontal separation",
                   "lowest_relative_to_gates": "Lowest sample relative to the gates",
                   "maximum_water_depth": "Maximum sampled water depth"},
        "scope": "Ground sampled at intervals no greater than 4 m along a straight line to the hut front.",
        "limitations": "Net ascent alone does not establish a walkable route; vegetation and structure clearance remain unverified.",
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
    return digest({"requirement": requirement_key(row), "page": page_hash,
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
    """Conservatively bind decoded geometry and its local Python procedures, without importing the renderer."""
    root = Path(root)
    paths = [root / "build" / f"{name}.js" for name in ("data", "meshes")]
    paths += [root / "tools" / f"{name}.py" for name in ("canon_measurements", "canon_evidence")]
    paths += [root / "requirements.lock.txt"]
    paths += sorted(p for p in (root / "src").glob("*.py") if not p.name.startswith("test_"))
    paths += sorted((root / "src").glob("*.json"))
    paths += sorted(p for p in (root / "src" / "vendor" / "meshoptimizer").glob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in paths}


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
    value, uncertainty, minimum = values[policy["metric"]], policy["uncertainty_m"], policy["minimum_m"]
    outcome = UNRESOLVED
    if value + uncertainty < minimum:
        outcome = FAIL
    elif value - uncertainty >= minimum and policy["coverage"] == SUFFICIENT:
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
    return dict(result, outcome=measured["outcome"], reason=measured["reason"], route="measurement")
