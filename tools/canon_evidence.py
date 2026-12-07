"""The scorecard's evidence contract. Standard library only, including in the Pages reader."""
import hashlib
import json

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
TOO_FEW = "too-few-samples"
INCOMPLETE = "incomplete-coverage"
UNSTABLE = "unstable"
CONFLICT = "conflicting-evidence"
ERROR = "execution-error"

REASONS = {
    MISSING: "No current evidence for a required reviewer.",
    LEGACY: "Earlier judgments did not assess evidence coverage under this protocol.",
    STALE: "The evidence belongs to a different requirement, request or scene version.",
    TOO_FEW: "Fewer than three independent current samples from a reviewer.",
    INCOMPLETE: "The available observations do not cover the requirement or a decisive contradiction.",
    UNSTABLE: "A reviewer's repeated current judgments differ.",
    CONFLICT: "Current evidence supports conflicting outcomes.",
    ERROR: "An evaluation failed; this is not a scene failure.",
    SUFFICIENT: "Both image reviewers consistently report sufficient current evidence.",
}
LABELS = {PASS: "Supported pass", FAIL: "Supported failure", UNRESOLVED: "Unresolved"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def requirement_key(row):
    return digest({k: row.get(k) for k in
                   ("id", "assertion", "reading", "alternatives", "quote", "wh", "object", "waiver")})


def validate_version(card):
    if card and card.get("version") not in (None, 1, 2, 3, VERSION):
        raise ValueError(f"unsupported scorecard version: {card.get('version')!r}")


def seat_state(row, verdict, page_hash, model):
    if not verdict:
        return {"reason": MISSING}
    evaluation = verdict.get("evaluation")
    if not evaluation:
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
        if (answer["coverage"] != SUFFICIENT or answer["verdict"] == "cannot-tell"
                or not answer.get("observations") or not answer.get("images")
                or (answer["verdict"] == "holds" and answer.get("missing"))):
            return dict(result, reason=INCOMPLETE)
    if len({a["verdict"] for a in answers}) != 1:
        return dict(result, reason=UNSTABLE)
    return dict(result, reason=SUFFICIENT, outcome=PASS if answers[0]["verdict"] == "holds" else FAIL)


def assess_images(row, seats, page_hash):
    states = {name: seat_state(row, seats.get(name), page_hash, model) for name, model in MODELS.items()}
    reason = next((s["reason"] for s in states.values() if s["reason"] != SUFFICIENT), SUFFICIENT)
    outcome = UNRESOLVED
    if reason == SUFFICIENT:
        outcomes = {s["outcome"] for s in states.values()}
        if len(outcomes) == 1:
            outcome = outcomes.pop()
        else:
            reason = CONFLICT
    return {"outcome": outcome, "route": "images", "reason": reason, "seats": states}
