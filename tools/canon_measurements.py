"""Re-execute two bounded canon measurements against the geometry embedded in the current page.

    python -X utf8 -m tools.canon_measurements

The hut check covers only the accepted exterior shell. The route check supplies partial ground evidence, not proof
that a person can walk that route. Neither changes the requirement or uses a historical result as an observation.
"""
import argparse
import datetime
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

from tools import canon, canon_evidence as E, locks
from tools.paths import BUILD, PAGE, ROOT, page_tag, write_atomic


def measure():
    sys.path.insert(0, str(ROOT / "src"))
    import assets_testing as world
    import mesh_grounds
    import numpy as np

    if world.SHIFT_M:
        raise ValueError("Published measurements must use the page's actual datum, not a shifted test world")
    inputs = E.measurement_inputs(ROOT)
    if not all(inputs.values()):
        raise ValueError("Missing measurement inputs: " + ", ".join(k for k, v in inputs.items() if not v))
    page_hash = page_tag()
    page = PAGE.read_text(encoding="utf-8")
    for name in ("data", "meshes"):
        payload = (BUILD / f"{name}.js").read_text(encoding="utf-8").strip()
        if not payload or payload not in page:
            raise ValueError(f"build/{name}.js is not the geometry embedded in the current page; rebuild first")
    rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
    tris, attr, normal = world.payload_part("hut")
    centre, _, depth, front, right, floor = world.hut_frame(tris, attr, normal)
    walls = np.all(attr == mesh_grounds.WEATHERBOARD, axis=1)
    heights = tris[:, :, 1] - floor
    sides = walls & (np.abs(normal[:, [0, 2]] @ right) > 0.95)
    gables = walls & (np.abs(normal[:, [0, 2]] @ front) > 0.95)
    gate = np.mean(np.asarray(world.data()["meta"]["extras"]["gates"], dtype=float), axis=0)
    hut = centre + front * (depth / 2 + 0.5)
    length = float(np.linalg.norm(hut - gate))
    line = np.linspace(gate, hut, int(np.ceil(length / 4)) + 1)
    ground, water, _ = world.page_ground()(line[:, 0], line[:, 1])
    values = {
        E.HUT_MEASUREMENT: {"ridge_above_floor": float(heights[gables].max()),
                            "eaves_above_floor": float(heights[sides].max())},
        E.RISE_MEASUREMENT: {"net_rise": float(ground[-1] - ground[0]), "distance": length,
                             "lowest_relative_to_gates": float(ground.min() - ground[0]),
                             "maximum_water_depth": max(0.0, float(water.max()))},
    }
    records = {}
    for procedure, observed in values.items():
        policy = E.MEASUREMENTS[procedure]
        row = rows[policy["row"]]
        if E.measurement_key(row) != policy["requirement_key"]:
            raise ValueError(f"{row['id']}: requirement changed; review this procedure before requalifying it")
        record = {"version": E.MEASUREMENT_VERSION, "procedure": procedure, "row": row["id"],
                  "requirement_key": E.measurement_key(row), "page_hash": page_hash, "inputs": inputs,
                  "observed": observed, "units": "m",
                  "executed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "runtime": {"python": platform.python_version(),
                              "packages": {name: importlib.metadata.version(name)
                                           for name in ("numpy", "scipy", "shapely", "wasmtime")}}}
        if procedure == E.RISE_MEASUREMENT:
            record.update(start=gate.tolist(), end=hut.tolist(), samples=len(line))
        E.measurement_state(row, record, page_hash, inputs)
        records[row["id"]] = record
    if inputs != E.measurement_inputs(ROOT) or page_hash != page_tag():
        raise ValueError("Scene or procedure inputs changed during measurement; no records were published")
    return {"version": E.MEASUREMENT_VERSION, "rows": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=BUILD / "canon" / "measurements.json")
    args = parser.parse_args(argv)
    with locks.heavy("measuring canon residuals"):
        result = measure()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out, (json.dumps(result, indent=1) + "\n").encode("utf-8"))
    for rid, record in result["rows"].items():
        print(rid, record["observed"])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
