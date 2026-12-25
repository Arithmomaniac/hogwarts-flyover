"""Stage the data pipeline's inputs for a castle site into the worktree's untracked working paths, from pinned inputs
only, so src/build_*.py read them where they always have (build/, dem/, s2tiles/ and the root extracts).

    python -X utf8 -m tools.site.stage SITE [--dem MODEL]     # SITE: scardroy or x; MODEL: the site's "dem" by default

Site-independent inputs (the essay maps' class rasters, the castle mass and its named points, the grounds' lake mask)
come from the pinned pack map-layers. The rest is the site's own: the DEM mosaic resampled from the chosen model onto
GLO-30's lattice (1" north-south by 1.5" east-west from 58 N, 6 W, the lattice common.dem_sample reads), its two
OpenStreetMap extracts, and the Sentinel-2 mosaic assembled from its zoom-14 tiles beside its zoom-11 tiles. Site X's
extracts and tiles come from the site-* sources. Scardroy's are the original build's, from the pack scardroy, which no
other site needs, so it rebuilds the original scene; its data differs from the original's only by the fixes made since
for every site (for example the pitch graded and kept clear of trees, the Forest map's ink no longer read as trees, and
the page's place note and elevation-model credit), so it no longer matches the pinned data-before-railway byte for byte.
build/stage.json records what was staged, and common.py builds the site it names.
"""
import argparse
import io
import json
import shutil
import sys

import numpy as np
from PIL import Image

from tools.inputs import require, tree_manifest, unpack
from tools.paths import BUILD, ROOT, sha256, write_atomic
from tools.site import sources as SRC, terrain as T

LATTICE = (3600, 4800)            # GLO-30's N57 band, W006 and W005 side by side
STAMP = BUILD / "stage.json"


def _write(rel, data):
    target = ROOT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return rel


def extracts_and_tiles(site):
    """The site's two OpenStreetMap extracts and its Sentinel-2 tiles, each as {file name: bytes}."""
    if site == "scardroy":
        tiles = [rel for rel in tree_manifest("scardroy") if rel.startswith("s2tiles/")]
        held = unpack("scardroy", "osm.json", "osm_water_wide.json", *tiles)
        return {rel: held[rel] for rel in ("osm.json", "osm_water_wide.json")}, \
            {rel.split("/")[1]: held[rel] for rel in tiles}
    if site != "x":
        raise ValueError(f"no pinned extracts and tiles for the site {site!r}")
    extracts = {"osm.json": "site-osm-x", "osm_water_wide.json": "site-osm-water-x"}
    return {file: (require(source) / file).read_bytes() for file, source in extracts.items()}, \
        {p.name: p.read_bytes() for p in sorted((require("site-s2-x") / "tiles").iterdir())}


def dem_mosaic(model):
    """The model's heights on GLO-30's lattice of the N57 band from 6 W to 4 W: rows from 58 N southwards every 1",
    columns from 6 W eastwards every 1.5". A height missing anywhere is refused here: the build's spline sampling
    would spread it over the whole local bed."""
    if model == "glo30":
        import rasterio

        bands = []
        for w in (6, 5):
            with rasterio.open(require("site-glo30") / f"Copernicus_DSM_COG_10_N57_00_W00{w}_00_DEM.tif") as ds:
                bands.append(ds.read(1).astype(np.float32))
        out = np.concatenate(bands, axis=1)
    else:
        lon = -6.0 + np.arange(LATTICE[1]) / 2400.0
        out = np.empty(LATTICE, np.float32)
        for r0 in range(0, LATTICE[0], 300):
            lat = 58.0 - np.arange(r0, min(r0 + 300, LATTICE[0])) / 3600.0
            out[r0:r0 + len(lat)] = T.heights_ll(model, lon[None, :], lat[:, None])
    missing = np.count_nonzero(~np.isfinite(out))
    if missing:
        raise ValueError(f"{model}: {missing} heights missing on the lattice")
    return out


def s2_mosaic(tiles):
    """(RGB mosaic, its metadata) of the zoom-14 ones among `tiles`, {"z_x_y.jpg": bytes}, as the original build stored
    s2tiles/mosaic.png."""
    z = 14
    at = [tuple(int(v) for v in name[:-len(".jpg")].split("_")[1:]) for name in tiles if name.startswith(f"{z}_")]
    (x0, y0), (x1, y1) = np.min(at, axis=0).tolist(), np.max(at, axis=0).tolist()
    image = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256, 3), np.uint8)
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            tile = np.asarray(Image.open(io.BytesIO(tiles[f"{z}_{x}_{y}.jpg"])).convert("RGB"))
            image[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = tile
    return image, {"z": z, "x0": x0, "y0": y0, "W": image.shape[1], "H": image.shape[0]}


def stage(site, dem=None):
    """Put the site's inputs in place; the files staged. A record of the stage in progress replaces the stamp first,
    and the stamp is written last, so a stage that fails part-way leaves that record: the build steps refuse to run on
    the mixture (common.site_name), and staging again replaces it."""
    dem = dem or SRC.SITES[site]["dem"]
    if site == "scardroy" and dem != "glo30":
        raise ValueError("Scardroy rebuilds on its original model, GLO-30, only")
    write_atomic(STAMP, (json.dumps({"staging": site, "dem": dem}) + "\n").encode("utf-8"))
    staged = [_write(rel, data) for rel, data in unpack("map-layers").items()]
    shutil.rmtree(ROOT / "s2tiles", ignore_errors=True)
    shutil.rmtree(ROOT / "dem", ignore_errors=True)
    extracts, tiles = extracts_and_tiles(site)
    staged += [_write(rel, data) for rel, data in extracts.items()]
    staged += [_write(f"s2tiles/{name}", data) for name, data in tiles.items() if name.startswith("11_")]
    image, meta = s2_mosaic(tiles)
    Image.fromarray(image).save(ROOT / "s2tiles" / "mosaic.png")
    staged += ["s2tiles/mosaic.png", _write("s2tiles/mosaic.json", json.dumps(meta).encode("utf-8"))]
    (ROOT / "dem").mkdir()
    np.save(ROOT / "dem" / "mosaic.npy", dem_mosaic(dem))
    staged.append("dem/mosaic.npy")
    record = {"site": site, "dem": dem, "files": {rel: sha256(ROOT / rel) for rel in staged}}
    write_atomic(STAMP, (json.dumps(record, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return staged


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("site", choices=sorted(SRC.SITES))
    parser.add_argument("--dem", choices=list(T.MODELS), help="the elevation model (default: the site's)")
    args = parser.parse_args(argv)
    staged = stage(args.site, args.dem)
    print(f"staged {len(staged)} inputs for {args.site}; record in {STAMP.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
