"""The night sky's stars: every star in the HYG database to magnitude 6.5, for the page's sky (src/stars.json).

HYG v4.4 (Hipparcos, Yale and Gliese stars, compiled by David Nash, astronexus.com) is licensed CC BY-SA 4.0, and so is
src/stars.json, which this derives from it. The release is downloaded once into the machine cache, checked against its
pinned size and SHA256, and read from there. src/stars.json is committed, like the Blender exports, so building the page
needs no download; run `build` again only to change what it holds.

Hipparcos measured a close pair as one star, its magnitude the pair's light, and HYG lists some such pairs' components
from the Gliese catalogue beside that star (Capella, Castor, Porrima). The table keeps the Hipparcos star alone, so the
pair's light is counted once.

    python -X utf8 -m tools.stars fetch     # download the pinned release unless it is cached, and check it
    python -X utf8 -m tools.stars build     # write src/stars.json from it
"""
import csv
import gzip
import io
import json
import math
import shutil
import sys
import urllib.request

from tools.inputs import Blocked
from tools.paths import ROOT, cache_dir, sha256, write_atomic

RELEASE = "hyg_v44.csv.gz"
URL = ("https://codeberg.org/astronexus/hyg/media/commit/53e3df311869e813ace5f1ad2ec4ce909f13256c/data/hyg/CURRENT/"
       + RELEASE)
SIZE, SHA256 = 13_636_362, "00b349893b9a53106dd488d8371e8d2fa586043e500bb3cdb8bff3931682197d"
AGENT = {"User-Agent": "hogwarts-flyover data build (pinned downloads, low rate)"}
LIMIT = 6.5                     # the faintest V magnitude kept: about the naked eye's limit under a dark sky
DOUBLE = 30.0                   # arcseconds: a component this near its system's Hipparcos star is in that star's light
TABLE = ROOT / "src" / "stars.json"
HEADER = {
    "source": f"HYG database v4.4 ({RELEASE}) by David Nash, https://codeberg.org/astronexus/hyg",
    "licence": "CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/",
    "about": f"every star to V magnitude {LIMIT} but the Sun and the close companions whose light a Hipparcos star's "
             "magnitude already holds: Hipparcos and Yale Bright Star numbers, J2000 right ascension and declination "
             "(degrees), V magnitude and B-V colour index (null where unknown)",
    "columns": ["hip", "hr", "ra", "dec", "mag", "ci"],
}


def release(fetch=True):
    """The pinned release in the machine cache, downloaded and checked first when `fetch` and it is missing."""
    path = cache_dir("sources", "hyg") / RELEASE
    if path.is_file() and path.stat().st_size == SIZE and sha256(path) == SHA256:
        return path
    if not fetch:
        raise Blocked(f"{RELEASE} is not in the cache; run `python -X utf8 -m tools.stars fetch`")
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, headers=AGENT), timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise Blocked(f"could not fetch {URL}: {e}") from e
    if part.stat().st_size != SIZE or sha256(part) != SHA256:
        part.unlink()
        raise Blocked(f"{URL} does not hold the pinned {RELEASE} ({SIZE} bytes, SHA256 {SHA256})")
    part.replace(path)
    return path


def apart(ra1, dec1, ra2, dec2):
    """Arcseconds between two directions, their right ascensions and declinations in degrees."""
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((dec2 - dec1) / 2) ** 2 + math.cos(dec1) * math.cos(dec2) * math.sin((ra2 - ra1) / 2) ** 2
    return math.degrees(2 * math.asin(math.sqrt(h))) * 3600


def stars(rows, limit=LIMIT):
    """[hip, hr, ra, dec, mag, ci] for each of HYG's rows (dicts of its CSV) to magnitude `limit`, in the release's
    order. Left out are the Sun and a row without a Hipparcos number that lies within DOUBLE arcseconds of a brighter
    Hipparcos star of its system (HYG's comp_primary): that star's magnitude is the pair's light. Where the Hipparcos
    star is the fainter (p Eridani), it is one component and the other is kept. HYG gives right ascension in hours;
    the table gives it in degrees."""
    bright = [r for r in rows if r["proper"] != "Sol" and r["mag"] and float(r["mag"]) <= limit]
    systems = {}
    for r in bright:
        if r["hip"] and r["comp_primary"]:
            systems.setdefault(r["comp_primary"], []).append(r)
    place = lambda r: (float(r["ra"]) * 15, float(r["dec"]))
    out = []
    for row in bright:
        if not row["hip"] and any(float(h["mag"]) < float(row["mag"]) and apart(*place(h), *place(row)) < DOUBLE
                                  for h in systems.get(row["comp_primary"], ())):
            continue
        number = lambda k: int(row[k]) if row[k] else None
        out.append([number("hip"), number("hr"), round(float(row["ra"]) * 15, 5), round(float(row["dec"]), 5),
                    round(float(row["mag"]), 2), round(float(row["ci"]), 3) if row["ci"] else None])
    return out


def table(entries):
    """src/stars.json's text: the header's fields, then the stars, one to a line."""
    head = "".join(f" {json.dumps(k)}: {json.dumps(v)},\n" for k, v in HEADER.items())
    rows = ",\n".join("  " + json.dumps(e, separators=(",", ":")) for e in entries)
    return "{\n" + head + ' "stars": [\n' + rows + "\n ]\n}\n"


def build(path):
    """The table's stars from the release at `path`."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return stars(csv.DictReader(io.StringIO(f.read())))


def main(argv):
    try:
        if argv[:1] == ["fetch"]:
            print(release())
            return 0
        if argv[:1] == ["build"]:
            entries = build(release(fetch=False))
            write_atomic(TABLE, table(entries).encode("utf-8"))
            print(f"wrote {TABLE.relative_to(ROOT)}: {len(entries)} stars")
            return 0
    except Blocked as e:
        print(f"blocked: {e}", file=sys.stderr)
        return 3                                 # 3: blocked, as the stage runner reads it
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
