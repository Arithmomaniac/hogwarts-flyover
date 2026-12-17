# /// script
# requires-python = ">=3.10"
# dependencies = ["astropy>=6"]
# ///
"""The night sky's reference positions (src/test_render_sky.py REFERENCE): the altitude and azimuth of the test's stars
as astropy computes them, independently of the page, for the castle's site (castle_ll in build/data.js) at the test's
hours on 1 September 1991 (BST, an hour ahead of UTC), from the stars' J2000 places in src/stars.json and without
refraction, which the page leaves out. The azimuth runs from north through east, -180 to 180 degrees, so that none reads
as a height written out (src/test_assets_datum.py). astropy is not among the repository's packages, so run this with uv,
and paste what it prints over REFERENCE:

    uv run --script tools/sky_reference.py
"""
import json
from pathlib import Path
import re
import warnings

import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers

ROOT = Path(__file__).resolve().parents[1]
HOURS = (22.5, 23.5)
STARS = {11767: "Polaris", 54061: "Dubhe", 53910: "Merak", 58001: "Phecda", 59774: "Megrez", 62956: "Alioth",
         65378: "Mizar", 67301: "Alkaid", 3179: "Schedar", 746: "Caph", 4427: "Navi", 6686: "Ruchbah", 8886: "Segin"}


def main():
    iers.conf.auto_download = False                 # 1991 lies within the bundled IERS-B table
    warnings.simplefilter("ignore")
    lat, lon = map(float, re.search(r'"castle_ll":\[([-\d.]+),([-\d.]+)\]',
                                    (ROOT / "build" / "data.js").read_text(encoding="utf-8")).groups())
    rows = {r[0]: r for r in json.loads((ROOT / "src" / "stars.json").read_text(encoding="utf-8"))["stars"]}
    stars = SkyCoord(ra=[rows[h][2] for h in STARS] * u.deg, dec=[rows[h][3] for h in STARS] * u.deg, frame="icrs")
    site = EarthLocation(lat=lat * u.deg, lon=lon * u.deg)
    print(f"REFERENCE_SITE = ({lat!r}, {lon!r})")
    print("REFERENCE = {")
    for hour in HOURS:
        when = Time("1991-09-01 00:00:00", scale="utc") + (hour - 1) * u.hour
        seen = stars.transform_to(AltAz(obstime=when, location=site, pressure=0 * u.hPa))
        print(f"    {hour}: {{")
        for (hip, name), alt, az in zip(STARS.items(), seen.alt.deg, seen.az.deg):
            print(f"        {hip}: ({alt:.4f}, {(az + 180) % 360 - 180:.4f}),   # {name}")
        print("    },")
    print("}")


if __name__ == "__main__":
    main()
