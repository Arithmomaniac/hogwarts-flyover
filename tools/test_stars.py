"""tools.stars: the stars it keeps from the HYG database's rows, the table it writes, and src/stars.json as the pinned
release gives it (checked where this machine has the release in its cache)."""
import json
import unittest

from tools import stars
from tools.inputs import Blocked

BLANK = {"proper": "", "hip": "", "hr": "", "ra": "0", "dec": "0", "mag": "", "ci": "", "comp_primary": ""}
# pairs Hipparcos measured as one star, its magnitude the pair's light, that HYG also lists as Gliese components
MEASURED_AS_ONE = {24608: "Capella", 36850: "Castor", 61941: "Porrima", 84012: "Sabik", 83608: "mu Draconis"}
MIZAR, MIZAR_B = 65378, 5055            # Mizar's Hipparcos number; Mizar B's Bright Star number, a system of its own


def row(**fields):
    return {**BLANK, **fields}


class StarTableTests(unittest.TestCase):
    def test_the_table_keeps_every_star_to_its_limit_but_the_sun_with_its_right_ascension_in_degrees(self):
        polaris = row(hip="11767", hr="424", ra="2.5", dec="89.25", mag="1.97", ci="0.636")
        unnumbered = row(hr="9077", ra="23.5", dec="-1.5", mag=f"{stars.LIMIT:.2f}")
        rows = [row(proper="Sol", ra="1.5", mag="-26.7"), polaris, row(hip="1", mag=f"{stars.LIMIT + 0.01:.2f}"),
                row(hip="2"), unnumbered]
        self.assertEqual(stars.stars(rows), [[11767, 424, 37.5, 89.25, 1.97, 0.636],
                                             [None, 9077, 352.5, -1.5, stars.LIMIT, None]])

    def test_a_companion_in_the_light_of_a_brighter_hipparcos_star_of_its_system_is_left_out(self):
        """Castor B, near Castor, its system's Hipparcos star, which holds the pair's light, is left out. Kept are p
        Eridani B beside its system's fainter Hipparcos star, Mizar B as near Mizar but a system of its own, and gamma
        Leporis B in its Hipparcos star's system but farther from it than DOUBLE. comp_primary names a system."""
        near, far = 0.5 * stars.DOUBLE / 3600, 2 * stars.DOUBLE / 3600
        castor = row(hip="36850", comp_primary="1", ra="7.5", dec="32", mag="1.58")
        castor_b = row(hr="2890", comp_primary="1", ra="7.5", dec=f"{32 + near}", mag="2.85")
        p_eri = row(hip="7751", comp_primary="2", ra="1.5", dec="-56", mag="5.8")
        p_eri_b = row(hr="486", comp_primary="2", ra="1.5", dec=f"{-56 + near}", mag="5.76")
        mizar = row(hip="65378", comp_primary="3", ra="13.5", dec="55", mag="2.23")
        mizar_b = row(hr="5055", comp_primary="4", ra="13.5", dec=f"{55 + near}", mag="3.95")
        gam_lep = row(hip="27072", comp_primary="5", ra="5.75", dec="-22", mag="3.59")
        gam_lep_b = row(hr="1982", comp_primary="5", ra="5.75", dec=f"{-22 + far}", mag="6.13")
        kept = [castor, p_eri, p_eri_b, mizar, mizar_b, gam_lep, gam_lep_b]
        self.assertEqual(stars.stars([castor, castor_b, *kept[1:]]), [stars.stars([r])[0] for r in kept])

    def test_a_pair_hipparcos_measured_as_one_star_is_that_star_alone_in_the_committed_table(self):
        table = json.loads(stars.TABLE.read_text(encoding="utf-8"))["stars"]
        by_hip = {s[0]: s for s in table if s[0]}

        def beside(star):
            return [s[:2] for s in table if s is not star and stars.apart(*s[2:4], *star[2:4]) < stars.DOUBLE]
        for hip, name in MEASURED_AS_ONE.items():
            with self.subTest(name):
                self.assertEqual(beside(by_hip[hip]), [])
        self.assertEqual(beside(by_hip[MIZAR]), [[None, MIZAR_B]])

    def test_the_table_reads_back_as_its_header_and_stars(self):
        entries = [[11767, 424, 37.5, 89.25, 1.97, 0.636], [None, 9077, 352.5, -1.5, 6.28, None]]
        self.assertEqual(json.loads(stars.table(entries)), {**stars.HEADER, "stars": entries})

    def test_the_committed_table_is_the_pinned_releases(self):
        try:
            release = stars.release(fetch=False)
        except Blocked as e:
            raise unittest.SkipTest(f"blocked: {e}") from e
        self.assertEqual(stars.table(stars.build(release)), stars.TABLE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
