"""tools.stars: the stars it keeps from the HYG database's rows, the table it writes, and src/stars.json as the pinned
release gives it (checked where this machine has the release in its cache)."""
import json
import unittest

from tools import stars
from tools.inputs import Blocked

BLANK = {"proper": "", "hip": "", "hr": "", "ra": "0", "dec": "0", "mag": "", "ci": ""}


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
