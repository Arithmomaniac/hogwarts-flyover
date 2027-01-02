"""tools.github_runs: which of the reports uploaded to GitHub counts for a suite's key."""
import io
import json
import unittest
from unittest import mock
from urllib.parse import unquote
import zipfile

from tools import github_runs

KEY, STEM = "a1" * 32, "assets+140m-cpu"
REPOSITORY, FORK = 7, 8


class ReportTests(unittest.TestCase):
    def found(self, *uploads):
        """What report() gives when GitHub holds these artifacts: (id, the key its report names, overrides)."""
        held, asked = {}, []
        for number, key, more in uploads:
            file = io.BytesIO()
            with zipfile.ZipFile(file, "w") as z:
                z.writestr("report.json", json.dumps({"key": key, "number": number}))
            held[number] = file.getvalue()
        listing = [{"id": n, "expired": False, "created_at": f"2027-01-0{n}T00:00:00Z",
                    "url": f"https://api.github.com/repos/owner/name/actions/artifacts/{n}",
                    "workflow_run": {"id": 100 + n, "repository_id": REPOSITORY, "head_repository_id": REPOSITORY}, **more}
                   for n, _, more in uploads]

        def api(path):
            asked.append(path)
            return held[int(path.split("/")[-2])] if path.endswith("/zip") else json.dumps({"artifacts": listing}).encode()
        with mock.patch.object(github_runs, "api", api):
            found = github_runs.report(STEM, KEY)
        self.assertEqual(unquote(asked[0].split("name=")[1]), f"{STEM}-{KEY[:16]}")
        self.assertNotIn("+", asked[0])                              # a bare + in an address means a space
        return found and (found[0]["number"], found[1])

    def test_the_newest_report_under_the_key_counts_and_names_its_run(self):
        self.assertEqual(self.found((1, KEY, {}), (3, KEY, {}), (2, KEY, {})), (3, "https://github.com/owner/name/actions/runs/103"))
        self.assertIsNone(self.found())

    def test_a_forks_an_expired_and_another_keys_report_never_count(self):
        fork = {"workflow_run": {"id": 9, "repository_id": REPOSITORY, "head_repository_id": FORK}}
        for why, upload in (("fork", (2, KEY, fork)), ("expired", (2, KEY, {"expired": True})), ("key", (2, KEY[:16] + "0" * 48, {}))):
            with self.subTest(why):
                self.assertIsNone(self.found(upload))
                self.assertEqual(self.found((1, KEY, {}), upload)[0], 1)

    def test_a_refusal_is_an_error_not_an_absent_pass(self):
        with mock.patch.object(github_runs.subprocess, "run", lambda *args, **kwargs: mock.Mock(returncode=1, stderr=b"HTTP 401")):
            with self.assertRaisesRegex(OSError, "HTTP 401"):
                github_runs.report(STEM, KEY)


if __name__ == "__main__":
    unittest.main()
