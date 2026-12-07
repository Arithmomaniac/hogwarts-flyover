"""tools.canon_views and tools.scorecard: a still's camera survives the register's form, the council's verdict and its
agreement with the register follow their rules, a seat's verdicts are refused when they cannot be routed or quote White
Hound's page, and the scorecard page lists every row, links each camera to the flyover and carries no page text. The
scan reads White Hound's pages from the pinned cache, so those tests skip without it."""
import asyncio
import base64
import copy
import json
import pathlib
import re
import sys
import tempfile
import unittest
import urllib.parse
from types import SimpleNamespace
from unittest import mock

from tools import canon, canon_views as V, scorecard
from tools.inputs import Blocked


class StillTests(unittest.TestCase):
    def test_a_still_resolves_to_the_camera_it_was_made_from(self):
        anchor, lake = (-120.5, 340.25), 200.0
        for eye, target in (((10.0, 260.0, 400.0), (-100.0, 230.0, 300.0)),
                            ((-500.0, 205.0, -20.0), (-130.0, 240.0, 330.0)),
                            ((0.0, 900.0, 0.0), (5.0, 210.0, 5.0))):
            still = V.to_still("castle/whole", anchor, lake, eye, target, 15.0, "x", "close")
            got = V.resolve_still(still, anchor, lake)
            for a, b in zip(got[0] + got[1], eye + target):
                self.assertAlmostEqual(a, b, delta=0.05)

    def test_a_dark_assertion_is_shot_at_dusk(self):
        self.assertEqual(V.hour_of({"assertion": "Lamps are lit along the street at night."}, 15.0), V.DUSK)
        self.assertEqual(V.hour_of({"assertion": "The lake lies south of the castle."}, 15.0), 15.0)

    def test_adopted_stills_replace_the_auto_framed_ones_but_not_the_rows_own(self):
        own = {"kind": "still", "by": "user"}
        auto = {"kind": "still", "by": V.AUTO_BY}
        adopted = {"kind": "still", "by": V.ADOPTED_BY.format(arm="suggested")}
        self.assertEqual(V.stills_of({"check": [auto, own]}), [own, auto])
        self.assertEqual(V.stills_of({"check": [auto, adopted, own]}), [own, adopted])

    def test_evening_sunlight_is_shot_with_the_sun_low_not_in_the_dark(self):
        for a in ("Low evening sunlight passes through the open entrance.", "Sunset can appear behind the tree line."):
            self.assertEqual(V.hour_of({"assertion": a}, 15.0), "low sun")
        self.assertEqual(V.hour_of({"assertion": "The windows are lit in the evening."}, 15.0), V.DUSK)


class CouncilTests(unittest.TestCase):
    def test_the_council_agrees_only_when_every_seat_that_can_tell_does(self):
        self.assertEqual(V.council(["holds", "holds"]), "holds")
        self.assertEqual(V.council(["holds", "cannot-tell"]), "holds")
        self.assertEqual(V.council(["holds", "omits"]), "split")
        self.assertEqual(V.council(["cannot-tell", "cannot-tell"]), "cannot-tell")
        self.assertEqual(V.council(["omits", "omits", "holds"]), "omits")

    def test_agreement_with_the_register(self):
        self.assertEqual(V.agreement("holds", "holds"), "agree")
        self.assertEqual(V.agreement("shows", "omits"), "agree-fails")
        self.assertEqual(V.agreement("holds", "omits"), "disagree")
        self.assertEqual(V.agreement("cannot-tell", "holds"), "cannot-tell")
        self.assertEqual(V.agreement("holds", "split"), "register-split")
        self.assertEqual(V.agreement("omits", "holds"), "unseen")
        self.assertEqual(V.agreement("shows", "holds"), "disagree")

    def test_a_seats_verdict_is_the_majority_of_its_runs(self):
        def run(v):
            return {"verdict": {"verdict": v, "confidence": 0.5, "images": [], "reason": v}}
        self.assertEqual(V.majority([run("holds")])["runs"], ["holds"])
        got = V.majority([run("omits"), run("holds"), run("omits")])
        self.assertEqual((got["verdict"], got["runs"]), ("omits", ["omits", "holds", "omits"]))
        self.assertEqual(V.majority([run("omits"), run("holds"), run("cannot-tell")])["verdict"], "cannot-tell")

    def test_what_would_settle_a_row_is_a_camera_if_any_seat_says_so(self):
        self.assertEqual(V.fix([{"view": "no-view"}, {"view": "another-view"}]), "camera")
        self.assertEqual(V.fix([{"view": "no-view"}, {"view": "no-view"}]), "structural")
        self.assertIsNone(V.fix([{"verdict": "cannot-tell"}]))
        got = V.check_verdict({"row": "row-a", "verdict": "cannot-tell", "confidence": 0.5, "images": [],
                               "reason": "Out of frame.", "view": "no-view", "better_views": ["ignored"]},
                              {"row-a"}, {"row-a": []})
        self.assertEqual((got["view"], got["better_views"]), ("no-view", []))

    def test_a_judge_may_suggest_several_cameras_and_an_old_single_one_still_counts(self):
        got = V.check_verdict({"row": "row-a", "verdict": "cannot-tell", "confidence": 0.5, "images": [],
                               "reason": "Out of frame.", "view": "another-view",
                               "better_views": ["From the north at noon.", " ", "From above the lawn."]},
                              {"row-a"}, {"row-a": []})
        self.assertEqual(got["better_views"], ["From the north at noon.", "From above the lawn."])
        runs = [{"verdict": dict(got)}, {"verdict": {"verdict": "cannot-tell", "view": "another-view",
                                                      "better_view": "From the east."}}]
        self.assertEqual(V.majority(runs)["better_views"],
                         ["From the east.", "From the north at noon.", "From above the lawn."])

    def test_a_blocked_or_blank_frame_is_not_shown_and_a_verdict_is_kept_only_for_the_images_it_was_given(self):
        views = {"r": [{"file": "a.png"}, {"file": "b.png", "blocked": True}, {"file": "c.png", "blank": True}]}
        self.assertEqual([im["file"] for im in V.usable(views["r"])], ["a.png"])
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "s.jsonl"
            log.write_text("\n".join(json.dumps({"row": "r", "page_hash": "p", "files": f, "verdict": {}})
                                     for f in (["a.png"], ["a.png", "b.png"], ["a.png"])), encoding="utf-8")
            self.assertEqual(len(V.read_log(log, "p", views)["r"]), 2)
            self.assertEqual(V.read_log(log, "q", views), {})

    def test_judge_log_does_not_count_a_replayed_sample_twice(self):
        views = {"r": [{"file": "a.png"}]}
        records = [{"row": "r", "page_hash": "p", "files": ["a.png"], "sample_id": sample_id,
                    "request_key": "current"}
                   for sample_id in ("same", "same", "other")]
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "s.jsonl"
            log.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
            self.assertEqual(len(V.read_log(log, "p", views, {"r": "current"})["r"]), 2)
            self.assertEqual(V.read_log(log, "p", views, {"r": "changed"}), {})


class JudgeRequestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.shots = self.root / "shots"
        self.shots.mkdir()

    def save_image(self, name="still.png", color=(10, 20, 30), compress_level=1):
        from PIL import Image
        path = self.shots / name
        Image.new("RGB", (3, 2), color).save(path, compress_level=compress_level)
        return path

    def request(self, prompt="judge this", model="model-a", effort="high", schema=None):
        with mock.patch.object(V, "SHOTS", self.shots), \
                mock.patch.object(V, "judge_prompt", return_value=prompt):
            if schema is None:
                return V.judge_request({"id": "row-a"}, [{"file": "still.png"}], model, effort)
            with mock.patch.object(V, "output_schema", return_value=schema):
                return V.judge_request({"id": "row-a"}, [{"file": "still.png"}], model, effort)

    def test_request_key_tracks_full_request_but_not_png_encoding(self):
        self.save_image(compress_level=0)
        original = self.request()
        self.save_image(compress_level=9)
        self.assertEqual(self.request()["key"], original["key"])
        with mock.patch.object(V, "SHOTS", self.shots):
            self.assertEqual(len(V.verified_image_bytes(original["request"], [{"file": "still.png"}])), 1)
        self.assertNotEqual(self.request(prompt="changed prompt")["key"], original["key"])
        self.assertNotEqual(self.request(model="model-b")["key"], original["key"])
        self.assertNotEqual(self.request(effort="low")["key"], original["key"])
        self.assertNotEqual(self.request(schema={"changed": True})["key"], original["key"])
        with mock.patch.object(V, "JUDGE_POLICY_VERSION", V.JUDGE_POLICY_VERSION + 1):
            self.assertNotEqual(self.request()["key"], original["key"])
        self.save_image(color=(10, 20, 31))
        self.assertNotEqual(self.request()["key"], original["key"])
        with mock.patch.object(V, "SHOTS", self.shots), self.assertRaisesRegex(ValueError, "changed"):
            V.verified_image_bytes(original["request"], [{"file": "still.png"}])

    def test_captured_calls_are_reusable_once_per_page_and_fresh_bypasses_them(self):
        request = {"prompt": "same request"}
        key = V.request_key(request)
        verdict = {"verdict": "holds", "confidence": 0.8, "images": ["still.png"], "reason": "Evidence."}
        for sample_id in ("one", "two"):
            V.save_capture(self.root, "seat-a", key, request, {
                "sample_id": sample_id, "row": "row-a", "page_hash": "old-page", "model": "model-a",
                "effort": "high", "verdict": verdict, "retries": 0, "aic": 1.0, "seconds": 2.0,
            })
        self.assertEqual([x["sample_id"] for x in V.read_cached_samples(self.root, "seat-a", key, request)],
                         ["one", "two"])
        self.assertEqual([x["sample_id"] for x in V.read_cached_samples(self.root, "seat-a", key, request, {"one"})],
                         ["two"])
        self.assertEqual(V.read_cached_samples(self.root, "seat-a", key, request, fresh=True), [])
        self.assertEqual(V.read_cached_samples(self.root, "seat-b", key, request), [])

    def test_a_seats_cache_is_under_its_own_name_which_must_be_a_plain_word(self):
        self.assertEqual(V.request_cache_dir(self.root, "astra", "k").relative_to(self.root).parts,
                         (V.REQUEST_CACHE, "astra", "k"))
        with self.assertRaises(ValueError):
            V.request_cache_dir(self.root, "../astra", "k")

    def test_only_a_briefed_arms_judges_are_told_what_the_images_must_show(self):
        row = canon.load(canon.CANON)["rows"][0]
        image = {"file": "a.png", "role": "close", "hour": 15.0}
        self.assertNotIn(V.ACCEPTANCE, V.judge_prompt(row, [image]))
        self.assertIn(V.ACCEPTANCE, V.judge_prompt(row, [dict(image, brief=True)]))
    def test_replay_fills_only_missing_independent_samples_without_a_model_call(self):
        image_path = self.save_image()
        digest, size, mode = V.image_pixels(image_path)
        request = {"prompt": "same request", "images": [
            {"file": "still.png", "pixels_sha256": digest, "size": size, "mode": mode}
        ]}
        key = V.request_key(request)
        verdict = {"verdict": "holds", "confidence": 0.8, "images": ["still.png"], "reason": "Evidence."}
        for sample_id in ("one", "two"):
            V.save_capture(self.root, "seat-a", key, request, {
                "sample_id": sample_id, "row": "row-a", "page_hash": "old-page", "model": "model-a",
                "effort": "high", "verdict": verdict, "retries": 0, "aic": 1.0, "seconds": 2.0,
            })
        rows = [{"id": "row-a"}]
        views = {"row-a": [{"file": "still.png"}]}
        requests = {"row-a": {"key": key, "request": request}}
        written = []

        def record(*args, **kwargs):
            written.append((args, kwargs))

        with mock.patch.object(V, "check_verdict", side_effect=lambda answer, *_: answer), \
                mock.patch.object(V, "SHOTS", self.shots):
            self.assertEqual(V.replay_cached_samples(rows, views, requests, {}, self.root, "seat-a", 3, record), 2)
            self.assertEqual(len(written), 2)
            done = {"row-a": [{"sample_id": x[1]["sample_id"]} for x in written]}
            self.assertEqual(V.replay_cached_samples(rows, views, requests, done, self.root, "seat-a", 3, record), 0)
            self.assertEqual(V.replay_cached_samples(rows, views, requests, {}, self.root, "seat-a", 3, record,
                                                     fresh=True), 0)
        self.assertEqual(len(written), 2)

    def test_a_capture_for_a_different_request_is_rejected(self):
        request = {"prompt": "captured"}
        key = V.request_key(request)
        V.save_capture(self.root, "seat-a", key, request, {
            "sample_id": "one", "row": "row-a", "page_hash": "old-page", "model": "model-a",
            "effort": "high", "verdict": {}, "retries": 0, "aic": 1.0, "seconds": 2.0,
        })
        with self.assertRaises(ValueError):
            V.read_cached_samples(self.root, "seat-a", key, {"prompt": "changed"})

    def test_judge_command_replays_exact_capture_but_fresh_calls_the_judge(self):
        image_path = self.save_image()
        row = {"id": "row-a"}
        images = [{"file": image_path.name}]
        with mock.patch.object(V, "SHOTS", self.shots), mock.patch.object(V, "judge_prompt", return_value="same prompt"):
            request = V.judge_request(row, images, "model-a", "high")
        log_dir, verdict_dir = self.root / "judge", self.root / "verdicts"
        verdict = {"verdict": "holds", "confidence": 0.8, "images": ["still.png"], "reason": "Evidence."}
        V.save_capture(log_dir, "seat-a", request["key"], request["request"], {
            "sample_id": "original-call", "row": "row-a", "page_hash": "old-page", "model": "model-a",
            "effort": "high", "verdict": verdict, "retries": 0, "aic": 1.0, "seconds": 2.0,
        })
        views = {"page_hash": "new-page", "rows": {"row-a": images}}
        views_path = self.root / "views.json"
        views_path.write_text(json.dumps(views), encoding="utf-8")
        args = SimpleNamespace(arm=None, unsettled=False, agreement=None, only=None, sample=None, fresh=False,
                               seat="seat-a", model="model-a", effort="high", runs=1, workers=1, retries=0)

        async def no_model_call(jobs, *_):
            self.assertEqual(jobs, [])
            return []

        async def fresh_model_call(jobs, _views, _model, _effort, _workers, _retries, _requests, record):
            self.assertEqual(jobs, [(row, 1)])
            record("row-a", verdict, 0, 1.0, 2.0)
            return []

        with mock.patch.object(V, "SHOTS", self.shots), \
                mock.patch.object(V, "judge_prompt", return_value="same prompt"), \
                mock.patch.object(V, "place_of", return_value=(views_path, log_dir, verdict_dir)), \
                mock.patch.object(V, "page_tag", return_value="new-page"), \
                mock.patch.object(V, "chosen", return_value=[row]), \
                mock.patch.object(V, "judge_rows", side_effect=no_model_call), \
                mock.patch.object(V, "check_verdict", side_effect=lambda answer, *_: answer), \
                mock.patch.object(canon, "load", return_value={"rows": [row]}), \
                mock.patch.object(canon, "grams"):
            self.assertEqual(V.cmd_judge(args), 0)
            cached = V.read_log(log_dir / "seat-a.jsonl", "new-page", views["rows"],
                                {"row-a": request["key"]})["row-a"]
            self.assertEqual((len(cached), cached[0]["cache_hit"], cached[0]["sample_id"]),
                             (1, True, "original-call"))
            args.fresh = True
            with mock.patch.object(V, "judge_rows", side_effect=fresh_model_call):
                self.assertEqual(V.cmd_judge(args), 0)
            fresh = V.read_log(log_dir / "seat-a.jsonl", "new-page", views["rows"],
                               {"row-a": request["key"]})["row-a"]
            self.assertEqual((len(fresh), fresh[0]["cache_hit"]), (1, False))


class VerdictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            canon.grams()
        except Blocked as e:
            raise unittest.SkipTest(f"blocked: {e}") from e

    rows = {"row-a"}
    views = {"row-a": [{"file": "cam-000000000001.png"}]}

    def verdict(self, **kw):
        return dict({"row": "row-a", "verdict": "holds", "confidence": 0.8, "images": ["cam-000000000001.jpg"],
                     "reason": "The tower's top storey shows open arches."}, **kw)

    def test_a_usable_verdict_is_kept_with_only_its_own_images(self):
        got = V.check_verdict(self.verdict(images=["cam-000000000001.png", "cam-999999999999.png"]), self.rows, self.views)
        self.assertEqual(got["images"], ["cam-000000000001.png"])

    def test_unroutable_verdicts_are_refused(self):
        for bad in (self.verdict(row="row-b"), self.verdict(verdict="pass"), self.verdict(confidence=2),
                    self.verdict(images=["cam-999999999999.png"]), self.verdict(images=[]), self.verdict(reason=" ")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                V.check_verdict(bad, self.rows, self.views)
        V.check_verdict(self.verdict(verdict="cannot-tell", images=[]), self.rows, self.views)

    def quoting(self):
        line = next(x for x in canon.page_lines("wh-grounds") if len(x.split()) > 12 and "[" not in x)
        return self.verdict(reason=" ".join(line.split()[:8]))

    def test_a_reason_quoting_white_hounds_page_is_refused(self):
        with self.assertRaisesRegex(ValueError, "own words"):
            V.check_verdict(self.quoting(), self.rows, self.views)

    def test_a_refused_verdict_is_asked_again_in_the_same_session_until_retries_run_out(self):
        def judge(*answers):
            asked = []

            async def ask(prompt):
                asked.append(prompt)
                return {k: v for k, v in answers[len(asked) - 1].items() if k != "row"}
            return asked, ask
        asked, ask = judge(self.quoting(), self.verdict())
        got, tries = asyncio.run(V.settle(ask, "row-a", "brief", self.rows, self.views, retries=2))
        self.assertEqual((got["verdict"], tries), ("holds", 1))
        self.assertIn("own words", asked[1])
        asked, ask = judge(self.quoting(), self.quoting())
        with self.assertRaises(ValueError):
            asyncio.run(V.settle(ask, "row-a", "brief", self.rows, self.views, retries=1))
        self.assertEqual(len(asked), 2)


class JudgeRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_v2_judge_preserves_isolation_attachments_and_records_runtime_provenance(self):
        case = self
        runtime = object()
        payload = b"verified image bytes"
        image = {"file": "still.png"}
        verdict = {"verdict": "holds", "confidence": 0.8, "images": [image["file"]], "reason": "Open arches are visible."}
        session = SimpleNamespace(
            send_and_wait_typed=mock.AsyncMock(return_value=SimpleNamespace(model_dump=lambda: verdict)),
            disconnect=mock.AsyncMock())
        status = SimpleNamespace(version="test-runtime", protocol_version=4)

        class Client:
            def __init__(self, *, mode, runtime, github):
                case.assertEqual(mode, "empty")
                case.assertIs(runtime, connection.for_spawned_stdio.return_value)
                case.assertTrue(github["use_logged_in_user"])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get_status(self):
                return status

            async def create_session(self, *, model, inference, tools, events):
                case.assertEqual(model, "model-a")
                case.assertEqual(inference["reasoning_effort"], V.EFFORT)
                case.assertEqual(tools["available_tools"], [])
                case.assertTrue(callable(events["on_event"]))
                return session

        connection = SimpleNamespace(for_spawned_stdio=mock.Mock(return_value=runtime))
        sdk = SimpleNamespace(CopilotClient=Client, RuntimeConnection=connection)
        recorded = mock.Mock()
        with mock.patch.dict(sys.modules, {"copilot": sdk}), \
                mock.patch("importlib.metadata.version", return_value="test-sdk"), \
                mock.patch.object(V, "verified_image_bytes", return_value=[payload]), \
                mock.patch.object(V, "verdict_type", return_value=object), \
                mock.patch.object(V, "check_verdict", side_effect=lambda answer, *_: answer):
            failed = await V.judge_rows(
                [({"id": "row-a"}, 1)], {"row-a": [image]}, "model-a", V.EFFORT, 1, 0,
                {"row-a": {"request": {}, "prompt": "Inspect the arches."}}, recorded)
        self.assertEqual(failed, [])
        connection.for_spawned_stdio.assert_called_once()
        self.assertEqual(connection.for_spawned_stdio.call_args.kwargs["base_directory"], str(V.JUDGE_HOME.resolve()))
        attachments = session.send_and_wait_typed.call_args.kwargs["attachments"]
        self.assertEqual(base64.b64decode(attachments[0]["data"]), payload)
        self.assertEqual(attachments[0]["displayName"], image["file"])
        session.disconnect.assert_awaited_once()
        execution = recorded.call_args.kwargs["execution"]
        self.assertEqual(execution["runtime_version"], status.version)
        self.assertEqual(execution["protocol_version"], status.protocol_version)
        self.assertEqual(execution["sdk_version"], "test-sdk")


class SightingTests(unittest.TestCase):
    # a camera at the origin looking north (+z), rotation the identity: [u, v, 1] @ I points along +z
    view = {"pos": [0.0, 0.0, 0.0], "res": [200, 100], "rot": [1, 0, 0, 0, 1, 0, 0, 0, 1], "tanH": 0.5, "jit": [0, 0]}

    def samples(self, t, m=1):
        return [(x, y, t, m) for y in range(2, 100, 4) for x in range(2, 200, 4)]

    def test_a_point_ahead_projects_to_the_centre_and_one_behind_is_out_of_frame(self):
        x, y, d = V.project(self.view, (0.0, 0.0, 50.0))
        self.assertAlmostEqual(x, 0.5, delta=0.01)
        self.assertAlmostEqual(y, 0.5, delta=0.01)
        self.assertEqual(V.sighting(self.view, self.samples(60.0), (0.0, 0.0, -50.0))[0], "out of frame")

    def test_a_point_is_hidden_only_when_its_ray_ends_well_short_of_it(self):
        self.assertEqual(V.sighting(self.view, self.samples(45.0), (0.0, 0.0, 50.0), 5.0)[0], "visible")
        self.assertEqual(V.sighting(self.view, self.samples(10.0), (0.0, 0.0, 50.0), 5.0)[0], "hidden")
        self.assertEqual(V.sighting(self.view, self.samples(10.0, m=0), (0.0, 0.0, 50.0))[0], "visible")


class MeasuredOnlyTests(unittest.TestCase):
    def test_what_lies_under_the_lake_is_measured_only(self):
        for a in ("Beds of pale-green plants grow beneath the lake.", "The lakebed is muddy.", "A submerged log lies there."):
            self.assertTrue(V.UNDERWATER.search(a), a)
        self.assertFalse(V.UNDERWATER.search("The lake lies south of the castle."))


class TrustworthyTests(unittest.TestCase):
    def test_a_verdict_is_trustworthy_only_when_every_seat_commits_to_it_and_none_wavers(self):
        from tools import canon_arms
        holds = {"verdict": "holds", "runs": ["holds"] * 3}
        self.assertTrue(canon_arms.trustworthy([holds, holds]))
        self.assertFalse(canon_arms.trustworthy([holds, {"verdict": "cannot-tell"}]))
        self.assertFalse(canon_arms.trustworthy([holds, {"verdict": "holds", "runs": ["holds", "omits", "holds"]}]))
        self.assertFalse(canon_arms.trustworthy([holds, {"verdict": "omits"}]))


class ScorecardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = canon.load(canon.CANON)
        row = cls.doc["rows"][0]
        cls.card = {"page_hash": "aaaaaaaaaaaa", "seats": [{"seat": "s1", "model": "m1"}], "rows": {row["id"]: {
            "views": [{"eye": [1.5, 300.0, -2.25], "at": [0.0, 250.0, 10.0], "hour": 21.5, "role": "close",
                       "look_for": "x"}],
            "seats": {"s1": {"verdict": "holds", "confidence": 0.9, "images": [], "reason": "y"}},
            "council": "holds", "register": "holds", "agreement": "agree"}}}

    def data(self, text):
        return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)[1])

    def test_every_row_is_listed_and_a_camera_links_to_the_flyover(self):
        text = scorecard.render(self.doc, self.card, "aaaaaaaaaaaa")
        data = self.data(text)
        self.assertEqual([r["id"] for r in data["rows"]], [r["id"] for r in self.doc["rows"]])
        q = urllib.parse.parse_qs(data["rows"][0]["views"][0]["query"][1:])
        self.assertEqual(q["eye"], ["1.5,300,-2.25"])
        self.assertEqual(q["at"], ["0,250,10"])
        self.assertEqual(q["tod"], ["21.5"])
        self.assertNotIn("Cameras and verdicts may be out of date", text)

    def test_a_scorecard_of_another_page_shows_the_stale_banner(self):
        self.assertIn("Cameras and verdicts may be out of date", scorecard.render(self.doc, self.card, "bbbbbbbbbbbb"))

    def test_the_page_carries_no_white_hound_text(self):
        try:
            canon.grams()
        except Blocked as e:
            self.skipTest(f"blocked: {e}")
        data = self.data(scorecard.render(self.doc, self.card, "aaaaaaaaaaaa"))
        rep = canon.Report()
        canon.scan_text(copy.deepcopy(data), "scorecard", rep)
        self.assertEqual(rep.fails, [])


if __name__ == "__main__":
    unittest.main()
