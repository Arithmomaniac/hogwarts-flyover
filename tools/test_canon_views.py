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
from typing import Any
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

    def test_adopting_and_reshooting_preserves_six_views_their_exact_pose_and_brief(self):
        from tools import canon_arms
        from tools.inspection import inventory as inv_mod, review, shoot
        anchor, lake = "test-anchor", 200.0
        obj = SimpleNamespace(id=anchor, at=[25, lake, 30], hour=15.0)
        records = [{"eye": [float(i * 35), lake + i * 10, -50.0], "at": [25.0, lake + 1, 30.0],
                    "hour": 15.0, "role": f"view-{i}", "look_for": "The outline.", "brief": True}
                   for i in range(6)]
        for r in records:
            r["file"] = V.camera_file(r["eye"], r["at"], r["hour"])
        original = V.to_still(anchor, (obj.at[0], obj.at[2]), lake, records[0]["eye"], records[0]["at"],
                              15.0, "The outline.", "close")
        own = dict(original, by="earlier manual camera")
        row = {"id": "test-row", "check": [original, own], "object": {"inventory": [anchor]}}
        doc = {"rows": [row]}
        session = SimpleNamespace(named={}, page=SimpleNamespace(evaluate=mock.AsyncMock(
            side_effect=lambda expression, *args: lake if expression == "DATA.meta.lake" else {"el": 0, "az": 90})))
        browser = SimpleNamespace(close=mock.AsyncMock())
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            current, arm = root / "views.json", root / "arm.json"
            current.write_text(json.dumps({"page_hash": "p", "rows": {row["id"]: [dict(records[0], role="close")]}}))
            arm.write_text(json.dumps({"page_hash": "p", "rows": {row["id"]: records}}))
            with mock.patch.object(canon, "load", return_value=doc), mock.patch.object(canon, "dump"), \
                    mock.patch.object(inv_mod, "load", return_value=[obj]), \
                    mock.patch.object(V, "VIEWS", current), mock.patch.object(V, "SHOTS", root / "shots"), \
                    mock.patch.object(V, "place_of", return_value=(arm, root / "logs", root / "verdicts")), \
                    mock.patch.object(V, "PAGE", arm), \
                    mock.patch.object(shoot, "tree_code"), \
                    mock.patch.object(shoot, "open_page", new=mock.AsyncMock(return_value=(browser, session, None, []))), \
                    mock.patch.object(V, "render", new=mock.AsyncMock()), \
                    mock.patch.object(V, "near_share", new=mock.AsyncMock(return_value=0)), \
                    mock.patch.object(review, "blank", return_value=False):
                self.assertEqual(canon_arms.cmd_adopt(SimpleNamespace(name="test-arm")), 0)
                out = asyncio.run(V.shoot_rows(doc, [row], {anchor: obj}, "nvidia", {}, reshoot=True))
            self.assertTrue(own["superseded"])
            self.assertIn(own, row["check"])
            self.assertEqual(len(out[row["id"]]), len(records))
            for expected, actual in zip(records, out[row["id"]]):
                for key in ("eye", "at", "hour", "file", "brief"):
                    self.assertEqual(actual.get(key), expected[key], key)


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_crashed_capture_does_not_replace_an_existing_good_frame(self):
        import io
        from PIL import Image
        image = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(image, format="PNG")
        async def screenshot(**kwargs):
            if kwargs.get("path"):
                pathlib.Path(kwargs["path"]).write_bytes(image.getvalue())
            return image.getvalue()
        session = SimpleNamespace(
            settle=mock.AsyncMock(),
            page=SimpleNamespace(evaluate=mock.AsyncMock(side_effect=[1, [False, "context lost"]]),
                                 screenshot=mock.AsyncMock(side_effect=screenshot)))
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "frame.png"
            prior = b"previous capture"
            path.write_bytes(prior)
            with self.assertRaises(V.PageCrash):
                await V.render(session, [0, 3, 0], [0, 0, 1], 15, path)
            self.assertEqual(path.read_bytes(), prior)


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
            records.append(dict(records[0], verdict={"verdict": "shows"}))
            log.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
            with self.assertRaises(ValueError):
                V.read_log(log, "p", views, {"r": "current"})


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

    def test_judges_receive_the_accepted_reading_without_historical_results(self):
        row = {"id": "test", "assertion": "The drive climbs.", "reading": {"by": "user", "text": "Net ascent; a dip is allowed."},
               "alternatives": [{"by": "book", "reading": "Climbing without a dip.", "followed": False,
                                 "result": "Earlier measured result.", "why": "Earlier reviewer verdict."}],
               "check": [], "quote": [], "wh": []}
        brief = "\n".join(V.row_brief(row, []))
        self.assertIn(row["reading"]["text"], brief)
        self.assertIn("not followed", brief)
        self.assertNotIn(row["alternatives"][0]["result"], brief)
        self.assertNotIn(row["alternatives"][0]["why"], brief)
        key = V.E.requirement_key(row)
        row["alternatives"][0]["result"] = "Changed historical measurement."
        self.assertEqual(V.E.requirement_key(row), key)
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

        async def fresh_model_call(jobs, _views, _page_hash, _model, _effort, _workers, _retries, _requests, record):
            self.assertEqual(jobs, [(row, 1)])
            self.assertEqual(_page_hash, "new-page")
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

    def test_refresh_assembles_only_exact_evidence_without_a_client_and_preserves_history_on_change(self):
        from tools import canon_evidence as E
        image_path = self.save_image()
        doc = copy.deepcopy(canon.load(canon.CANON))
        doc["rows"] = doc["rows"][:1]
        row, = doc["rows"]
        image = {"file": image_path.name, "eye": [0, 3, 0], "at": [0, 0, 1], "hour": 15,
                 "role": "close", "look_for": "The object's outline."}
        views = {"page_hash": "current-page", "rows": {row["id"]: [image]}}
        views_path, out = self.root / "views.json", self.root / "card.json"
        views_path.write_text(json.dumps(views), encoding="utf-8")
        log_dir, verdict_dir = self.root / "judge", self.root / "verdicts"
        log_dir.mkdir()
        verdict_dir.mkdir()
        answer = {"verdict": "holds", "confidence": 0.8, "reason": "The outline is visible.",
                  "images": [image["file"]], "coverage": E.SUFFICIENT, "missing": [],
                  "observations": [{"image": image["file"], "detail": "The outline is visible."}]}
        with mock.patch.object(V, "SHOTS", self.shots), \
                mock.patch.object(V, "VIEWS", views_path), \
                mock.patch.object(V, "JUDGE_LOG", log_dir), \
                mock.patch.object(V, "VERDICT_DIR", verdict_dir), \
                mock.patch.object(V, "page_tag", return_value=views["page_hash"]), \
                mock.patch.object(canon, "load", return_value=doc), \
                mock.patch.object(V, "judge_client", side_effect=AssertionError("refresh started a runtime")):
            for name, model in E.MODELS.items():
                request = V.judge_request(row, [image], model, V.EFFORT)
                records = [{"row": row["id"], "page_hash": views["page_hash"], "model": model,
                            "request_key": request["key"], "requirement_key": E.requirement_key(row),
                            "sample_id": f"{name}-{i}", "verdict": answer, "files": [image["file"]]}
                           for i in range(E.MIN_SAMPLES)]
                (log_dir / f"{name}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in records), encoding="utf-8")
                (verdict_dir / f"{name}.json").write_text(json.dumps(
                    {"seat": name, "model": model, "page_hash": views["page_hash"], "verdicts": {}}), encoding="utf-8")
            argv = ["refresh", *E.MODELS, "--out", str(out)]
            self.assertEqual(V.main(argv), 0)
            card = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(card["rows"][row["id"]]["assessment"]["outcome"], E.PASS)
            self.assertEqual(scorecard.rows_data(doc, card, views["page_hash"])[0]["assessment"]["outcome"], E.PASS)
            self.save_image(color=(80, 20, 30))
            self.assertEqual(V.main(argv), 0)
            card = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(card["rows"][row["id"]]["assessment"]["reason"], E.STALE)
            self.assertEqual(len(card["rows"][row["id"]]["seats"]["opus"]["evaluation"]["samples"]), E.MIN_SAMPLES)
            self.assertEqual(scorecard.rows_data(doc, card, views["page_hash"])[0]["assessment"]["outcome"], E.UNRESOLVED)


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

    def test_sufficiency_requires_observations_and_all_parts_for_a_pass_but_not_for_a_decisive_failure(self):
        from tools import canon_evidence as E
        image = self.views["row-a"][0]["file"]
        answer = self.verdict(images=[image], coverage=E.SUFFICIENT, missing=[],
                              observations=[{"image": image, "detail": "The roof has a pointed tip."}])
        self.assertEqual(V.check_verdict(answer, self.rows, self.views)["coverage"], E.SUFFICIENT)
        for change in ({"missing": ["The second endpoint."]}, {"coverage": "partial"}, {"observations": []},
                       {"observations": [{"image": "unseen.png", "detail": "A point."}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                V.check_verdict(dict(answer, **change), self.rows, self.views)
        answer.update(verdict="shows", missing=["The second endpoint."])
        self.assertEqual(V.check_verdict(answer, self.rows, self.views)["verdict"], answer["verdict"])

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
                [({"id": "row-a"}, 1)], {"row-a": [image]}, "page-a", "model-a", V.EFFORT, 1, 0,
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

    async def test_no_usable_stills_record_the_current_page_without_calling_a_model(self):
        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get_status(self):
                return SimpleNamespace(version="test-runtime", protocol_version=4)

        recorded = mock.Mock()
        with mock.patch.object(V, "judge_client", return_value=Client()), \
                mock.patch("importlib.metadata.version", return_value="test-sdk"):
            failed = await V.judge_rows(
                [({"id": "row-a"}, 1)], {"row-a": []}, "page-a", "model-a", V.EFFORT, 1, 0,
                {}, recorded)
        self.assertEqual(failed, [])
        self.assertEqual(recorded.call_args.args[0], "row-a")
        self.assertEqual(recorded.call_args.args[1]["code"], V.E.NO_USABLE_STILLS)
        self.assertEqual(recorded.call_args.args[1]["source_page_hash"], "page-a")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        from tools import canon_evidence as E
        self.E = E
        self.row = {"id": "both-ends", "assertion": "The path joins the tower and the hut.",
                    "reading": {"by": "book"}, "holds": True, "check": []}
        self.page = "current-page"
        self.answer = {"verdict": "holds", "coverage": E.SUFFICIENT, "missing": [],
                       "images": ["ends.png"], "observations": [{"image": "ends.png", "detail": "Both ends are visible."}]}
        self.seats = {
            seat: {"evaluation": {"version": E.EVALUATION_VERSION, "requirement_key": E.requirement_key(self.row),
                                  "page_hash": self.page, "model": model, "request_key": E.digest([seat, self.answer]),
                                  "samples": [{"id": f"{seat}-{i}", "verdict": copy.deepcopy(self.answer)}
                                              for i in range(E.MIN_SAMPLES)]}}
            for seat, model in E.MODELS.items()}

    def assessment(self):
        return self.E.assess_images(self.row, self.seats, self.page)

    def test_old_no_stills_sentinels_are_distinguished_from_model_abstentions(self):
        legacy = dict(V.NO_STILL)
        legacy.pop("code")
        self.assertEqual(self.E.seat_state(self.row, legacy, self.page, "model")["reason"],
                         self.E.NO_USABLE_STILLS)
        ordinary = dict(legacy, reason="The image does not show both endpoints.")
        self.assertEqual(self.E.seat_state(self.row, ordinary, self.page, "model")["reason"], self.E.LEGACY)
        current: dict[str, Any] = copy.deepcopy(self.seats["opus"])
        for sample in current["evaluation"]["samples"]:
            sample["verdict"].update(verdict="cannot-tell", coverage="partial",
                                     reason=legacy["reason"], observations=[])
        self.assertEqual(self.E.seat_state(self.row, current, self.page, self.E.MODELS["opus"])["reason"],
                         self.E.INCOMPLETE)

    def test_read_log_normalizes_only_the_known_old_no_stills_sentinel(self):
        legacy = dict(V.NO_STILL)
        legacy.pop("code")
        ordinary = dict(legacy, reason="The image does not show both endpoints.")
        records = [
            {"row": "row-a", "page_hash": self.page, "files": [], "verdict": legacy},
            {"row": "row-b", "page_hash": self.page, "files": [], "verdict": ordinary},
            {"row": "row-c", "page_hash": self.page, "files": ["still.png"], "request_key": "current",
             "sample_id": "current-sample", "verdict": legacy},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "seat.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            got = V.read_log(path, self.page, {"row-a": [], "row-b": [], "row-c": [{"file": "still.png"}]},
                             {"row-a": None, "row-b": None, "row-c": "current"})
        self.assertEqual(got["row-a"][0]["verdict"]["code"], self.E.NO_USABLE_STILLS)
        self.assertNotIn("code", got["row-b"][0]["verdict"])
        self.assertNotIn("code", got["row-c"][0]["verdict"])

    def test_versioned_evaluation_takes_precedence_over_a_no_stills_code(self):
        current: dict[str, Any] = copy.deepcopy(self.seats["opus"])
        current["code"] = self.E.NO_USABLE_STILLS
        self.assertFalse(self.E.is_no_usable_stills(current))

    def test_only_complete_current_repeated_evidence_supports_a_pass(self):
        self.assertEqual(self.assessment()["outcome"], self.E.PASS)
        first = next(iter(self.seats.values()))
        first["evaluation"]["samples"][0]["verdict"]["missing"] = ["The hut is outside the frame."]
        self.assertEqual(self.assessment()["reason"], self.E.INCOMPLETE)
        self.assertEqual(self.assessment()["outcome"], self.E.UNRESOLVED)

    def test_a_current_contradiction_can_fail_a_historical_pass(self):
        for seat in self.seats.values():
            for sample in seat["evaluation"]["samples"]:
                sample["verdict"]["verdict"] = "shows"
        self.assertEqual(self.assessment()["outcome"], self.E.FAIL)

    def test_abstention_disagreement_and_duplicate_samples_do_not_confirm_a_pass(self):
        original = copy.deepcopy(self.seats)
        first = next(iter(self.seats))
        for verdict, coverage, reason in (
                ("cannot-tell", "partial", self.E.INCOMPLETE),
                ("shows", self.E.SUFFICIENT, self.E.CONFLICT)):
            self.seats = copy.deepcopy(original)
            for sample in self.seats[first]["evaluation"]["samples"]:
                sample["verdict"].update(verdict=verdict, coverage=coverage)
            self.assertEqual(self.assessment()["reason"], reason)
        self.seats = copy.deepcopy(original)
        sample = self.seats[first]["evaluation"]["samples"][0]
        self.seats[first]["evaluation"]["samples"] = [sample] * self.E.MIN_SAMPLES
        self.assertEqual(self.assessment()["reason"], self.E.TOO_FEW)

    def test_new_requirements_and_scene_versions_stale_evidence_but_history_and_cameras_do_not(self):
        key = self.E.requirement_key(self.row)
        self.row.update(holds=False, note="An earlier review changed.", check=[{"kind": "still"}])
        self.assertEqual(self.E.requirement_key(self.row), key)
        self.assertEqual(self.assessment()["outcome"], self.E.PASS)
        self.row["reading"]["by"] = "a different accepted reading"
        self.assertEqual(self.assessment()["reason"], self.E.STALE)
        self.row["reading"]["by"] = "book"
        self.page = "new-page"
        self.assertEqual(self.assessment()["reason"], self.E.STALE)

    def test_legacy_verdict_from_another_scene_is_stale(self):
        self.seats = {name: {"verdict": "holds", "source_page_hash": "old-page"} for name in self.E.MODELS}
        self.assertEqual(self.assessment()["reason"], self.E.STALE)

    def test_underwater_word_and_historical_agreement_do_not_supply_measurements(self):
        self.row["assertion"] = "The lakebed is muddy."
        self.seats = {name: {"verdict": "holds", "runs": ["holds"] * 3} for name in self.E.MODELS}
        self.assertEqual(self.assessment()["outcome"], self.E.UNRESOLVED)
        self.assertEqual(self.assessment()["reason"], self.E.LEGACY)

    def test_current_observations_must_cite_the_samples_images(self):
        sample = next(iter(self.seats.values()))["evaluation"]["samples"][0]["verdict"]
        sample["observations"][0]["image"] = "unattached.png"
        with self.assertRaises(ValueError):
            self.assessment()

    def test_an_inspected_coverage_gap_blocks_only_the_reviewed_evidence(self):
        review = {"version": 1, "evidence_key": self.E.image_review_key(self.row, self.seats, self.page),
                  "reason": "The endpoint is not in the supplied views.", "by": "Copilot image audit"}
        result = self.E.assess_images(self.row, self.seats, self.page, review)
        self.assertEqual(result["outcome"], self.E.UNRESOLVED)
        self.assertEqual(result["reason"], self.E.INCOMPLETE)
        next(iter(self.seats.values()))["evaluation"]["request_key"] = "new-views"
        result = self.E.assess_images(self.row, self.seats, self.page, review)
        self.assertFalse(result["image_review_current"])
        self.assertEqual(result["outcome"], self.E.PASS)


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.E = V.E
        self.rows = {r["id"]: r for r in canon.load(canon.CANON)["rows"]}
        self.page = "current-page"
        self.inputs = {"source": "current-hash"}

    def record(self, procedure):
        policy = self.E.MEASUREMENTS[procedure]
        row = self.rows[policy["row"]]
        values = {name: 0.0 for name in policy["values"]}
        values[policy["metric"]] = policy["minimum_m"] + 2 * policy["uncertainty_m"]
        record = {"version": self.E.MEASUREMENT_VERSION, "procedure": procedure, "row": row["id"],
                  "requirement_key": self.E.measurement_key(row), "page_hash": self.page,
                  "inputs": copy.deepcopy(self.inputs), "observed": values, "units": "m"}
        return row, record, policy

    def assess(self, row, record, seats=None):
        return self.E.assess(row, seats or {}, self.page, record, self.inputs)

    def test_shell_measurement_respects_the_bound_and_uncertainty(self):
        row, record, policy = self.record(self.E.HUT_MEASUREMENT)
        for offset, result in ((2, self.E.PASS), (0, self.E.UNRESOLVED), (-2, self.E.FAIL)):
            record["observed"][policy["metric"]] = policy["minimum_m"] + offset * policy["uncertainty_m"]
            self.assertEqual(self.assess(row, record)["outcome"], result)
        record["units"] = "ft"
        with self.assertRaises(ValueError):
            self.assess(row, record)

    def test_requirement_procedure_and_input_changes_invalidate_measurements(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        self.assertEqual(self.assess(row, record)["outcome"], self.E.PASS)
        for name, value in (("page_hash", "old"), ("inputs", {"source": "old"}),
                            ("requirement_key", "old")):
            changed = dict(record, **{name: value})
            self.assertEqual(self.assess(row, changed)["reason"], self.E.STALE)
        row["check"][1]["result"] = "A revised historical annotation."
        self.assertEqual(self.assess(row, record)["outcome"], self.E.PASS)
        row["check"][1]["expect"] = "A new condition not covered by this procedure."
        record["requirement_key"] = self.E.measurement_key(row)
        self.assertEqual(self.assess(row, record)["reason"], self.E.STALE)

    def test_net_rise_does_not_prove_a_walkable_route(self):
        row, record, _ = self.record(self.E.RISE_MEASUREMENT)
        result = self.assess(row, record)
        self.assertEqual(result["outcome"], self.E.UNRESOLVED)
        self.assertEqual(result["reason"], self.E.PARTIAL_MEASUREMENT)

    def test_public_reader_rechecks_measurements_instead_of_trusting_the_saved_result(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        card = {"version": self.E.VERSION, "page_hash": self.page,
                "rows": {row["id"]: {"measurement": record, "assessment": {"outcome": self.E.PASS}}}}
        with mock.patch.object(self.E, "measurement_inputs", return_value=self.inputs):
            current = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(current["assessment"]["outcome"], self.E.PASS)
            self.inputs["source"] = "changed"
            stale = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(stale["assessment"]["outcome"], self.E.UNRESOLVED)
            self.assertEqual(stale["assessment"]["reason"], self.E.STALE)

    def test_a_measurement_cannot_override_a_conflicting_supported_image_result(self):
        row, record, policy = self.record(self.E.HUT_MEASUREMENT)
        record["observed"][policy["metric"]] = policy["minimum_m"] - 2 * policy["uncertainty_m"]
        answer = {"verdict": "holds", "coverage": self.E.SUFFICIENT, "missing": [],
                  "images": ["hut.png"], "observations": [{"image": "hut.png", "detail": "The shell."}]}
        seats = {name: {"evaluation": {
            "version": self.E.EVALUATION_VERSION, "requirement_key": self.E.requirement_key(row),
            "page_hash": self.page, "model": model, "request_key": "request",
            "samples": [{"id": f"{name}-{i}", "verdict": answer} for i in range(self.E.MIN_SAMPLES)]}}
                 for name, model in self.E.MODELS.items()}
        result = self.assess(row, record, seats)
        self.assertEqual(result["outcome"], self.E.UNRESOLVED)
        self.assertEqual(result["reason"], self.E.CONFLICT)
        camera = {"eye": [1, 2, 3], "at": [4, 5, 6], "hour": 12}
        stored = {"measurement": record, "seats": seats, "views": [camera]}
        card = {"rows": {row["id"]: stored}}
        with mock.patch.object(self.E, "measurement_inputs", return_value=self.inputs):
            public = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(public["method"], result["route"])
            self.assertTrue(public["uses_images"])
            record["observed"][policy["metric"]] = policy["minimum_m"]
            image_only = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(image_only["method"], self.E.assess_images(row, seats, self.page)["route"])
            self.assertEqual(image_only["display_result"], self.E.PASS)
            self.assertTrue(image_only["uses_images"])
            stored["seats"] = {}
            partial = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertNotEqual(partial["method"], image_only["method"])
            self.assertEqual(partial["method"], self.assess(row, record)["route"])
            self.assertEqual(partial["display_result"], self.E.UNRESOLVED)
            self.assertFalse(partial["uses_images"])
            self.assertEqual(partial["views"], public["views"])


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

    def test_historical_verdicts_do_not_become_current_evidence_assessments(self):
        row = scorecard.rows_data(self.doc, self.card)[0]
        self.assertIn("assessment", row)
        from tools import canon_evidence as E
        self.assertEqual(row["assessment"]["outcome"], E.UNRESOLVED)

    def earlier_card(self):
        card = copy.deepcopy(self.card)
        card["seats"] = [{"seat": name, "model": model} for name, model in V.E.MODELS.items()]
        stored = card["rows"][self.doc["rows"][0]["id"]]
        verdict = stored["seats"].pop("s1")
        stored["seats"] = {name: copy.deepcopy(verdict) for name in V.E.MODELS}
        return card

    def test_retained_image_evidence_is_pending_recheck_not_a_failed_recheck(self):
        card = self.earlier_card()
        doc = {"rows": [self.doc["rows"][0]]}
        text = scorecard.render(doc, card, card["page_hash"])
        row = self.data(text)["rows"][0]
        stored = card["rows"][row["id"]]
        self.assertEqual(row["assessment"]["outcome"], V.E.UNRESOLVED)
        self.assertEqual(row["display_result"], scorecard.NOT_RECHECKED)
        self.assertEqual(row["image_agreement"], scorecard.BOTH_PASS)
        self.assertEqual(row["seats"], stored["seats"])
        self.assertEqual([{k: v for k, v in view.items() if k != "query"} for view in row["views"]], stored["views"])
        self.assertIn(f'{scorecard.RESULT_LABELS[scorecard.NOT_RECHECKED]}: 1', text)
        self.assertIn(f'{scorecard.RESULT_LABELS[V.E.UNRESOLVED]}: 0', text)
        self.assertIn(f'{scorecard.IMAGE_LABELS[scorecard.BOTH_PASS]}: 1', text)

    def test_pending_recheck_does_not_hide_changed_scenes_partial_rechecks_or_errors(self):
        card = self.earlier_card()
        doc = {"rows": [self.doc["rows"][0]]}
        changed_scene = scorecard.rows_data(doc, card, "changed-page")[0]
        self.assertEqual(changed_scene["display_result"], V.E.UNRESOLVED)
        for reason in (V.E.INCOMPLETE, V.E.ERROR, V.E.STALE):
            with self.subTest(reason=reason):
                assessment = {"outcome": V.E.UNRESOLVED, "route": "images", "reason": reason,
                              "seats": {"opus": {"reason": reason}, "astra": {"reason": V.E.LEGACY}}}
                with mock.patch.object(V.E, "assess", return_value=assessment):
                    row = scorecard.rows_data(doc, card, card["page_hash"])[0]
                self.assertEqual(row["display_result"], V.E.UNRESOLVED)
        card["rows"][doc["rows"][0]["id"]]["errors"] = [{"code": V.E.ERROR, "detail": "Unavailable."}]
        row = scorecard.rows_data(doc, card, card["page_hash"])[0]
        self.assertEqual(row["display_result"], V.E.UNRESOLVED)

    def test_method_filter_distinguishes_an_earlier_image_review_from_a_camera_without_a_review(self):
        doc = {"rows": self.doc["rows"][:2]}
        card = self.earlier_card()
        old = card["rows"][doc["rows"][0]["id"]]
        card["rows"][doc["rows"][1]["id"]] = {"views": old["views"]}
        page = scorecard.render(doc, card, card["page_hash"])
        earlier, camera_only = self.data(page)["rows"]
        self.assertEqual(earlier["method"], scorecard.HISTORICAL_IMAGES)
        self.assertEqual(earlier["display_result"], scorecard.NOT_RECHECKED)
        self.assertFalse(earlier["uses_images"])
        self.assertEqual(camera_only["method"], scorecard.NO_METHOD)
        self.assertFalse(camera_only["uses_images"])
        self.assertEqual(camera_only["display_result"], V.E.UNRESOLVED)
        options = re.search(r'<select id="f-method">(.*?)</select>', page, re.DOTALL)
        assert options is not None
        options = options[1]
        self.assertEqual(re.findall(r'value="([^"]*)"', options), ["", earlier["method"], camera_only["method"]])

    def test_no_usable_stills_are_not_reported_as_an_image_review(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        card["rows"][row["id"]] = {
            "views": card["rows"][row["id"]]["views"],
            "seats": {name: dict(V.NO_STILL, source_page_hash=page) for name in V.E.MODELS},
        }
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertEqual(result["assessment"]["reason"], V.E.NO_USABLE_STILLS)
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertFalse(result["uses_images"])
        self.assertEqual(result["image_agreement"], scorecard.ABSTAINS)
        page_html = scorecard.render({"rows": [row]}, card, page)
        self.assertIn(scorecard.IMAGE_LABELS[scorecard.ABSTAINS], page_html)
        self.assertIn('"no_usable_stills": "no-usable-stills"', page_html)
        stale = scorecard.rows_data({"rows": [row]}, card, "changed-page")[0]
        self.assertEqual(stale["assessment"]["reason"], V.E.STALE)

    def test_legacy_no_stills_are_not_rechecked_or_shown_as_model_reviews(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        old_no_still = dict(V.NO_STILL)
        old_no_still.pop("code")
        old_no_still["source_page_hash"] = page
        card["rows"][row["id"]]["seats"] = {name: dict(old_no_still) for name in V.E.MODELS}
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["assessment"]["reason"], V.E.NO_USABLE_STILLS)
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertFalse(result["uses_images"])
        self.assertTrue(all(v["code"] == V.E.NO_USABLE_STILLS for v in result["seats"].values()))

    def test_stale_only_image_records_do_not_enable_the_live_pane(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        for verdict in card["rows"][row["id"]]["seats"].values():
            verdict["source_page_hash"] = "older-page"
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["assessment"]["reason"], V.E.STALE)
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)
        self.assertFalse(result["uses_images"])
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)

    def test_no_stills_without_a_model_review_never_get_an_image_method(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        record = dict(V.NO_STILL, source_page_hash="older-page")
        card["rows"][row["id"]]["seats"] = {name: dict(record) for name in V.E.MODELS}
        stale = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(stale["method"], scorecard.NO_METHOD)
        self.assertFalse(stale["uses_images"])

        card["rows"][row["id"]]["seats"] = {"opus": dict(V.NO_STILL, source_page_hash=page)}
        card["rows"][row["id"]]["errors"] = [{"code": V.E.ERROR, "detail": "Unavailable."}]
        failed = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(failed["method"], scorecard.NO_METHOD)
        self.assertEqual(failed["assessment"]["reason"], V.E.ERROR)
        self.assertFalse(failed["uses_images"])

    def test_configured_alias_seats_classify_stale_reviews_as_history(self):
        row = self.doc["rows"][0]
        card: dict[str, Any] = copy.deepcopy(self.card)
        card["seats"] = [
            {"seat": "s1", "model": V.E.MODELS["opus"]},
            {"seat": "s2", "model": V.E.MODELS["astra"]},
        ]
        card["rows"][row["id"]]["seats"] = {
            "s1": {"verdict": "holds", "source_page_hash": "older-page"},
            "s2": {"verdict": "holds", "source_page_hash": "older-page"},
        }
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)
        self.assertFalse(result["uses_images"])
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.STALE)
        self.assertIn("Object.values(x.displayed_seats)", scorecard.SCRIPT)

    def test_unversioned_model_response_with_a_still_is_not_mislabeled_as_skipped(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        response = dict(V.NO_STILL)
        response.pop("code")
        response["view"] = "no-view"
        record = {"row": row["id"], "page_hash": page, "files": ["still.png"], "verdict": response}
        views = {row["id"]: [{"file": "still.png"}]}
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "seat.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            run = V.read_log(path, page, views)[row["id"]][0]
        summary = V.majority([run])
        card["rows"][row["id"]]["seats"]["opus"] = summary
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(summary["files"], ["still.png"])
        self.assertFalse(V.E.is_no_usable_stills(summary))
        self.assertNotEqual(result["seats"]["opus"].get("code"), V.E.NO_USABLE_STILLS)
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)

    def test_configured_current_and_stale_seats_keep_their_own_states(self):
        row = self.doc["rows"][0]
        card: dict[str, Any] = copy.deepcopy(self.card)
        page = card["page_hash"]
        models = [V.E.MODELS["opus"], V.E.MODELS["astra"]]
        card["seats"] = [{"seat": name, "model": model}
                         for name, model in zip(("s1", "s2"), models)]
        answer = {"verdict": "cannot-tell", "coverage": V.E.COVERAGE[1],
                  "missing": ["The required feature."], "images": ["still.png"], "observations": []}
        evaluation = {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row),
            "page_hash": page, "model": models[0], "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"] = {
            "s1": {"verdict": "cannot-tell", "evaluation": evaluation},
            "s2": {"verdict": "holds", "source_page_hash": "older-page"},
        }
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["assessment"]["seats"]["opus"]["reason"], V.E.MISSING)
        self.assertEqual(result["assessment"]["seats"]["astra"]["reason"], V.E.MISSING)
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.INCOMPLETE)
        self.assertEqual(result["displayed_seats"]["s2"]["reason"], V.E.STALE)
        self.assertEqual(result["method"], result["assessment"]["route"])
        self.assertTrue(result["uses_images"])
        self.assertFalse(result["displayed_seats"]["s1"]["used_for_result"])
        self.assertIn("x.displayed_seats[n]?.samples", scorecard.SCRIPT)

    def test_alias_errors_do_not_override_the_required_assessment(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        card["seats"] = [{"seat": "s1", "model": V.E.MODELS["opus"]}]
        card["rows"][row["id"]]["errors"] = [{"seat": "s1", "code": V.E.ERROR, "detail": "Alias failed."}]
        seat_models = {seat["seat"]: seat["model"] for seat in card["seats"]}
        self.assertFalse(V.E.has_required_model_error(card["rows"][row["id"]]["errors"], seat_models))
        alias_result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(alias_result["display_result"], scorecard.NOT_RECHECKED)
        self.assertEqual(alias_result["assessment"]["reason"], V.E.LEGACY)
        self.assertEqual(alias_result["errors"][0]["seat"], "s1")

        card["seats"] = [{"seat": name, "model": model} for name, model in V.E.MODELS.items()]
        card["rows"][row["id"]]["errors"] = [{"seat": "opus", "code": V.E.ERROR, "detail": "Model failed."}]
        seat_models = {seat["seat"]: seat["model"] for seat in card["seats"]}
        self.assertTrue(V.E.has_required_model_error(card["rows"][row["id"]]["errors"], seat_models))
        required_result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(required_result["assessment"]["reason"], V.E.ERROR)

    def test_not_rechecked_current_alias_keeps_details_without_enabling_live_pane(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        model = V.E.MODELS["opus"]
        card["seats"] = [{"seat": "s1", "model": model}]
        answer = {"verdict": "cannot-tell", "coverage": V.E.COVERAGE[1],
                  "missing": ["The required feature."], "images": ["still.png"], "observations": []}
        evaluation = {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"]["s1"] = {"verdict": "cannot-tell", "evaluation": evaluation}
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["display_result"], scorecard.NOT_RECHECKED)
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)
        self.assertFalse(result["uses_images"])
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.INCOMPLETE)
        self.assertFalse(result["displayed_seats"]["s1"]["used_for_result"])
        self.assertTrue(result["views"])

    def test_measurement_only_rows_do_not_mark_image_seats_as_used(self):
        card = json.loads(scorecard.SCORECARD.read_text(encoding="utf-8"))
        rows = scorecard.rows_data(canon.load(canon.CANON), card, scorecard.page_hash(scorecard.PAGE))
        measurement_ids = {policy["row"] for policy in V.E.MEASUREMENTS.values()}
        measurement_rows = [row for row in rows if row["id"] in measurement_ids]
        self.assertTrue(measurement_rows)
        for row in measurement_rows:
            self.assertFalse(row["uses_images"])
            self.assertTrue(all(not seat["used_for_result"] for seat in row["displayed_seats"].values()))

    def test_only_current_required_image_seats_are_marked_used(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        model = V.E.MODELS["opus"]
        card["seats"] = [{"seat": name, "model": seat_model}
                         for name, seat_model in V.E.MODELS.items()]
        answer = {"verdict": "cannot-tell", "coverage": V.E.COVERAGE[1],
                  "missing": ["The required feature."], "images": ["still.png"], "observations": []}
        evaluation = {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"]["opus"] = {"verdict": "cannot-tell", "evaluation": evaluation}
        card["rows"][row["id"]]["seats"].pop("astra", None)
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertTrue(result["uses_images"])
        self.assertEqual(result["displayed_seats"]["opus"]["reason"], V.E.INCOMPLETE)
        self.assertEqual(result["displayed_seats"]["astra"]["reason"], V.E.MISSING)
        self.assertTrue(result["displayed_seats"]["opus"]["used_for_result"])
        self.assertFalse(result["displayed_seats"]["astra"]["used_for_result"])

    def test_sufficient_single_seat_detail_uses_reviewer_specific_reason(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        model = V.E.MODELS["opus"]
        card["seats"] = [{"seat": "s1", "model": model}]
        answer = {"verdict": "holds", "coverage": V.E.SUFFICIENT, "images": ["still.png"],
                  "observations": [{"image": "still.png", "detail": "The required feature is visible."}]}
        evaluation = {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"]["s1"] = {"verdict": "holds", "evaluation": evaluation}
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["display_result"], scorecard.NOT_RECHECKED)
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.SUFFICIENT)
        self.assertIn("reviewerReason(noReview ? D.no_usable_stills : state?.reason)", scorecard.SCRIPT)
        self.assertIn("reviewerReason(x.displayed_seats[n]?.reason)", scorecard.SCRIPT)

    def test_stale_no_stills_code_is_cleared_when_files_prove_a_call(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        record = dict(V.NO_STILL, files=["still.png"], source_page_hash=page)
        record["code"] = V.E.NO_USABLE_STILLS
        card["rows"][row["id"]]["seats"]["opus"] = record
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertFalse(V.E.is_no_usable_stills(result["seats"]["opus"]))
        self.assertNotEqual(result["seats"]["opus"].get("code"), V.E.NO_USABLE_STILLS)

    def test_current_versioned_evaluation_is_not_hidden_by_a_stale_skip_code(self):
        row = self.doc["rows"][0]
        card: dict[str, Any] = self.earlier_card()
        page = card["page_hash"]
        model = V.E.MODELS["opus"]
        answer = {"verdict": "cannot-tell", "coverage": "partial", "missing": ["The required feature."],
                  "images": ["still.png"], "observations": []}
        evaluation = {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"]["opus"] = dict(
            V.NO_STILL, evaluation=evaluation,
        )
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertNotEqual(result["seats"]["opus"].get("code"), V.E.NO_USABLE_STILLS)
        self.assertEqual(result["assessment"]["seats"]["opus"]["reason"], V.E.INCOMPLETE)
        self.assertEqual(result["method"], V.E.assess_images(row, result["seats"], page)["route"])
        self.assertTrue(result["uses_images"])

    def test_current_no_stills_mixed_with_legacy_is_not_marked_not_rechecked(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        old_no_still = dict(V.NO_STILL, source_page_hash=page)
        old_no_still["code"] = V.E.NO_USABLE_STILLS
        card["rows"][row["id"]]["seats"]["opus"] = old_no_still
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["assessment"]["reason"], V.E.NO_USABLE_STILLS)
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertNotEqual(result["display_result"], scorecard.NOT_RECHECKED)
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)
        self.assertFalse(result["uses_images"])

    def test_image_agreement_uses_the_configured_seats_displayed_in_the_table(self):
        row = self.doc["rows"][0]
        card = copy.deepcopy(self.card)
        card["seats"] = [{"seat": name, "model": name} for name in ("s1", "s2")]
        card["rows"][row["id"]]["seats"] = {
            "s1": {"verdict": "holds"}, "s2": {"verdict": "holds"},
        }
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["image_agreement"], scorecard.BOTH_PASS)
        self.assertEqual(result["method"], scorecard.HISTORICAL_IMAGES)
        rendered = scorecard.render({"rows": [row]}, card, card["page_hash"])
        self.assertIn(f'{scorecard.IMAGE_LABELS[scorecard.BOTH_PASS]}: 1', rendered)
        card["seats"] = []
        hidden_reviewers = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(hidden_reviewers["image_agreement"], scorecard.ABSTAINS)

    def test_stored_image_summary_does_not_drop_abstentions_or_reconcile_with_the_register(self):
        card = self.earlier_card()
        doc = {"rows": self.doc["rows"][:5]}
        template = card["rows"][doc["rows"][0]["id"]]
        pairs = [(("holds", "holds"), scorecard.BOTH_PASS),
                 (("shows", "omits"), scorecard.BOTH_FAIL),
                 (("holds", "shows"), scorecard.DIFFERENT),
                 (("holds", "cannot-tell"), scorecard.ABSTAINS),
                 (("holds", None), scorecard.ABSTAINS)]
        for row, (votes, _) in zip(doc["rows"], pairs):
            stored = copy.deepcopy(template)
            stored["seats"] = {name: dict(template["seats"][name], verdict=vote)
                               for name, vote in zip(V.E.MODELS, votes) if vote is not None}
            card["rows"][row["id"]] = stored
        text = scorecard.render(doc, card, card["page_hash"])
        rows = self.data(text)["rows"]
        self.assertEqual([r["image_agreement"] for r in rows], [expected for _, expected in pairs])
        self.assertIn(f'{scorecard.IMAGE_LABELS[scorecard.ABSTAINS]}: 2', text)

    def test_unknown_scorecard_versions_are_rejected(self):
        with self.assertRaises(ValueError):
            scorecard.render(self.doc, dict(self.card, version=999), self.card["page_hash"])

    def test_results_are_not_historical_agreement_and_execution_errors_remain_distinct(self):
        from tools import canon_evidence as E
        card = copy.deepcopy(self.card)
        card["rows"][self.doc["rows"][0]["id"]]["errors"] = [{"code": E.ERROR, "detail": "Model unavailable."}]
        data = self.data(scorecard.render(self.doc, card, card["page_hash"]))
        self.assertEqual(data["rows"][0]["assessment"]["reason"], E.ERROR)
        text = scorecard.render(self.doc, card, card["page_hash"])
        self.assertNotIn("Register (measured)", text)
        self.assertIn("Historical conclusion", text)
        self.assertNotIn("Each judged every row at least three times", text)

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
