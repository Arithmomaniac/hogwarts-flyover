"""tools.canon_views and tools.scorecard: a still's camera survives the register's form, the council's verdict and its
agreement with the register follow their rules, a seat's verdicts are refused when they cannot be routed or quote White
Hound's page, and the scorecard page lists every row, links each camera to the flyover and carries no page text. The
scan reads White Hound's pages from the pinned cache, so those tests skip without it."""
import asyncio
import base64
import contextlib
import copy
import fnmatch
import html
import io
import json
import math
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


def page_evaluate(lake, water):
    """A fake page.evaluate: the lake datum, the sun, and water(x, z) -> (bed, surface) for canon_views.GROUND_JS."""
    def evaluate(expression, *args):
        if expression == "DATA.meta.lake":
            return lake
        if expression == V.GROUND_JS:
            return list(water(*args[0]))
        return {"el": 0, "az": 90}
    return mock.AsyncMock(side_effect=evaluate)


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

    def test_retired_legacy_still_matches_its_stored_camera_at_its_own_anchor(self):
        from types import SimpleNamespace
        old_anchor = SimpleNamespace(id="old", at=[100.0, 200.0, 50.0])
        current_anchor = SimpleNamespace(id="current", at=[-100.0, 200.0, -50.0])
        eye, target, lake = (140.0, 240.0, 80.0), (105.0, 215.0, 60.0), 200.0
        still = V.to_still("old", (100.0, 50.0), lake, eye, target, 15.0, "x", "close")
        still.pop("eye_offset")
        frame = {"eye": list(eye), "at": list(target), "hour": 15.0, "look_for": "x", "role": "close"}
        inventory = {"old": old_anchor, "current": current_anchor}

        self.assertTrue(V.frame_matches_retired_still(frame, still, inventory, lake))
        self.assertFalse(V.frame_matches_retired_still(dict(frame, hour=16.0), still, inventory, lake))
        self.assertFalse(V.frame_matches_retired_still(
            dict(frame, eye=[eye[0] + 1.0, eye[1], eye[2]]), still, inventory, lake))

    def test_retired_legacy_still_matches_a_camera_resolved_from_its_spherical_pose(self):
        from types import SimpleNamespace
        still = {"anchor": "tower", "target": {"de": 0.0, "dn": 0.0, "h": 61.0}, "bearing": 211.51,
                 "elevation": 12.0, "distance": 111.96, "hour": 15.0}
        anchor = SimpleNamespace(id="tower", at=[-2.24, 284.0, -166.25])
        eye, target = V.resolve_still(still, (anchor.at[0], anchor.at[2]), 284.0)
        frame = {"eye": list(eye), "at": list(target), "hour": still["hour"], "role": "close", "look_for": "x"}

        self.assertEqual(V.to_still("tower", (anchor.at[0], anchor.at[2]), 284.0, frame["eye"], frame["at"],
                                    frame["hour"], frame["look_for"], frame["role"])["distance"], 111.97)
        self.assertTrue(V.frame_matches_retired_still(frame, still, {"tower": anchor}, 284.0))

    def test_lake_level_comes_from_page_data_not_a_camera_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            page = pathlib.Path(d) / "page.html"
            page.write_text('<script>const DATA={"meta":{"lake":284.0}};</script>', encoding="utf-8")
            with mock.patch.object(V, "PAGE", page):
                self.assertEqual(V.lake_level(V.page_tag(page)), 284.0)
                with self.assertRaisesRegex(SystemExit, "not the cameras' page"):
                    V.lake_level("stale-page")

    def test_inventory_positions_load_from_json_without_importing_the_inventory_builder(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "inventory.json"
            path.write_text(json.dumps([{"id": "tower", "at": [1.0, 2.0, 3.0]}]), encoding="utf-8")
            with mock.patch.object(V, "INVENTORY", path):
                self.assertEqual(V.load_inventory_positions(), {"tower": {"at": [1.0, 2.0, 3.0]}})

    def test_a_dark_assertion_is_shot_at_dusk(self):
        self.assertEqual(V.hour_of({"assertion": "Lamps are lit along the street at night."}, 15.0), V.DUSK)
        self.assertEqual(V.hour_of({"assertion": "The lake lies south of the castle."}, 15.0), 15.0)

    def test_adopted_stills_replace_the_auto_framed_ones_but_not_the_rows_own(self):
        own = {"kind": "still", "by": "user"}
        auto = {"kind": "still", "by": V.AUTO_BY}
        adopted = {"kind": "still", "by": V.ADOPTED_BY.format(arm="suggested")}
        self.assertEqual(V.stills_of({"check": [auto, own]}), [own, auto])
        self.assertEqual(V.stills_of({"check": [auto, adopted, own]}), [own, adopted])
        self.assertEqual(V.stills_of({"check": [auto, dict(adopted, superseded=True), own]}), [own, auto])

    def test_a_superseded_auto_framed_still_is_not_shot(self):
        close = {"kind": "still", "by": V.AUTO_BY, "role": "close"}
        context = dict(close, role="context")
        self.assertEqual(V.stills_of({"check": [dict(close, superseded=True), context]}), [context])

    def test_a_still_in_the_lake_is_skipped_and_the_others_are_shot(self):
        from tools.inspection import review, shoot
        anchor, lake = "test-anchor", 200.0
        obj = SimpleNamespace(id=anchor, at=[25, lake, 30], hour=15.0)
        target = (25.0, lake + 1, 30.0)
        dry_eye, wet_eye = (60.0, lake - 40, -50.0), (0.0, lake - 10, 0.0)     # the first over ground below the lake
        waters = {(dry_eye[0], dry_eye[2]): (dry_eye[1] - 5,) * 2, (wet_eye[0], wet_eye[2]): (lake - 30, lake)}
        row = {"id": "test-row", "object": {"inventory": [anchor]},
               "check": [V.to_still(anchor, (obj.at[0], obj.at[2]), lake, eye, target, 15.0, "x", role)
                         for eye, role in ((dry_eye, "dry"), (wet_eye, "wet"))]}
        session = SimpleNamespace(named={}, page=SimpleNamespace(
            evaluate=page_evaluate(lake, lambda x, z: waters[(x, z)])))
        browser = SimpleNamespace(close=mock.AsyncMock())
        render = mock.AsyncMock()
        with tempfile.TemporaryDirectory() as d, mock.patch("playwright.async_api.async_playwright"), \
                mock.patch.object(V, "SHOTS", pathlib.Path(d)), mock.patch.object(V, "PAGE", pathlib.Path(__file__)), \
                mock.patch.object(shoot, "tree_code"), \
                mock.patch.object(shoot, "open_page", new=mock.AsyncMock(return_value=(browser, session, None, []))), \
                mock.patch.object(V, "render", new=render), \
                mock.patch.object(V, "near_share", new=mock.AsyncMock(return_value=0)), \
                mock.patch.object(review, "blank", return_value=False):
            out = asyncio.run(V.shoot_rows({"rows": [row]}, [row], {anchor: obj}, "nvidia", {}))
        self.assertEqual([r["eye"] for r in out[row["id"]]], [list(dry_eye)])
        self.assertEqual([call.args[1] for call in render.await_args_list], [dry_eye])

    def test_adopting_an_arm_does_not_revive_a_retired_still(self):
        from tools import canon_arms
        from tools.inspection import inventory as inv_mod
        anchor, lake = "test-anchor", 200.0
        obj = SimpleNamespace(id=anchor, at=[25, lake, 30], hour=15.0)
        xz, target = (obj.at[0], obj.at[2]), [25.0, lake + 1, 30.0]

        def record(role, eye):
            return {"eye": eye, "at": target, "hour": 15.0, "role": role, "look_for": "x",
                    "file": V.camera_file(eye, target, 15.0)}

        close, wet, dry = (record("close", [60.0, lake + 20, -50.0]), record("wet", [0.0, lake - 10, 0.0]),
                           record("dry", [80.0, lake + 30, -40.0]))
        still = lambda r: V.to_still(anchor, xz, lake, r["eye"], r["at"], r["hour"], r["look_for"], r["role"])
        retired = still(wet) | {"by": V.ADOPTED_BY.format(arm="old-arm"), "superseded": True}
        row = {"id": "test-row", "check": [still(close), retired], "object": {"inventory": [anchor]}}
        lake_row = {"id": "lake-row", "check": [still(close)], "object": {"inventory": [anchor]}}
        arms = {"both": [wet, dry], "retired-only": [wet]}
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            current = root / "views.json"
            current.write_text(json.dumps({"page_hash": "p", "rows": {r["id"]: [close] for r in (row, lake_row)}}))
            for name, records in arms.items():
                (root / f"{name}.json").write_text(json.dumps({"page_hash": "p", "rows": {row["id"]: records}}))
            with mock.patch.object(canon, "load", return_value={"rows": [lake_row, row]}), \
                    mock.patch.object(canon, "dump"), \
                    mock.patch.object(inv_mod, "load", return_value=[obj]), mock.patch.object(V, "VIEWS", current), \
                    mock.patch.object(V, "lake_level", return_value=lake), \
                    mock.patch.object(canon_arms, "page_tag", return_value="p"), \
                    mock.patch.object(V, "place_of", side_effect=lambda n: (root / f"{n}.json", root / n, root)):
                for name in arms:
                    with self.subTest(arm=name):
                        self.assertEqual(canon_arms.cmd_adopt(SimpleNamespace(name=name)), 0)
                        self.assertIn(retired, row["check"])
                        self.assertEqual([s["role"] for s in V.stills_of(row)], [dry["role"]])
                        views = json.loads(current.read_text())["rows"][row["id"]]
                        self.assertEqual([r["file"] for r in views], [dry["file"]])

    def test_adopting_an_arm_from_a_stale_page_is_rejected(self):
        from tools import canon_arms
        row = {"id": "test-row", "check": [], "object": {"inventory": []}}
        doc = {"rows": [row]}
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            current, arm = root / "views.json", root / "arm.json"
            current.write_text(json.dumps({"page_hash": "old-page", "rows": {}}), encoding="utf-8")
            arm.write_text(json.dumps({"page_hash": "old-page", "rows": {}}), encoding="utf-8")
            page = root / "page.html"
            page.write_text('<script>const DATA={"meta":{"lake":284.0}};</script>', encoding="utf-8")
            with mock.patch.object(canon, "load", return_value=doc), \
                    mock.patch.object(V, "VIEWS", current), \
                    mock.patch.object(V, "place_of", return_value=(arm, root / "logs", root / "verdicts")), \
                    mock.patch.object(V, "PAGE", page), \
                    mock.patch("tools.inspection.inventory.load",
                               side_effect=AssertionError("inventory must not load")):
                with self.assertRaisesRegex(SystemExit, "not the cameras' page"):
                    canon_arms.cmd_adopt(SimpleNamespace(name="test-arm"))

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
        session = SimpleNamespace(named={}, page=SimpleNamespace(
            evaluate=page_evaluate(lake, lambda x, z: (lake - 10, lake - 10))))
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
                    mock.patch.object(V, "lake_level", return_value=lake), \
                    mock.patch.object(canon_arms, "page_tag", return_value="p"), \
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


class InWaterTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_an_eye_below_a_water_surface_is_in_water(self):
        lake = 284.0

        def session(bed, surface):
            return SimpleNamespace(page=SimpleNamespace(evaluate=page_evaluate(lake, lambda x, z: (bed, surface))))

        self.assertTrue(await V.in_water(session(lake - 30, lake), (1.0, lake - 10, 3.0)))
        self.assertFalse(await V.in_water(session(lake - 30, lake), (1.0, lake + 1, 3.0)))
        self.assertFalse(await V.in_water(session(lake - 116, lake - 116), (1.0, lake - 112, 3.0)))  # dry, far below
        bank = lake - 0.045         # a planned eye inside a dry bank just below the datum is lifted, not dropped
        self.assertFalse(await V.in_water(session(bank, bank), (1.0, lake - 1, 3.0)))
        pond = lake + 40
        self.assertTrue(await V.in_water(session(pond - 3, pond), (1.0, pond - 2, 3.0)))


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

    def test_judge_arm_excludes_frames_for_retired_stills(self):
        from types import SimpleNamespace
        old_anchor = SimpleNamespace(id="old", at=[100.0, 200.0, 50.0])
        lake_anchor = SimpleNamespace(id="lake", at=[0.0, 200.0, 0.0])
        lake_frame = {"eye": [0.0, 220.0, 10.0], "at": [0.0, 210.0, 0.0], "hour": 15.0,
                      "role": "close", "look_for": "lake"}
        retired_frame = {"eye": [140.0, 240.0, 80.0], "at": [105.0, 215.0, 60.0], "hour": 15.0,
                         "role": "close", "look_for": "x", "file": "retired.png"}
        lake_still = V.to_still("lake", (0.0, 0.0), 200.0, lake_frame["eye"], lake_frame["at"], 15.0,
                                "lake", "close")
        retired_still = V.to_still("old", (100.0, 50.0), 200.0, retired_frame["eye"], retired_frame["at"],
                                   15.0, "x", "close")
        retired_still.pop("eye_offset")
        retired_still.update(by=V.ADOPTED_BY.format(arm="old-arm"), superseded=True)
        row = {"id": "retired-row", "check": [retired_still], "object": {"inventory": ["old"]}}
        lake_row = {"id": "lake-row", "check": [lake_still], "object": {"inventory": ["lake"]}}
        doc = {"rows": [lake_row, row]}
        arm_views = {"page_hash": "page", "rows": {row["id"]: [retired_frame]}}
        current_views = {"page_hash": "page", "rows": {lake_row["id"]: [lake_frame]}}
        arm_path, current_path = self.root / "arm.json", self.root / "current.json"
        arm_path.write_text(json.dumps(arm_views), encoding="utf-8")
        current_path.write_text(json.dumps(current_views), encoding="utf-8")
        args = SimpleNamespace(arm="experiment", unsettled=False, agreement=None, only=None, sample=None, fresh=False,
                               seat="seat-a", model="model-a", effort="high", runs=1, workers=1, retries=0)

        async def no_visible_frames(jobs, views, *_args):
            self.assertEqual([row["id"] for row, _ in jobs], ["retired-row"])
            self.assertEqual(views, {"retired-row": []})
            return []

        with mock.patch.object(V, "place_of", return_value=(arm_path, self.root / "logs", self.root / "verdicts")), \
                mock.patch.object(V, "VIEWS", current_path), \
                mock.patch.object(V, "page_tag", return_value="page"), \
                mock.patch.object(V, "lake_level", return_value=200.0), \
                mock.patch.object(V, "load_inventory_positions",
                                  return_value={"old": {"at": old_anchor.at}, "lake": {"at": lake_anchor.at}}), \
                mock.patch.object(V, "judge_request", return_value={"key": "key", "request": {"requirement_key": "q"}}), \
                mock.patch.object(V, "read_log", return_value={}), \
                mock.patch.object(V, "replay_cached_samples"), \
                mock.patch.object(V, "judge_rows", side_effect=no_visible_frames), \
                mock.patch.object(V, "refresh_seat", return_value={"verdicts": {}}), \
                mock.patch.object(canon, "load", return_value=doc), mock.patch.object(canon, "grams"):
            self.assertEqual(V.cmd_judge(args), 0)

    def test_judge_rows_records_no_stills_without_starting_judge_runtime(self):
        records = []
        row = {"id": "retired-row"}
        with mock.patch.object(V, "judge_client", side_effect=AssertionError("empty views need no judge runtime")):
            failed = asyncio.run(V.judge_rows([(row, 1)], {"retired-row": []}, "page", "model-a", "high", 1, 0,
                                              {}, lambda *args, **kwargs: records.append((args, kwargs))))
        self.assertEqual(failed, [])
        self.assertEqual(records[0][0][0], "retired-row")
        self.assertEqual(records[0][0][1]["code"], V.E.NO_USABLE_STILLS)

    def test_no_stills_result_replaces_a_prior_arm_verdict(self):
        log_dir, verdict_dir = self.root / "logs", self.root / "verdicts"
        log_dir.mkdir()
        verdict_dir.mkdir()
        row = {"id": "retired-row"}
        (log_dir / "seat-a.jsonl").write_text(json.dumps({
            "row": row["id"], "page_hash": "page", "model": "model-a", "effort": "high", "files": [],
            "labelled": False, "verdict": dict(V.NO_STILL, source_page_hash="page"),
            "retries": 0, "aic": 0.0, "seconds": 0.0,
        }) + "\n", encoding="utf-8")
        (verdict_dir / "seat-a.json").write_text(json.dumps({
            "page_hash": "page", "model": "model-a",
            "verdicts": {row["id"]: {"verdict": "shows", "confidence": 0.9, "images": ["old.png"]}},
        }), encoding="utf-8")

        seat = V.refresh_seat("seat-a", "model-a", "high", {"rows": [row]},
                              {"page_hash": "page", "rows": {row["id"]: []}}, log_dir, verdict_dir, {})

        self.assertEqual(seat["verdicts"][row["id"]]["verdict"], "cannot-tell")
        self.assertEqual(seat["verdicts"][row["id"]]["code"], V.E.NO_USABLE_STILLS)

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
                            "request_key": request["key"], "requirement_key": E.requirement_key(row), "instruction_key": E.instruction_key(row),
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
            self.assertEqual(card["rows"][row["id"]]["last_judged"]["assembled"], card["generated"])
            del card["rows"][row["id"]]["last_judged"]          # as the cards assembled before it was kept
            card["generated"] = "2026-12-17"
            out.write_text(json.dumps(card), encoding="utf-8")
            self.save_image(color=(80, 20, 30))
            for _ in range(2):
                self.assertEqual(V.main(argv), 0)
                card = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(card["rows"][row["id"]]["assessment"]["reason"], E.STALE)
                carried = card["rows"][row["id"]]["last_judged"]
                self.assertEqual((carried["outcome"], carried["page_hash"], carried["assembled"]),
                                 (E.PASS, views["page_hash"], "2026-12-17"))
            self.assertEqual(len(card["rows"][row["id"]]["seats"]["opus"]["evaluation"]["samples"]), E.MIN_SAMPLES)
            self.assertEqual(scorecard.rows_data(doc, card, views["page_hash"])[0]["assessment"]["outcome"], E.UNRESOLVED)

            answer["verdict"] = "omits"
            for name, model in E.MODELS.items():
                request = V.judge_request(row, [image], model, V.EFFORT)
                (log_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(
                    {"row": row["id"], "page_hash": views["page_hash"], "model": model, "request_key": request["key"],
                     "requirement_key": E.requirement_key(row), "instruction_key": E.instruction_key(row),
                     "sample_id": f"{name}-again-{i}", "verdict": answer, "files": [image["file"]]})
                    for i in range(E.MIN_SAMPLES)), encoding="utf-8")
            self.assertEqual(V.main(argv), 0)
            card = json.loads(out.read_text(encoding="utf-8"))
            replaced = card["rows"][row["id"]]["last_judged"]
            self.assertEqual((replaced["outcome"], replaced["assembled"]), (E.FAIL, card["generated"]))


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
        runtime, cli = object(), r"C:\somewhere\copilot.exe"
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
                mock.patch("shutil.which", return_value=cli), \
                mock.patch("importlib.metadata.version", return_value="test-sdk"), \
                mock.patch.object(V, "verified_image_bytes", return_value=[payload]), \
                mock.patch.object(V, "verdict_type", return_value=object), \
                mock.patch.object(V, "check_verdict", side_effect=lambda answer, *_: answer):
            failed = await V.judge_rows(
                [({"id": "row-a"}, 1)], {"row-a": [image]}, "page-a", "model-a", V.EFFORT, 1, 0,
                {"row-a": {"request": {}, "prompt": "Inspect the arches."}}, recorded)
        self.assertEqual(failed, [])
        connection.for_spawned_stdio.assert_called_once()
        self.assertEqual(connection.for_spawned_stdio.call_args.kwargs["path"], cli)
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
            seat: {"evaluation": {"version": E.EVALUATION_VERSION, "requirement_key": E.requirement_key(self.row), "instruction_key": E.instruction_key(self.row),
                                  "page_hash": self.page, "model": model, "request_key": E.digest([seat, self.answer]),
                                  "samples": [{"id": f"{seat}-{i}", "verdict": copy.deepcopy(self.answer)}
                                              for i in range(E.MIN_SAMPLES)]}}
            for seat, model in E.MODELS.items()}

    def assessment(self):
        return self.E.assess_images(self.row, self.seats, self.page)

    def test_a_follow_up_review_goes_stale_with_the_reviewers_instructions(self):
        key = self.E.image_review_key(self.row, self.seats, self.page)
        self.row["check"] = [{"kind": "presence", "anchor": "tower", "expect": "A paved path joins them."}]
        self.assertNotEqual(self.E.image_review_key(self.row, self.seats, self.page), key)

    def test_changing_what_reviewers_are_told_to_look_for_makes_their_samples_stale(self):
        self.assertEqual(self.assessment()["outcome"], self.E.PASS)
        self.row["check"] = [{"kind": "presence", "anchor": "tower", "expect": "A paved path joins them."}]
        self.assertEqual(self.E.requirement_key(self.row), self.seats["opus"]["evaluation"]["requirement_key"])
        self.assertEqual(self.assessment()["reason"], self.E.STALE)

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
        self.margin(policy, values, 2)
        record = {"version": self.E.MEASUREMENT_VERSION, "procedure": procedure, "row": row["id"],
                  "requirement_key": self.E.measurement_key(row), "page_hash": self.page,
                  "inputs": copy.deepcopy(self.inputs), "observed": values, "units": "m"}
        if policy.get("units"):
            record["other_units"] = dict(policy["units"])
        return row, record, policy

    def margin(self, policy, values, k, only=None):
        """Put each condition's value (or only one's) k uncertainties on its passing side of the bound."""
        for c in policy["conditions"]:
            if only in (None, c["metric"]):
                limit, is_minimum = self.E.bound(c)
                slack = k * c.get("uncertainty", policy["uncertainty_m"])
                values[c["metric"]] = limit + slack if is_minimum else limit - slack

    def assess(self, row, record, seats=None):
        return self.E.assess(row, seats or {}, self.page, record, self.inputs)

    def test_shell_measurement_respects_the_bound_and_uncertainty(self):
        row, record, policy = self.record(self.E.HUT_MEASUREMENT)
        for offset, result in ((2, self.E.PASS), (0, self.E.UNRESOLVED), (-2, self.E.FAIL)):
            self.margin(policy, record["observed"], offset)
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

    def test_a_crlf_copy_of_an_input_fingerprints_as_its_lf_original(self):
        key = "tools/canon_evidence.py"
        text = "UNCERTAINTY_M = 0.25\nprint(UNCERTAINTY_M)\n"
        with tempfile.TemporaryDirectory() as root:
            source = pathlib.Path(root, key)
            source.parent.mkdir()
            fingerprints = []
            for body in (text, text.replace("\n", "\r\n"), text.replace("0.25", "0.5")):
                source.write_bytes(body.encode("utf-8"))
                fingerprints.append(self.E.measurement_inputs(root)[key])
        lf, crlf, changed = fingerprints
        self.assertEqual(crlf, lf)
        self.assertNotEqual(changed, lf)

    def test_a_current_coverage_inspection_does_not_explain_a_measured_result(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        review = {"version": 1, "by": "Copilot image audit", "reason": "The views cannot show it.",
                  "evidence_key": self.E.image_review_key(row, {}, self.page)}
        card = {"rows": {row["id"]: {"measurement": record, "image_review": review}}}
        with mock.patch.object(self.E, "measurement_inputs", return_value=self.inputs):
            result = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
        self.assertTrue(result["assessment"]["image_review_current"])
        self.assertEqual(result["method"], self.assess(row, record)["route"])
        self.assertEqual(result["display_result"], self.E.PASS)
        self.assertFalse(result["coverage_review"])

    def test_every_condition_must_hold_and_a_maximum_bounds_from_above(self):
        row, record, policy = self.record(self.E.SHACK_MEASUREMENT)
        self.assertEqual(self.assess(row, record)["outcome"], self.E.PASS)
        self.margin(policy, record["observed"], -2, only=policy["conditions"][1]["metric"])
        self.assertEqual(self.assess(row, record)["outcome"], self.E.FAIL)
        row, record, policy = self.record(self.E.SHIP_MEASUREMENT)
        (bound,) = policy["conditions"]
        self.assertEqual(self.assess(row, record)["outcome"], self.E.PASS)
        record["observed"][bound["metric"]] = bound["maximum_m"] + 2 * policy["uncertainty_m"]
        self.assertEqual(self.assess(row, record)["outcome"], self.E.FAIL)

    def test_a_single_candidate_search_can_pass_but_not_fail(self):
        row, record, policy = self.record(self.E.DESCENT_MEASUREMENT)
        self.assertTrue(policy["pass_only"])
        self.margin(policy, record["observed"], -2)
        self.assertEqual(self.assess(row, record)["outcome"], self.E.UNRESOLVED)

    def test_an_inconclusive_run_settles_nothing(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        record["inconclusive"] = "the walk never reached its destination"
        self.assertEqual(self.assess(row, record)["reason"], self.E.PARTIAL_MEASUREMENT)

    def test_a_stale_measurement_leaves_current_inconclusive_images_as_the_evidence(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        answer = {"verdict": "cannot-tell", "coverage": "partial", "missing": ["The ridge."], "images": ["hut.png"],
                  "observations": [{"image": "hut.png", "detail": "The front."}]}
        seats = {name: {"evaluation": {
            "version": self.E.EVALUATION_VERSION, "requirement_key": self.E.requirement_key(row),
            "instruction_key": self.E.instruction_key(row), "page_hash": self.page, "model": model,
            "request_key": "request", "samples": [{"id": f"{name}-{i}", "verdict": answer}
                                                  for i in range(self.E.MIN_SAMPLES)]}}
                 for name, model in self.E.MODELS.items()}
        record["page_hash"] = "old"
        result = self.assess(row, record, seats)
        self.assertEqual((result["route"], result["reason"]), ("images", self.E.INCOMPLETE))
        self.assertEqual(result["measurement"]["reason"], self.E.STALE)

    def test_a_stale_measurement_keeps_one_reviewers_current_images_when_the_other_is_missing(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        answer = {"verdict": "cannot-tell", "coverage": "partial", "missing": ["The ridge."], "images": ["hut.png"],
                  "observations": [{"image": "hut.png", "detail": "The front."}]}
        (name, model), *_ = self.E.MODELS.items()
        seats = {name: {"evaluation": {
            "version": self.E.EVALUATION_VERSION, "requirement_key": self.E.requirement_key(row),
            "instruction_key": self.E.instruction_key(row), "page_hash": self.page, "model": model,
            "request_key": "request", "samples": [{"id": f"s-{i}", "verdict": answer}
                                                  for i in range(self.E.MIN_SAMPLES)]}}}
        record["page_hash"] = "old"
        self.assertEqual(self.assess(row, record, seats)["route"], "images")

    def test_a_retired_procedures_record_is_out_of_date_and_an_unknown_ones_an_error(self):
        row, record, _ = self.record(self.E.RISE_MEASUREMENT)
        [retired] = self.E.RETIRED_MEASUREMENTS
        self.assertEqual(self.assess(row, dict(record, procedure=retired))["reason"], self.E.STALE)
        with self.assertRaises(ValueError):
            self.assess(row, dict(record, procedure="no-such-v1"))

    def test_a_measurement_with_no_rule_yet_only_reports(self):
        row, record, policy = self.record(self.E.OVERSHOOT_MEASUREMENT)
        self.assertEqual(policy["conditions"], [])
        result = self.assess(row, record)
        self.assertEqual((result["outcome"], result["reason"]), (self.E.UNRESOLVED, self.E.PARTIAL_MEASUREMENT))

    def test_a_searched_for_part_can_be_missed_without_failing_but_not_excuse_another(self):
        row, record, policy = self.record(self.E.CASTLE_LAWNS_MEASUREMENT)
        self.assertEqual(self.assess(row, record)["outcome"], self.E.PASS)
        self.margin(policy, record["observed"], -2, only="pitch_lawn_share")
        self.assertEqual(self.assess(row, record)["outcome"], self.E.UNRESOLVED)
        self.margin(policy, record["observed"], -2, only="climb_from_willow")
        self.assertEqual(self.assess(row, record)["outcome"], self.E.FAIL)

    def test_each_condition_uses_its_own_uncertainty_and_unit(self):
        row, record, policy = self.record(self.E.PUDDIFOOTS_RUN_MEASUREMENT)
        for right_turn, outcome in ((56.0, self.E.PASS), (50.0, self.E.UNRESOLVED), (34.0, self.E.FAIL)):
            record["observed"]["sharpest_right_turn"] = right_turn
            self.assertEqual(self.assess(row, record)["outcome"], outcome)
        del record["other_units"]
        with self.assertRaises(ValueError):
            self.assess(row, record)

    def test_two_bounds_on_one_value_can_pass_it_part_of_the_way_and_fail_it_farther_on(self):
        row, record, _ = self.record(self.E.RAVENCLAW_MEASUREMENT)
        for west, outcome in ((10.0, self.E.PASS), (40.0, self.E.UNRESOLVED), (60.0, self.E.FAIL)):
            record["observed"]["from_west_end"] = west
            self.assertEqual(self.assess(row, record)["outcome"], outcome)

    def test_public_reader_rechecks_measurements_instead_of_trusting_the_saved_result(self):
        row, record, _ = self.record(self.E.HUT_MEASUREMENT)
        card = {"version": self.E.VERSION, "page_hash": self.page, "generated": "2026-12-17",
                "rows": {row["id"]: {"measurement": record, "assessment": self.assess(row, record)}}}
        with mock.patch.object(self.E, "measurement_inputs", return_value=self.inputs):
            current = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(current["assessment"]["outcome"], self.E.PASS)
            self.assertIsNone(current["last_judged"])
            self.inputs["source"] = "changed"
            stale = scorecard.rows_data({"rows": [row]}, card, self.page)[0]
            self.assertEqual(stale["assessment"]["outcome"], self.E.UNRESOLVED)
            self.assertEqual(stale["assessment"]["reason"], self.E.STALE)
            self.assertEqual(stale["last_judged"]["outcome"], self.E.PASS)

    def test_measuring_again_updates_only_the_measured_rows_and_says_which_changed(self):
        from tools import canon_measurements
        E, page = self.E, V.page_tag()
        self.page = page
        records = {}
        for procedure in E.MEASUREMENTS:
            row, record, policy = self.record(procedure)
            records[row["id"]] = record
        passes, open_row = E.MEASUREMENTS[E.HUT_MEASUREMENT]["row"], E.MEASUREMENTS[E.OVERSHOOT_MEASUREMENT]["row"]
        before = json.loads(V.SCORECARD.read_text(encoding="utf-8"))
        for stored in before["rows"].values():
            stored.pop("last_judged", None)
        doc = canon.load(canon.CANON)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(V, "OUT", pathlib.Path(folder)), \
                mock.patch.object(E, "measurement_inputs", return_value=self.inputs), \
                mock.patch.object(canon_measurements, "measure") as measure:
            out = pathlib.Path(folder, "card.json")
            out.write_text(json.dumps(before), encoding="utf-8")

            def again():
                measure.return_value = {"version": E.MEASUREMENT_VERSION, "rows": copy.deepcopy(records)}
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    self.assertEqual(V.main(["remeasure", "--out", str(out)]), 0)
                return json.loads(out.read_text(encoding="utf-8")), said.getvalue()

            self.assertEqual(scorecard.measurements_due(doc, before, page), [r["id"] for r in doc["rows"] if r["id"] in records])
            card, _ = again()
            self.assertEqual(scorecard.measurements_due(doc, card, page), [])
            self.assertEqual(len(scorecard.measurements_due(doc, card, "another-page")), len(records))
            shown = {r["id"]: r for r in scorecard.rows_data(doc, card, page)}
            self.assertIn("every row measured before came out the same", again()[1])
            self.margin(E.MEASUREMENTS[E.HUT_MEASUREMENT], records[passes]["observed"], -2)
            _, said = again()
            self.assertIn(f"{passes}: {E.LABELS[E.PASS]} -> {E.LABELS[E.FAIL]}", said)
        self.assertEqual({rid for rid in card["rows"] if card["rows"][rid] != before["rows"][rid]}, set(records))
        self.assertEqual({k: v for k, v in card.items() if k != "rows"}, {k: v for k, v in before.items() if k != "rows"})
        self.assertEqual(card["rows"][passes]["seats"], before["rows"][passes]["seats"])
        self.assertEqual((shown[passes]["display_result"], shown[passes]["method"]), (E.PASS, "measurement"))
        self.assertEqual(card["rows"][passes]["last_judged"]["page_hash"], page)
        self.assertEqual(shown[open_row]["display_result"], E.UNRESOLVED)      # only reported: its last judged result stays
        kept = card["rows"][open_row]["last_judged"]
        self.assertEqual((kept or {}).get("assembled", before["generated"]), before["generated"])

    def test_the_published_measurements_are_of_this_page_and_code(self):
        doc = canon.load(canon.CANON)
        card = json.loads(V.SCORECARD.read_text(encoding="utf-8"))
        due = scorecard.measurements_due(doc, card, V.page_tag())
        self.assertFalse(due, scorecard.due_message(due))

    def test_building_the_scorecard_warns_when_measurements_are_out_of_date(self):
        with tempfile.TemporaryDirectory() as folder:
            page = pathlib.Path(folder, "page.html")
            page.write_text("another page", encoding="utf-8")
            build = lambda *args: scorecard.main(["--out", str(pathlib.Path(folder, "scorecard.html")), *args])
            with contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(build("--page", str(page)), 0)
            n = len(scorecard.E.MEASUREMENTS)
            self.assertRegex(said.getvalue(), rf"(?m)^::warning title=[^:]+::{n} of {n} scorecard measurements are out of date")
            self.assertIn(scorecard.REMEASURE, said.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(build(), 0)
            self.assertNotIn("::warning", said.getvalue())

    def test_a_measurement_cannot_override_a_conflicting_supported_image_result(self):
        row, record, policy = self.record(self.E.HUT_MEASUREMENT)
        self.margin(policy, record["observed"], -2)
        answer = {"verdict": "holds", "coverage": self.E.SUFFICIENT, "missing": [],
                  "images": ["hut.png"], "observations": [{"image": "hut.png", "detail": "The shell."}]}
        seats = {name: {"evaluation": {
            "version": self.E.EVALUATION_VERSION, "requirement_key": self.E.requirement_key(row), "instruction_key": self.E.instruction_key(row),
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
            self.margin(policy, record["observed"], 0)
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


class CameraStrategyTests(unittest.IsolatedAsyncioTestCase):
    async def test_profile_arm_keeps_its_minimum_distance_for_one_place(self):
        from tools.canon_arms import plan, profile

        class Context:
            inventory = {}
            arm = ""

            async def point(self, _):
                return 10.0, 5.0, -20.0

            async def ground(self, _x, _z):
                return 0.0

            async def place(self, eye, target, _hour, **_kwargs):
                self.placed = eye, target
                return eye, 0.0

        ctx = Context()
        with mock.patch.object(plan, "stills", new=mock.AsyncMock(return_value=[])), \
                mock.patch.object(V, "named_objects", return_value=[object()]):
            await profile.stills(ctx, {"id": "row"})
        eye, target = ctx.placed
        distance = math.dist((eye[0], eye[2]), (target[0], target[2]))
        self.assertAlmostEqual(distance, plan.MIN_SPAN_M)

    @staticmethod
    def lake_plan_context(control):
        """A target 10 m below the lake's surface; a camera north of it is over water, south of it over dry ground."""
        lake, dry_floor = 284.0, 168.2
        cam = {"target": "target", "de": 0.0, "dn": 0.0, "h": -10.0, "elevation": 0.0, "distance": 60.0, "hour": 12.0}
        wet, dry = dict(cam, role="wet", bearing=0.0), dict(cam, role="dry", bearing=180.0)

        async def point(_obj):
            return 0.0, lake, 0.0

        async def water(_x, z):
            return (dry_floor, lake) if z > 0 else (dry_floor, dry_floor)

        async def place(eye, _target, _hour, **_kwargs):
            return eye, 0.0

        ctx = SimpleNamespace(arm="replan", obj=None, lake=lake, inventory={"target": SimpleNamespace(size=8.0)},
                              control={"row": control}, point=point, water=water,
                              place=mock.AsyncMock(side_effect=place))
        return ctx, cam, wet, dry

    async def test_suggested_drops_cameras_in_the_lake_and_falls_back_to_control_without_any(self):
        from tools.canon_arms import suggested

        control = [{"eye": (1.0, 2.0, 3.0), "at": (4.0, 5.0, 6.0), "hour": 12.0, "role": "control"}]
        ctx, cam, wet, dry = self.lake_plan_context(control)
        with mock.patch.object(suggested, "_plan", {"row": [wet, dry]}):
            result = await suggested.stills(ctx, {"id": "row"})
        self.assertEqual([s["role"] for s in result], ["suggested-" + dry["role"]])
        self.assertAlmostEqual(result[0]["eye"][1], ctx.lake + cam["h"])
        self.assertEqual(result[0]["size"], ctx.inventory["target"].size)
        with mock.patch.object(suggested, "_plan", {"row": [wet]}):
            self.assertEqual(await suggested.stills(ctx, {"id": "row"}), control)
        self.assertEqual(ctx.place.await_count, 1)

    async def test_replan_keeps_control_in_place_when_every_planned_camera_is_in_the_lake(self):
        from tools.canon_arms import replan

        control = [{"eye": (1.0, 2.0, 3.0), "at": (4.0, 5.0, 6.0), "hour": 12.0, "role": "control"}]
        ctx, _, wet, _ = self.lake_plan_context(control)
        with mock.patch.object(pathlib.Path, "exists", return_value=False), \
                mock.patch.object(pathlib.Path, "read_text", return_value=json.dumps({"rows": {"row": [wet]}})):
            result = await replan.stills(ctx, {"id": "row"})
        self.assertEqual(result, control)
        ctx.place.assert_not_awaited()

    async def test_replan_checks_visibility_for_dry_views_below_lake_level(self):
        from tools.canon_arms import replan, suggested

        row = {"id": "row"}
        dry_view_below_lake = {"eye": (1.0, 172.22, 3.0), "at": (4.0, 168.0, 6.0), "hour": 12.0,
                               "role": "suggested-clearing", "size": 3.5}
        placed = []

        async def place(eye, _target, _hour, **kwargs):
            placed.append((eye, kwargs))
            return (99.0, 99.0, 99.0), 0.0

        async def ground(_x, _z):
            return 168.20

        ctx = SimpleNamespace(arm="replan", obj=SimpleNamespace(size=40.0), lake=284.0, inventory={"target": object()},
                              control={"row": []}, ground=ground, place=place)
        plan = {"rows": {"row": [{"target": "target", "role": "clearing", "distance": 60.0,
                                  "elevation": 0.0, "hour": 12.0}]}}
        with mock.patch.object(pathlib.Path, "exists", return_value=False), \
                mock.patch.object(pathlib.Path, "read_text", return_value=json.dumps(plan)), \
                mock.patch.object(suggested, "planned", new=mock.AsyncMock(return_value=[dry_view_below_lake])):
            result = await replan.stills(ctx, row)
        self.assertEqual(placed, [(dry_view_below_lake["eye"], {"need_target": True,
                                                                "size": dry_view_below_lake["size"]})])
        self.assertNotIn("size", result[0])
        self.assertEqual(result[0]["eye"], (99.0, 99.0, 99.0))

    async def test_replan_keeps_control_fallback_views_in_place(self):
        from tools.canon_arms import replan

        row = {"id": "row"}
        control = [{"eye": (1.0, 2.0, 3.0), "at": (4.0, 5.0, 6.0), "hour": 12.0, "role": "control"}]
        ctx = SimpleNamespace(arm="replan", obj=None, lake=0.0, inventory={}, control={"row": control},
                              place=mock.AsyncMock(return_value=((99.0, 99.0, 99.0), 0.0)))
        plan = {"rows": {"row": []}}
        with mock.patch.object(pathlib.Path, "exists", return_value=False), \
                mock.patch.object(pathlib.Path, "read_text", return_value=json.dumps(plan)):
            result = await replan.stills(ctx, row)
        self.assertEqual(result, control)
        ctx.place.assert_not_awaited()

    async def test_arms_treat_a_row_without_control_views_as_having_none(self):
        from tools import canon_arms
        from tools.canon_arms import plan

        row = {"id": "row"}
        with tempfile.TemporaryDirectory() as d:
            views = pathlib.Path(d) / "views.json"
            views.write_text(json.dumps({"page_hash": "p", "rows": {}}))
            with mock.patch.object(V, "VIEWS", views):
                self.assertEqual(await canon_arms.shoot_arm("control", [row], {}, "nvidia"), {row["id"]: []})
        with mock.patch.object(V, "named_objects", return_value=[]):
            self.assertEqual(await plan.stills(SimpleNamespace(control={}, inventory={}), row), [])

    async def test_suggested_fallback_filters_blank_and_blocked_control_views(self):
        from tools.canon_arms import suggested

        good = {"eye": (0.0, 2.0, 0.0), "at": (0.0, 0.0, 1.0), "hour": 12.0, "role": "good"}
        blank = {**good, "role": "blank", "blank": True}
        blocked = {**good, "role": "blocked", "blocked": True}
        ctx = SimpleNamespace(inventory={}, control={"row": [good, blank, blocked]})
        with mock.patch.object(suggested, "_plan", {"row": []}):
            result = await suggested.stills(ctx, {"id": "row"})
        self.assertEqual([still["role"] for still in result], ["good"])


class PagesTriggerTests(unittest.TestCase):
    def test_pages_workflow_runs_when_any_measurement_input_changes(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        workflow = (root / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
        match = re.search(r"(?m)^    paths:\n((?:^      - .+\n)+)", workflow)
        self.assertIsNotNone(match)
        patterns = [line.strip()[2:] for line in match.group(1).splitlines()]
        inputs = V.E.measurement_inputs(root)
        missing = [path for path in inputs
                   if not any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)]
        self.assertEqual(missing, [])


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
        self.assertNotIn('<div class="banner">', text)

    def test_a_scorecard_of_another_page_shows_the_stale_banner(self):
        self.assertIn('<div class="banner">', scorecard.render(self.doc, self.card, "bbbbbbbbbbbb"))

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

    @staticmethod
    def current_seat(row, page, model, verdict):
        answer = {"verdict": verdict, "coverage": V.E.SUFFICIENT, "images": ["still.png"],
                  "observations": [{"image": "still.png", "detail": "The required feature."}]}
        if verdict == "cannot-tell":
            answer.update(coverage=V.E.COVERAGE[1], missing=["The required feature."], observations=[])
        return {"verdict": verdict, "evaluation": {
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row), "instruction_key": V.E.instruction_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)} for i in range(V.E.MIN_SAMPLES)]}}

    def test_earlier_image_verdicts_are_not_shown_as_evidence(self):
        card = self.earlier_card()
        doc = {"rows": [self.doc["rows"][0]]}
        text = scorecard.render(doc, card, card["page_hash"])
        row = self.data(text)["rows"][0]
        self.assertEqual(row["display_result"], V.E.UNRESOLVED)
        self.assertEqual(row["method"], scorecard.NO_METHOD)
        self.assertEqual(row["image_agreement"], scorecard.ABSTAINS)
        self.assertFalse(row["uses_images"])
        self.assertFalse(any(state["current"] for state in row["displayed_seats"].values()))
        self.assertIn(f'{scorecard.RESULT_LABELS[V.E.UNRESOLVED]}: 1', text)
        self.assertIn(f'{scorecard.IMAGE_LABELS[scorecard.BOTH_PASS]}: 0', text)

    def judged_card(self, row, verdict="holds", page="judged-page"):
        """A card assembled on `page` when both reviewers' pictures were current there."""
        seats = {name: self.current_seat(row, page, model, verdict) for name, model in V.E.MODELS.items()}
        return {"version": V.E.VERSION, "page_hash": page, "generated": "2026-12-17",
                "seats": [{"seat": name, "model": model} for name, model in V.E.MODELS.items()],
                "rows": {row["id"]: {"views": [], "seats": seats, "assessment": V.E.assess(row, seats, page)}}}

    def test_an_older_pages_result_is_shown_and_counted_only_as_last_judged(self):
        doc = {"rows": copy.deepcopy(self.doc["rows"][:3])}
        cards = [self.judged_card(row, verdict) for row, verdict in zip(doc["rows"], ("holds", "omits", "cannot-tell"))]
        card = dict(cards[0], rows={rid: stored for c in cards for rid, stored in c["rows"].items()})
        text = scorecard.render(doc, card, "newer-page")
        rows = self.data(text)["rows"]
        for row, outcome in zip(rows, (V.E.PASS, V.E.FAIL, V.E.UNRESOLVED)):
            self.assertEqual((row["display_result"], row["method"]), (V.E.UNRESOLVED, scorecard.NO_METHOD))
            last = row["last_judged"]
            self.assertEqual((last["outcome"], last["page_hash"], last["assembled"], last["changed"]),
                             (outcome, "judged-page", "2026-12-17", False))
        totals = {name: re.search(rf'id="{name}">(.*?)</div>', text, re.S)[1]
                  for name in ("verification-summary", "last-judged-summary")}
        for outcome, label in scorecard.RESULT_LABELS.items():
            self.assertIn(f"{label}: {3 if outcome == V.E.UNRESOLVED else 0}<", totals["verification-summary"])
            self.assertIn(f"{scorecard.LAST_LABELS[outcome]}: 1<", totals["last-judged-summary"])
        self.assertFalse(set(scorecard.RESULT_LABELS.values()) & set(scorecard.LAST_LABELS.values()))
        self.assertIn("<code>judged-page</code>, in results assembled on 17 December 2026", text)

    def test_a_current_result_has_no_last_judged_one_beside_it(self):
        row = self.doc["rows"][0]
        card = self.judged_card(row)
        text = scorecard.render({"rows": [row]}, card, card["page_hash"])
        self.assertIsNone(self.data(text)["rows"][0]["last_judged"])
        self.assertNotIn('id="last-judged-summary"', text)

    def test_a_last_judged_result_is_flagged_once_the_wording_it_judged_changes(self):
        def reading(row):
            row["reading"]["basis"] = ["ruling:a-later-one"]

        def instructions(row):
            row["check"].insert(0, {"kind": "presence", "anchor": "tower", "expect": "A paved path."})

        def tolerance(row):
            next(c for c in row["check"] if c["kind"] != "still" and not c.get("superseded"))["tolerance"] = "2 m"

        pictured = copy.deepcopy(self.doc["rows"][0])
        procedure, policy = next(iter(V.E.MEASUREMENTS.items()))
        measured = copy.deepcopy(next(r for r in self.doc["rows"] if r["id"] == policy["row"]))
        record = {"version": V.E.MEASUREMENT_VERSION, "procedure": procedure, "row": measured["id"],
                  "requirement_key": V.E.measurement_key(measured), "page_hash": "judged-page", "inputs": {"source": "then"},
                  "observed": {name: 100.0 for name in policy["values"]}, "units": "m"}
        card = dict(self.judged_card(measured), rows={measured["id"]: {
            "seats": {}, "measurement": record,
            "assessment": V.E.assess(measured, {}, "judged-page", record, {"source": "then"})}})
        for row, card, changes in ((pictured, self.judged_card(pictured), (reading, instructions)),
                                   (measured, card, (reading, tolerance))):
            [last] = [r["last_judged"] for r in scorecard.rows_data({"rows": [row]}, card, "newer-page")]
            self.assertEqual((last["outcome"], last["changed"]), (V.E.PASS, False))
            for change in changes:
                with self.subTest(row=row["id"], change=change.__name__):
                    edited = copy.deepcopy(row)
                    change(edited)
                    [last] = [r["last_judged"] for r in scorecard.rows_data({"rows": [edited]}, card, "newer-page")]
                    self.assertEqual((last["outcome"], last["changed"]), (V.E.PASS, True))

    def test_a_partial_recheck_does_not_replace_the_last_judged_result(self):
        row = self.doc["rows"][0]
        page = "newer-page"
        unsure = {name: self.current_seat(row, page, model, "cannot-tell") for name, model in V.E.MODELS.items()}
        few = copy.deepcopy(unsure)
        few["astra"]["evaluation"]["samples"].pop()
        old = self.judged_card(row)["rows"][row["id"]]
        stale = {"outcome": V.E.UNRESOLVED, "reason": V.E.STALE}
        for name, seats, extra, replaces in (
                ("one reviewer still on the old page", dict(old["seats"], opus=unsure["opus"]), {}, False),
                ("one reviewer short of looks", few, {}, False),
                ("a failed run", unsure, {"reason": V.E.ERROR}, False),
                ("its measurement not rerun", unsure, {"measurement": stale}, False),
                ("both reviewers done", unsure, {}, True)):
            with self.subTest(name):
                self.assertEqual(scorecard.is_judged(dict(V.E.assess(row, seats, page), **extra)), replaces)

    def test_plain_text_covers_every_evidence_code_and_measured_value(self):
        self.assertEqual(set(scorecard.REASON_TEXT), set(V.E.REASONS))
        self.assertLessEqual(set(scorecard.MEASUREMENT_TEXT), set(V.E.MEASUREMENTS))
        for procedure, policy in V.E.MEASUREMENTS.items():
            page = {**policy, **scorecard.MEASUREMENT_TEXT.get(procedure, {})}
            self.assertEqual(set(page["values"]), set(policy["values"]))
            for text in (page["title"], page["scope"], page["limitations"], *page["values"].values()):
                self.assertNotRegex(text, r"texel|decoded|payload|\b(?:redo|new|ps|cos|poa|gof|ootp|hbp|dh)\w*-\w+-")

    def test_a_current_coverage_inspection_is_the_images_result_not_an_earlier_review(self):
        card = self.earlier_card()
        row = self.doc["rows"][0]
        stored = card["rows"][row["id"]]
        stored["image_review"] = {"version": 1, "by": "Copilot image audit", "reason": "The views cannot show it.",
                                  "evidence_key": V.E.image_review_key(row, stored["seats"], card["page_hash"])}
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertTrue(result["assessment"]["image_review_current"])
        self.assertEqual(result["assessment"]["reason"], V.E.INCOMPLETE)
        self.assertEqual(result["method"], result["assessment"]["route"])
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertFalse(result["uses_images"])
        self.assertTrue(result["coverage_review"])

    def test_current_coverage_review_does_not_explain_errors_or_missing_images(self):
        card = self.earlier_card()
        row = self.doc["rows"][0]
        stored = card["rows"][row["id"]]
        stored["image_review"] = {"version": 1, "by": "Copilot image audit", "reason": "The views cannot show it.",
                                  "evidence_key": V.E.image_review_key(row, stored["seats"], card["page_hash"])}

        stored["errors"] = [{"code": V.E.ERROR}]
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["assessment"]["reason"], V.E.ERROR)
        self.assertFalse(result["coverage_review"])

        stored["seats"] = {}
        stored["image_review"]["evidence_key"] = V.E.image_review_key(row, stored["seats"], card["page_hash"])
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertEqual(result["assessment"]["reason"], V.E.ERROR)
        self.assertFalse(result["coverage_review"])

        stored["errors"] = []
        stored["seats"] = {name: dict(V.NO_STILL, source_page_hash=card["page_hash"])
                           for name in V.E.MODELS}
        stored["image_review"]["evidence_key"] = V.E.image_review_key(row, stored["seats"], card["page_hash"])
        result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertFalse(result["coverage_review"])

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
        self.assertIn(html.escape(scorecard.IMAGE_LABELS[scorecard.ABSTAINS]), page_html)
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
        self.assertEqual(result["method"], scorecard.NO_METHOD)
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

    def test_configured_alias_seats_with_stale_reviews_are_not_evidence(self):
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
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertFalse(result["uses_images"])
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.STALE)
        self.assertFalse(result["displayed_seats"]["s1"]["current"])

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
        self.assertEqual(result["method"], scorecard.NO_METHOD)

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
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row), "instruction_key": V.E.instruction_key(row),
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

    def test_alias_errors_do_not_override_the_required_assessment(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        card["seats"] = [{"seat": "s1", "model": V.E.MODELS["opus"]}]
        card["rows"][row["id"]]["errors"] = [{"seat": "s1", "code": V.E.ERROR, "detail": "Alias failed."}]
        seat_models = {seat["seat"]: seat["model"] for seat in card["seats"]}
        self.assertFalse(V.E.has_required_model_error(card["rows"][row["id"]]["errors"], seat_models))
        alias_result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(alias_result["display_result"], V.E.UNRESOLVED)
        self.assertEqual(alias_result["assessment"]["reason"], V.E.LEGACY)
        self.assertEqual(alias_result["errors"][0]["seat"], "s1")

        card["seats"] = [{"seat": name, "model": model} for name, model in V.E.MODELS.items()]
        card["rows"][row["id"]]["errors"] = [{"seat": "opus", "code": V.E.ERROR, "detail": "Model failed."}]
        seat_models = {seat["seat"]: seat["model"] for seat in card["seats"]}
        self.assertTrue(V.E.has_required_model_error(card["rows"][row["id"]]["errors"], seat_models))
        required_result = scorecard.rows_data({"rows": [row]}, card, card["page_hash"])[0]
        self.assertEqual(required_result["assessment"]["reason"], V.E.ERROR)

    def test_a_current_alias_review_is_shown_but_not_counted(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        model = V.E.MODELS["opus"]
        card["seats"] = [{"seat": "s1", "model": model}]
        card["rows"][row["id"]]["seats"]["s1"] = self.current_seat(row, page, model, "cannot-tell")
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertEqual(result["method"], "images")
        self.assertTrue(result["uses_images"])
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.INCOMPLETE)
        self.assertTrue(result["displayed_seats"]["s1"]["current"])
        self.assertFalse(result["displayed_seats"]["s1"]["used_for_result"])
        self.assertTrue(result["views"])

    def test_measurement_only_rows_do_not_mark_image_seats_as_used(self):
        card = json.loads(scorecard.SCORECARD.read_text(encoding="utf-8"))
        rows = scorecard.rows_data(canon.load(canon.CANON), card, scorecard.page_hash(scorecard.PAGE))
        measurement_ids = {policy["row"] for policy in V.E.MEASUREMENTS.values()}
        measurement_rows = [row for row in rows if row["id"] in measurement_ids
                            and row["assessment"]["route"] == "measurement"]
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
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row), "instruction_key": V.E.instruction_key(row),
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
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row), "instruction_key": V.E.instruction_key(row),
            "page_hash": page, "model": model, "request_key": "current-request",
            "samples": [{"id": f"sample-{i}", "verdict": copy.deepcopy(answer)}
                        for i in range(V.E.MIN_SAMPLES)],
        }
        card["rows"][row["id"]]["seats"]["s1"] = {"verdict": "holds", "evaluation": evaluation}
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertEqual(result["displayed_seats"]["s1"]["reason"], V.E.SUFFICIENT)
        self.assertFalse(result["displayed_seats"]["s1"]["used_for_result"])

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
            "version": V.E.EVALUATION_VERSION, "requirement_key": V.E.requirement_key(row), "instruction_key": V.E.instruction_key(row),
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

    def test_current_no_stills_mixed_with_legacy_is_not_checked(self):
        row = self.doc["rows"][0]
        card = self.earlier_card()
        page = card["page_hash"]
        old_no_still = dict(V.NO_STILL, source_page_hash=page)
        old_no_still["code"] = V.E.NO_USABLE_STILLS
        card["rows"][row["id"]]["seats"]["opus"] = old_no_still
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["assessment"]["reason"], V.E.NO_USABLE_STILLS)
        self.assertEqual(result["display_result"], V.E.UNRESOLVED)
        self.assertEqual(result["method"], scorecard.NO_METHOD)
        self.assertFalse(result["uses_images"])

    def test_image_agreement_uses_the_configured_seats_displayed_in_the_table(self):
        row = self.doc["rows"][0]
        card = copy.deepcopy(self.card)
        page = card["page_hash"]
        card["seats"] = [{"seat": name, "model": name} for name in ("s1", "s2")]
        card["rows"][row["id"]]["seats"] = {name: self.current_seat(row, page, name, "holds") for name in ("s1", "s2")}
        result = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(result["image_agreement"], scorecard.BOTH_PASS)
        rendered = scorecard.render({"rows": [row]}, card, page)
        self.assertIn(f'{scorecard.IMAGE_LABELS[scorecard.BOTH_PASS]}: 1', rendered)
        card["seats"] = []
        hidden_reviewers = scorecard.rows_data({"rows": [row]}, card, page)[0]
        self.assertEqual(hidden_reviewers["image_agreement"], scorecard.ABSTAINS)

    def test_image_summary_counts_only_current_answers_and_keeps_abstentions(self):
        card = self.earlier_card()
        page = card["page_hash"]
        doc = {"rows": self.doc["rows"][:6]}
        template = card["rows"][doc["rows"][0]["id"]]
        pairs = [(("holds", "holds"), scorecard.BOTH_PASS),
                 (("shows", "omits"), scorecard.BOTH_FAIL),
                 (("holds", "shows"), scorecard.DIFFERENT),
                 (("holds", "cannot-tell"), scorecard.ABSTAINS),
                 (("holds", None), scorecard.ABSTAINS)]
        for row, (votes, _) in zip(doc["rows"], pairs):
            stored = copy.deepcopy(template)
            stored["seats"] = {name: self.current_seat(row, page, model, vote)
                               for (name, model), vote in zip(V.E.MODELS.items(), votes) if vote is not None}
            card["rows"][row["id"]] = stored
        card["rows"][doc["rows"][5]["id"]] = copy.deepcopy(template)
        pairs.append((("holds", "holds"), scorecard.ABSTAINS))
        text = scorecard.render(doc, card, page)
        rows = self.data(text)["rows"]
        self.assertEqual([r["image_agreement"] for r in rows], [expected for _, expected in pairs])
        self.assertIn(f'{html.escape(scorecard.IMAGE_LABELS[scorecard.ABSTAINS])}: 3', text)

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
        self.assertIn(scorecard.REGISTER_HEADING, text)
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
