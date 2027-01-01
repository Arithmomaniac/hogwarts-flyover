"""Browser checks for the standalone page's navigation and scene controls. HOG_GPU pins the adapter (see pagetest)."""
import contextlib
import re
import sys
import unittest
from pathlib import Path
from urllib.parse import quote

from playwright.async_api import expect

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pagetest import PAGE, START_TIMEOUT_MS, EdgeTestCase, SharedEdge, check_adapter  # noqa: E402

INSTALL_STEPPED_CLOCK = """async () => {
  const native = window.requestAnimationFrame.bind(window);
  const clock = window.__testClock = {native, next:null, now:0};
  window.requestAnimationFrame = callback => {
    if (callback.name !== "loop") return native(callback);
    clock.next = callback;
    return 0;
  };
  await new Promise(resolve => native(now => { clock.now = now; resolve(); }));
  clock.step = ms => { clock.now += ms; clock.next(clock.now); };
}"""

RESTORE_NATIVE_CLOCK = """() => {
  const clock=__testClock;
  window.requestAnimationFrame=clock.native;
  clock.native(clock.next);
  delete window.__testClock;
}"""


class FlyoverTestCase(EdgeTestCase):
    """Each test opens the page in a browser context of its own, in the Edge the test process shares (pagetest.EDGE)."""
    QUERY = "?t=60&pause=1&scale=0.35"
    VIEWPORT = {"width": 1100, "height": 720}

    def setUp(self):
        self._fixture(self._launch())

    async def _launch(self):
        browser = await self.edge.launched()
        self.context = await browser.new_context(viewport=self.VIEWPORT, offline=True)
        await self._open()

    async def _open(self):
        self.page = await self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.set_default_timeout(3000)
        await self.page.goto(PAGE.as_uri() + self.QUERY)
        await self.wait_until_interactive()
        await check_adapter(self.page)

    async def wait_until_interactive(self):
        # the loading screen fades out for 0.8 s once the page is ready
        await self.page.wait_for_function(
            "window.__hog && __hog.ready && __hog.frames >= 30"
            " && getComputedStyle(document.getElementById('load')).opacity === '0'",
            timeout=START_TIMEOUT_MS,
        )

    def tearDown(self):
        self._fixture(self.context.close())
        self.assertEqual(self.errors, [])

    @contextlib.asynccontextmanager
    async def stepped_loop_clock(self):
        """Drive the render loop with __testClock.step(ms) instead of the browser's frame clock."""
        await self.page.evaluate(INSTALL_STEPPED_CLOCK)
        try:
            yield
        finally:
            await self.page.evaluate(RESTORE_NATIVE_CLOCK)


# how far the ship and the tomb's switch may move the camera where the tours with and without them part: 350 m at the most,
# over the lake
SWITCH_M = 360


class OverlayTests(FlyoverTestCase):
    async def test_dialogs_isolate_scene_keys_and_restore_focus_and_playback(self):
        page = self.page
        status = page.locator("#status")
        about = page.get_by_role("button", name="About", exact=True)
        await about.click()
        dialog = page.get_by_role("dialog", name="About this flyover")
        await expect(dialog).to_be_visible()
        await expect(status).to_contain_text("flyover 60")
        await dialog.focus()
        await page.keyboard.press("f")
        await page.keyboard.press("ArrowRight")
        await page.keyboard.press("Space")
        await page.keyboard.press("h")
        await expect(status).to_contain_text("flyover 60")
        await expect(page.locator("#panel")).to_be_visible()
        await page.keyboard.press("Tab")
        close = dialog.get_by_role("button", name="Close")
        await expect(close).to_be_focused()
        await page.keyboard.press("Shift+Tab")
        await expect(dialog.get_by_role("link", name="Rebuild and reconstruction guide")).to_be_focused()
        await page.keyboard.press("Tab")
        await expect(close).to_be_focused()
        await page.keyboard.press("Escape")
        await expect(dialog).not_to_be_visible()
        await expect(about).to_be_focused()
        await expect(page.get_by_role("button", name="Resume tour")).to_be_visible()

        await page.get_by_role("button", name="Resume tour").click()
        await expect(page.get_by_role("button", name="Pause tour")).to_be_visible()
        await about.click()
        await expect(dialog).to_be_visible()
        await expect(page.locator("#play")).to_have_text("Resume tour")
        await dialog.get_by_role("button", name="Close").click()
        await expect(page.get_by_role("button", name="Pause tour")).to_be_visible()

        await page.get_by_role("button", name="Controls", exact=True).click()
        await expect(page.get_by_role("dialog", name="Controls")).to_be_visible()
        await page.keyboard.press("Space")
        await expect(page.get_by_role("dialog", name="Controls")).not_to_be_visible()
        await page.get_by_role("button", name="Credits", exact=True).click()
        credits = page.get_by_role("dialog", name="Sources and credits")
        await expect(credits).to_be_visible()
        await expect(credits).to_contain_text("CC BY-NC-SA 4.0")

    async def test_the_controls_box_shows_the_later_books_pieces_and_the_tour_keeps_its_place(self):
        page = self.page
        status = page.locator("#status")
        look = """() => ({ pos: __hog.probe(0, 0).pos, total: Math.floor(__hog.total), later: __hog.meshStats().later,
                          assets: __hog.groups().map((g) => g.asset) })"""
        hidden = await page.evaluate(look)
        await expect(status).to_contain_text(f"flyover 60 / {hidden['total']} s")
        await page.get_by_role("button", name="Controls", exact=True).click()
        dialog = page.get_by_role("dialog", name="Controls")
        box, close = dialog.get_by_role("checkbox", name="Show the Durmstrang ship"), dialog.get_by_role("button", name="Close")
        await expect(box).not_to_be_checked()
        await expect(close).to_be_focused()
        await page.keyboard.press("Tab")
        await expect(box).to_be_focused()
        await page.keyboard.press("Tab")               # the dialog keeps the focus: round to its first stop
        await expect(close).to_be_focused()
        await page.keyboard.press("Shift+Tab")
        await page.keyboard.press("Space")
        await expect(box).to_be_checked()
        # the tour is longer by its two stops, the first behind the camera here, and the camera has not moved
        await page.wait_for_function("(t) => Math.floor(__hog.total) > t", arg=hidden["total"])
        shown = await page.evaluate(look)
        self.assertTrue(shown["later"])
        self.assertEqual(set(shown["assets"]) - set(hidden["assets"]), {"ship", "tomb"})
        await expect(status).to_contain_text(re.compile(rf"flyover (6[1-9]|7\d) / {shown['total']} s"))
        moved = (await page.evaluate(look))["pos"]
        for before, after in zip(hidden["pos"], moved):
            self.assertAlmostEqual(before, after, delta=0.5)
        await box.click()
        await expect(box).not_to_be_checked()
        await expect(status).to_contain_text(f"/ {hidden['total']} s")
        back = await page.evaluate(look)
        self.assertEqual(back["assets"], hidden["assets"])
        for before, after in zip(hidden["pos"], back["pos"]):
            self.assertAlmostEqual(before, after, places=3)

    async def test_where_the_two_tours_part_the_switch_stays_near_and_switching_back_returns(self):
        # beside the ship's stop, and between the Shack and the lake, where one tour hops and the other goes by the tomb
        cases = [(True, t) for t in (27, 37, 405, 408, 411, 415)] + [(False, t) for t in (30, 46, 416, 420, 426, 440, 450)]
        found = await self.page.evaluate("""async (cases) => {
            const drawn = async () => { for (const f = __hog.frames + 2; __hog.frames < f;) await new Promise(requestAnimationFrame); return __hog.probe(0, 0).pos; };
            const off = (a, b) => Math.hypot(...a.map((v, i) => v - b[i])), out = [];
            for (const [on, t] of cases) {             // shown or hidden from the t-th second of the tour before
              __hog.later(!on); __hog.set(t); const here = await drawn();
              __hog.later(on); const there = await drawn(); __hog.later(!on);
              out.push([on, t, off(here, there), off(here, await drawn())]);
            }
            __hog.later(false); return out; }""", cases)
        for shown, t, jump, back in found:
            with self.subTest(shown=shown, second=t):
                self.assertGreater(jump, 5)             # the tours do part here
                self.assertLess(jump, SWITCH_M)
                self.assertLess(back, 0.5)

    async def test_playback_stats_and_native_keyboard_controls(self):
        page = self.page
        status = page.locator("#status")
        await expect(status).to_contain_text("flyover 60")
        await page.get_by_role("button", name="Forward 10 seconds").click()
        await expect(status).to_contain_text("flyover 70")
        await page.get_by_role("button", name="Back 10 seconds").click()
        await expect(status).to_contain_text("flyover 60")
        await expect(page.locator("#stats")).not_to_be_visible()
        await page.get_by_text("Stats", exact=True).click()
        await expect(page.locator("#stats")).to_be_visible()
        await expect(page.locator("#stats")).to_contain_text("above ground")
        renderer = await page.locator("#c").evaluate(
            "c => { const g=c.getContext('webgl2'), e=g.getExtension('WEBGL_debug_renderer_info');"
            "return e && g.getParameter(e.UNMASKED_RENDERER_WEBGL); }"
        )
        self.assertTrue(renderer)
        await expect(page.locator("#gpu-info")).to_have_text("GPU: " + renderer)
        slider = page.get_by_role("slider", name="Time of day")
        before = float(await slider.input_value())
        await slider.focus()
        await page.keyboard.press("ArrowRight")
        self.assertGreater(float(await slider.input_value()), before)
        await expect(status).to_contain_text("flyover 60")
        await page.locator("#c").focus()
        await page.keyboard.press("ArrowRight")
        await expect(status).to_contain_text("flyover 70")
        await page.keyboard.press("h")
        await expect(page.locator("#panel")).not_to_be_visible()
        await page.keyboard.press("h")
        await expect(page.locator("#panel")).to_be_visible()

    async def test_the_status_shows_the_whole_second_the_tour_is_at(self):
        # wrapping the tour time as ((t % total) + total) % total rounds some whole seconds down to the one before, and
        # which ones depends on the tour's length, so pick one that the tour's length rounds down, without the ship and the
        # tomb or with them
        page = self.page
        second = await page.evaluate("""() => {
            for (const shown of [false, true]) {
              __hog.later(shown); const T = __hog.total;
              for (let k = 1; k < T; k++) if (((k % T) + T) % T < k) return k;
            }
            return null; }""")
        if second is None:
            self.skipTest("neither tour's length rounds a whole second down")
        await page.evaluate("(k) => __hog.set(k)", second)
        await expect(page.locator("#status")).to_contain_text(f"flyover {second} /")

    async def test_a_camera_link_starts_free_flight_at_its_eye_and_view_moves_it(self):
        # the book register's scorecard links to ?eye=E,H,N&at=E,H,N&tod=H and moves its embedded page with __hog.view
        page = self.page
        lake = await page.evaluate("DATA.meta.lake")
        eye, at = [40.0, lake + 220.0, -520.0], [40.0, lake + 100.0, -300.0]
        url = page.url.split("?")[0] + "?pause=1&scale=0.35&tod=9.25&eye=%s&at=%s" % (
            ",".join(f"{v:g}" for v in eye), ",".join(f"{v:g}" for v in at))
        await page.goto(url)
        await self.wait_until_interactive()
        await expect(page.locator("#status")).to_contain_text("free flight")
        await expect(page.locator("#todTxt")).to_have_text("09:15")

        async def looks(eye, at):
            view = await page.evaluate("__hog.probe(0, 0)")
            d = [at[k] - eye[k] for k in range(3)]
            n = sum(v * v for v in d) ** 0.5
            for k in range(3):
                self.assertAlmostEqual(view["pos"][k], eye[k], places=3)
                self.assertAlmostEqual(view["rot"][6 + k], d[k] / n, places=4)
        await looks(eye, at)
        eye2, at2 = [-300.0, lake + 150.0, 200.0], [-100.0, lake + 40.0, 0.0]
        frames = await page.evaluate("([e, a]) => { __hog.view(e, a, 14); return __hog.frames; }", [eye2, at2])
        await page.wait_for_function(f"__hog.frames >= {frames + 3}")
        await expect(page.locator("#todTxt")).to_have_text("14:00")
        await looks(eye2, at2)

    async def test_frame_stats_use_wall_time_without_changing_movement_timing(self):
        page = self.page
        await page.get_by_text("Stats", exact=True).click()
        async with self.stepped_loop_clock():
            # a converged still view stops rendering and sampling frame gaps, so keep the tour moving
            await page.evaluate("() => { __hog.pause(false); for(let i=0;i<120;i++) __testClock.step(250); }")
            stats = page.locator("#stats")
            await expect(stats).to_contain_text("4 loop fps")
            await expect(stats).to_contain_text("median 250.0 ms")
            await expect(stats).to_contain_text("p95 250.0 ms")
            await expect(stats).to_contain_text("max 250.0 ms")
            await page.evaluate("() => { __testClock.step(1000); for(let i=0;i<9;i++) __testClock.step(250); }")
            await expect(stats).to_contain_text("p95 250.0 ms")
            await expect(stats).to_contain_text("max 1000.0 ms")
            await page.evaluate("() => { for(let i=0;i<130;i++) __testClock.step(250); }")
            await expect(stats).to_contain_text("max 250.0 ms")
            await page.evaluate("""() => {
              __hog.set(60); __hog.pause(false);
              for(let i=0;i<20;i++) __testClock.step(250);
            }""")
            await expect(page.locator("#status")).to_contain_text(re.compile(r"flyover 6[12] /"))

    async def test_converged_still_view_skips_rendering_until_scene_changes(self):
        page = self.page
        status = page.locator("#status")
        await page.get_by_text("Stats", exact=True).click()
        async with self.stepped_loop_clock():
            await page.evaluate("""() => {
              const proto = WebGL2RenderingContext.prototype, drawArrays = proto.drawArrays, drawElements = proto.drawElements;
              const drawArraysInstanced = proto.drawArraysInstanced, drawElementsInstanced = proto.drawElementsInstanced;
              window.__draws = 0;
              window.__meshDraws = 0;
              proto.drawArrays = function(...args) {
                __draws++;
                return drawArrays.apply(this, args);
              };
              proto.drawElements = function(...args) {
                __meshDraws++;
                return drawElements.apply(this, args);
              };
              // the mesh trees: their drawn crowns and their species meshes
              proto.drawArraysInstanced = function(...args) {
                __draws++;
                return drawArraysInstanced.apply(this, args);
              };
              proto.drawElementsInstanced = function(...args) {
                __meshDraws++;
                return drawElementsInstanced.apply(this, args);
              };
              for(let i=0;i<120;i++) __testClock.step(250);
            }""")
            await expect(status).to_contain_text("still")
            still = await page.evaluate("""() => {
              const draws = __draws, meshDraws = __meshDraws, frames = __hog.frames;
              __testClock.step(1000);
              for(let i=0;i<19;i++) __testClock.step(250);
              return {draws: __draws - draws, meshDraws: __meshDraws - meshDraws, frames: __hog.frames - frames};
            }""")
            self.assertEqual(still, {"draws": 0, "meshDraws": 0, "frames": 20})
            await expect(page.locator("#stats")).not_to_contain_text("max 1000.0 ms")

            slider = page.get_by_role("slider", name="Time of day")
            await slider.focus()
            await page.keyboard.press("ArrowRight")
            resumed = await page.evaluate("""() => {
              const draws = __draws, meshDraws = __meshDraws;
              for(let i=0;i<10;i++) __testClock.step(250);
              return [__draws - draws, __meshDraws - meshDraws];
            }""")
            self.assertGreater(min(resumed), 0)
            await expect(status).not_to_contain_text("still")

    async def test_gpu_details_unavailable_does_not_prevent_rendering(self):
        page = self.page
        await page.add_init_script("""(() => {
          const getExtension=WebGL2RenderingContext.prototype.getExtension;
          WebGL2RenderingContext.prototype.getExtension=function(name) {
            return name==="WEBGL_debug_renderer_info" ? null : getExtension.call(this,name);
          };
        })()""")
        await page.reload()
        await self.wait_until_interactive()
        await page.get_by_text("Stats", exact=True).click()
        await expect(page.locator("#gpu-info")).to_have_text("GPU: adapter details unavailable")
        await expect(page.locator("#stats")).to_contain_text("loop fps")

    async def test_mobile_layout_and_scrollable_dialog(self):
        page = self.page
        viewport = {"width": 390, "height": 844}
        await page.set_viewport_size(viewport)
        for selector in ("#title", "#panel", "#playback", "#credits", "#status"):
            with self.subTest(selector=selector):
                box = await page.locator(selector).bounding_box()
                self.assertGreaterEqual(box["x"], 0)
                self.assertLessEqual(box["x"] + box["width"], viewport["width"])
                self.assertLessEqual(box["y"] + box["height"], viewport["height"])
        await page.get_by_text("Stats", exact=True).click()
        box = await page.locator("#stats").bounding_box()
        self.assertGreaterEqual(box["x"], 0)
        self.assertLessEqual(box["x"] + box["width"], viewport["width"])
        self.assertLessEqual(await page.locator("#stats").evaluate("s => s.scrollWidth"), box["width"])
        await page.get_by_role("button", name="Controls", exact=True).click()
        dialog = page.get_by_role("dialog", name="Controls")
        await expect(dialog).to_be_visible()
        box = await dialog.bounding_box()
        self.assertGreaterEqual(box["y"], 0)
        self.assertLessEqual(box["y"] + box["height"], viewport["height"])
        self.assertLessEqual(
            await dialog.evaluate("d => d.scrollWidth"), box["width"],
        )
        await page.keyboard.press("Escape")
        self.assertTrue(await page.locator("#c").evaluate(
            "c => { const g=c.getContext('webgl2'), e=g.getExtension('WEBGL_debug_renderer_info');"
            "return e && !/swiftshader|llvmpipe|software|warp/i.test(g.getParameter(e.UNMASKED_RENDERER_WEBGL)); }"
        ))


# a GPU timer of the tests' own in place of the browser's (TIME_ELAPSED_EXT, 0x88BF), answering what __gpu.ns holds for
# a query, or, when `timed` is false, none
GPU_TIMER = """timed => {
  const proto = WebGL2RenderingContext.prototype, TIMER = 0x88BF, gpu = window.__gpu = {asked: [], ns: new Map()};
  const {getExtension, beginQuery, endQuery, getQueryParameter} = proto;
  proto.getExtension = function(name) {
    if (name !== "EXT_disjoint_timer_query_webgl2") return getExtension.call(this, name);
    return timed ? {TIME_ELAPSED_EXT: TIMER, GPU_DISJOINT_EXT: 0x8FBB} : null;
  };
  proto.beginQuery = function(target, q) { target === TIMER ? gpu.asked.push(q) : beginQuery.call(this, target, q); };
  proto.endQuery = function(target) { if (target !== TIMER) endQuery.call(this, target); };
  proto.getQueryParameter = function(q, what) {
    if (gpu.asked.includes(q)) return false;
    if (!gpu.ns.has(q)) return getQueryParameter.call(this, q, what);
    return what === this.QUERY_RESULT ? gpu.ns.get(q) : true;
  };
}"""

# the tour for `seconds` on a GPU `slow` times as slow as the NVIDIA laptop one (a frame there took about
# 4 + 24 scale^2 ms at 1920 x 1080), on a display of `hz`: a frame begins at the first refresh with at most one frame
# left on the GPU. Each frame's gap (ms) and the scale it was drawn at
PLAY = """([seconds, slow, hz]) => {
  const clock = __testClock, refresh = 1000 / hz, end = clock.now + 1000 * seconds, frames = [];
  for (let done = clock.now; clock.now < end;) {
    const gap = refresh * Math.max(1, Math.ceil((done - clock.now) / refresh - 1 - 1e-6));
    clock.step(gap);
    const scale = __hog.probe(0, 0).res[0] / document.getElementById("c").width, ms = slow * (4 + 24 * scale * scale);
    done = Math.max(done, clock.now) + ms;
    for (const q of __gpu.asked.splice(0)) __gpu.ns.set(q, 1e6 * ms);
    frames.push([gap, scale]);
  }
  return frames;
}"""


class ResolutionTestCase(FlyoverTestCase):
    """The adaptive resolution on GPUs of any speed, their frame times the tests' own."""
    QUERY, VIEWPORT = "?t=60", {"width": 480, "height": 280}       # whole pixels at every scale
    TIMED = True

    async def _launch(self):
        browser = await self.edge.launched()
        self.context = await browser.new_context(viewport=self.VIEWPORT, offline=True)
        await self.context.add_init_script(f"({GPU_TIMER})({str(self.TIMED).lower()})")
        await self._open()

    async def play(self, seconds, slow, hz=60):
        """(the scales the tour went through, in %; the share of its frames that came late)."""
        frames = await self.page.evaluate(PLAY, [seconds, slow, hz])
        scales = [round(100 * scale) for _, scale in frames]
        return [s for i, s in enumerate(scales) if i == 0 or s != scales[i - 1]], sum(g > 25 for g, _ in frames) / len(frames)

    async def assert_slow_gpus_keep_half(self):
        await self.page.evaluate("__hog.scale(0.5)")
        self.assertEqual((await self.play(20, 3.5))[0], [50])               # 35 ms a frame
        self.assertEqual((await self.play(20, 6))[0], [50, 45, 40, 35])     # 60 ms, and 42 at 35%
        self.assertEqual((await self.play(20, 3.5))[0], [35, 40, 45, 50])   # and back to 35 at half


class ResolutionTests(ResolutionTestCase):
    async def test_the_resolution_follows_the_room_the_gpu_has(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.5)")
            self.assertEqual(await self.play(15, 1), ([50, 55, 60], 0))     # 12.6 ms of 16.7, and up to 14.8 a step up
            path, late = await self.play(6, 1.5)                            # a heavier view: 19 ms at 60%
            self.assertEqual(path, [60, 50])
            self.assertLess(late, 0.03)
            self.assertEqual(await self.play(15, 1), ([50, 55, 60], 0))
            self.assertEqual(await self.play(20, 0.4), (list(range(60, 101, 5)), 0))

    async def test_a_gpu_too_slow_for_60_frames_a_second_keeps_half_the_resolution(self):
        async with self.stepped_loop_clock():
            await self.assert_slow_gpus_keep_half()

    async def test_a_gpu_that_was_slow_for_a_while_gets_its_resolution_back(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.4)")
            self.assertEqual((await self.play(5, 3.5))[0], [40, 45, 50])    # 27 ms to 35

    async def test_a_display_held_to_30_frames_a_second_costs_no_resolution(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.5)")
            self.assertEqual((await self.play(50, 0.4, hz=30))[0], list(range(50, 101, 5)))
            await self.page.evaluate("__hog.scale(0.25)")
            self.assertEqual((await self.play(5, 0.4, hz=30))[0][:6], list(range(25, 51, 5)))


class UntimedResolutionTests(ResolutionTestCase):
    """In a browser that has no GPU timer only late frames tell."""
    TIMED = False

    async def test_late_frames_lower_the_resolution_and_it_stays_under_the_one_that_failed(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.5)")
            path, late = await self.play(40, 1)
            self.assertEqual(path, [50, 55, 60, 65, 70, 75, 70])            # 17.5 ms at 75%
            self.assertLess(late, 0.01)

    async def test_a_gpu_that_was_slow_for_a_while_gets_its_resolution_back(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.5)")
            self.assertEqual((await self.play(3, 3))[0], [50])              # 30 ms: every frame late, at half already
            self.assertEqual((await self.play(28, 1))[0], [50])             # kept for RETRY_MS after the last one
            self.assertEqual((await self.play(6, 1))[0][:3], [50, 55, 60])

    async def test_a_fast_display_hides_no_late_frames(self):
        async with self.stepped_loop_clock():
            await self.page.evaluate("__hog.scale(0.5)")
            path, _ = await self.play(20, 1, hz=144)                        # 15.8 ms at 70% and 17.5 at 75%: some of the
            self.assertLessEqual(max(path), 75)                             # frames come 20.8 ms apart, none later

    async def test_a_gpu_too_slow_for_60_frames_a_second_keeps_half_the_resolution(self):
        async with self.stepped_loop_clock():
            await self.assert_slow_gpus_keep_half()


# makes the program whose shader source holds ?break= fail to compile, before the page's own script runs
BREAK_PROGRAM = """(() => {
  const marker = new URLSearchParams(location.search).get("break"), native = WebGL2RenderingContext.prototype.shaderSource;
  WebGL2RenderingContext.prototype.shaderSource = function(shader, source) {
    return native.call(this, shader, marker && source.includes(marker) ? source + "\\nbroken_on_purpose" : source);
  };
})()"""


class OpeningTests(FlyoverTestCase):
    async def test_a_program_that_fails_to_compile_shows_its_error_whichever_it_is(self):
        # every program is handed over at once and waited for later: the march's, the other passes', and last the
        # shading pass's two
        page = self.page
        await page.add_init_script(BREAK_PROGRAM)
        for marker in ("#define SPLIT_P1 1", "uniform sampler2D tG0, tG2;", "#define TREE_RECORD 1", "#define P3_LAND 1", "#define P3_BUILT 1"):
            with self.subTest(program=marker):
                await page.goto(PAGE.as_uri() + self.QUERY + f"&break={quote(marker)}")
                await page.wait_for_function("window.__hog && (__hog.error || __hog.ready)", timeout=START_TIMEOUT_MS)
                await expect(page.locator("#load")).to_have_class("err")
                await expect(page.locator("#loadMsg")).to_contain_text("Shader failed to compile:")
                await expect(page.locator("#loadMsg")).to_contain_text("broken_on_purpose")

    async def test_the_loading_screen_stays_until_the_gpu_has_drawn_the_first_frames(self):
        page = self.page
        await page.add_init_script("""(() => {
          const wait = WebGL2RenderingContext.prototype.clientWaitSync;
          window.__gpuBusy = true;
          WebGL2RenderingContext.prototype.clientWaitSync = function(...args) {
            return __gpuBusy ? this.TIMEOUT_EXPIRED : wait.apply(this, args);
          };
        })()""")
        await page.goto(page.url.split("?")[0] + "?t=60.9&scale=0.35")
        await page.wait_for_function("window.__hog && __hog.frames >= 2", timeout=START_TIMEOUT_MS)
        await page.wait_for_timeout(500)
        self.assertEqual(await page.evaluate("[__hog.ready, __hog.frames]"), [False, 2])
        await expect(page.locator("#load")).not_to_have_class("hide")
        await page.evaluate("__gpuBusy = false")
        await self.wait_until_interactive()

    async def test_the_tour_never_starts_before_its_opening_time(self):
        # a frame is stamped with the time it was due, which after a long load can lie seconds before the script reached
        # its first frame: the tour then opened that much early, on the last of the leg that closes its lap
        page = self.page
        await page.add_init_script("""(() => {
          const native = window.requestAnimationFrame.bind(window);
          let early = 2500;
          window.requestAnimationFrame = (callback) => native((now) => {
            if (callback.name !== "loop") return callback(now);
            const stamp = now - early; early = 0;
            callback(stamp);
          });
          WebGL2RenderingContext.prototype.clientWaitSync = function() { return this.TIMEOUT_EXPIRED; };
        })()""")
        await page.goto(page.url.split("?")[0] + "?t=60.9&scale=0.35")       # held by the GPU after its second frame
        await page.wait_for_function("window.__hog && __hog.frames >= 2", timeout=START_TIMEOUT_MS)
        await expect(page.locator("#status")).to_contain_text("flyover 60 /")


class SharedBrowserTests(unittest.TestCase):
    """OverlayTests' harness, on a blank page rather than the flyover."""

    def test_tests_share_one_browser_each_in_a_context_of_its_own(self):
        class Blank(OverlayTests):
            async def _open(self):
                self.page = await self.context.new_page()
                self.errors = []

            async def test_page(self):
                self.assertEqual(await self.page.evaluate("6 * 7"), 42)
                self.open_contexts = list(self.context.browser.contexts)
        first, second = Blank("test_page"), Blank("test_page")
        result = unittest.TestSuite([first, second]).run(unittest.TestResult())
        self.assertEqual(result.errors + result.failures, [])
        browser = first.context.browser
        self.assertIs(second.context.browser, browser)
        self.assertIsNot(second.context, first.context)
        self.assertNotIn(first.context, second.open_contexts)      # closed before the second test opened its own
        self.assertNotIn(second.context, browser.contexts)
        self.assertTrue(browser.is_connected())                     # still running for the next test

    def test_a_test_that_fails_to_start_takes_the_browser_with_it(self):
        class Failing(OverlayTests):
            async def _open(self):
                raise RuntimeError("the page failed to start")

            async def test_nothing(self):
                pass
        Failing.edge = SharedEdge()
        self.addCleanup(Failing.edge.close)
        test = Failing("test_nothing")
        result = unittest.TestSuite([test]).run(unittest.TestResult())
        self.assertEqual([trace.splitlines()[-1] for _, trace in result.errors],
                         ["RuntimeError: the page failed to start"])
        self.assertFalse(test.context.browser.is_connected())


if __name__ == "__main__":
    unittest.main()
