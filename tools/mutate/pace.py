"""Mutations the adaptive resolution's and the opening's tests must catch: python -X utf8 -m tools.mutate.run pace, with
HOG_GPU set. The freeze that the early draws prevent shows only in tools.testrun's motion suite, which times frames alone
on the machine and so judges no mutation."""
from tools.mutate.run import Mutation

RESOLUTION, UNTIMED = "test_ui.ResolutionTests", "test_ui.UntimedResolutionTests"

MUTATIONS = [
    Mutation("full resolution at 36 frames a second", "template_c.html",
             "FULL_MS = 15.5, ROOM_MS = 14,", "FULL_MS = 45, ROOM_MS = 28,",
             (f"{RESOLUTION}.test_the_resolution_follows_the_room_the_gpu_has",)),
    Mutation("a slow GPU blurred for frames it cannot reach", "template_c.html",
             "to = Math.max(HALF, Math.min(scale - STEP,", "to = Math.max(0.25, Math.min(scale - STEP,",
             (f"{RESOLUTION}.test_a_gpu_too_slow_for_60_frames_a_second_keeps_half_the_resolution",)),
    Mutation("late frames blamed on the GPU whatever its time", "template_c.html",
             'const gpuTimer = adaptive ? gl.getExtension("EXT_disjoint_timer_query_webgl2") : null',
             "const gpuTimer = null",
             (f"{RESOLUTION}.test_a_display_held_to_30_frames_a_second_costs_no_resolution",)),
    Mutation("a resolution that failed tried again at once", "template_c.html",
             "RETRY_MS = 30000;", "RETRY_MS = 0;",
             (f"{UNTIMED}.test_late_frames_lower_the_resolution_and_it_stays_under_the_one_that_failed",)),
    Mutation("late frames at half never forgotten", "template_c.html",
             "to = Math.max(HALF, scale - STEP); }", "to = Math.max(HALF, scale - STEP); settled = to !== scale; }",
             (f"{UNTIMED}.test_a_gpu_that_was_slow_for_a_while_gets_its_resolution_back",)),
    Mutation("a GPU slow for a while left below half", "template_c.html",
             "if (slow * (up / scale) ** 1.5 < SLOW_MS) to = up;", "if (slow < 28) to = up;",
             (f"{RESOLUTION}.test_a_gpu_that_was_slow_for_a_while_gets_its_resolution_back",)),
    Mutation("a fast display's late frames missed", "template_c.html",
             "LATE_MS = 20,", "LATE_MS = 25,",
             (f"{UNTIMED}.test_a_fast_display_hides_no_late_frames",)),
    Mutation("the page shown while the GPU still draws its first frames", "template_c.html",
             "if (gl.clientWaitSync(opening, 0, 0) === gl.TIMEOUT_EXPIRED) {", "if (false) {",
             ("test_ui.OpeningTests.test_the_loading_screen_stays_until_the_gpu_has_drawn_the_first_frames",)),
    Mutation("the tour set back by a first frame stamped early", "template_c.html",
             "const frameMs = Math.max(now - last, 0);", "const frameMs = now - last;",
             ("test_ui.OpeningTests.test_the_tour_never_starts_before_its_opening_time",)),
]
