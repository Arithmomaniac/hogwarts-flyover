"""Mutations of the night sky that its rendering tests (src/test_render_sky.py) must catch: stars in a bright sky, the
sky frozen at one hour, the stars at their J2000 places without the precession, every star as bright as another or
white, the four cells nearest a ray read as one, and the loch mirroring none.

The page mutations rebuild the copy's page and need a browser (set HOG_GPU):

    python -X utf8 -m tools.mutate.run sky
"""
from tools.mutate.run import Mutation

SKY = "test_render_sky."
POSITIONS = (SKY + "StarPositionTests.test_the_stars_stand_where_an_independent_calculation_puts_them",)
TWILIGHT = (SKY + "TwilightTests.test_no_star_shows_while_the_sun_is_less_than_four_degrees_down",
            SKY + "TwilightTests.test_late_civil_twilight_shows_only_the_brightest_stars")
FIELD = (SKY + "StarFieldTests.test_every_star_the_eye_could_see_at_full_dark_is_drawn",)
MUTATIONS = [
    Mutation("stars in a bright sky", "template_c.html", "starLim: starLimit(-deg)", "starLim: starLimit(18)", TWILIGHT),
    Mutation("the sky frozen at one hour", "template_c.html", "const { lst } = skyClock(hBST), la = LAT * RAD",
             "const { lst } = skyClock(22.5), la = LAT * RAD", POSITIONS),
    Mutation("the stars at their J2000 places", "template_c.html", "const PRECESSION = precession(skyClock(0).d);",
             "const PRECESSION = precession(0);", POSITIONS),
    Mutation("every star as bright as another", "frag4.glsl", "float fl = exp2(-1.3287712 * (m - STAR_SAT)), ",
             "float fl = 1., ", (SKY + "StarLookTests.test_a_stars_light_falls_two_and_a_half_times_a_magnitude",)),
    Mutation("every star white", "template_b.html", "    if (bv === null) return [255, 255, 255];",
             "    if (true) return [255, 255, 255];", (SKY + "StarLookTests.test_an_orange_star_is_redder_than_a_white_one",)),
    Mutation("the four cells nearest a ray read as one", "frag4.glsl", "  for (int q = ZERO; q < 4; q++) {\n    int cell",
             "  for (int q = ZERO; q < 1; q++) {\n    int cell", FIELD),
    Mutation("the loch mirrors no stars", "frag5.glsl", "  gOut5 = vec4(r.mat == 2 && r.rmat == 0 ? stars : r.rn, r.rp.y);",
             "  gOut5 = vec4(r.rn, r.rp.y);", (SKY + "LochTests.test_the_loch_mirrors_the_stars",)),
]
