"""Mutations of the shading pass's two programs and of the page's wait for its programs. The compile-size gate
(src/test_shaders.py) must catch a shortcut for a cell of one class that inlines `surfCol` once more; the rendering tests,
pixels that neither program shades; the UI tests, a program whose failure the page never reports. All but the first draw
on the GPU that HOG_GPU names."""
from tools.mutate.run import Mutation

GATE = ("test_shaders.ShaderTests.test_the_shading_passs_programs_inline_to_no_more_than_their_bounds",)
EVERY_PIXEL = ("test_render_integrated.ShadingProgramsTests.test_every_pixel_is_shaded_in_each_frame",)
FAILURES = ("test_ui.OpeningTests.test_a_program_that_fails_to_compile_shows_its_error_whichever_it_is",)
MUTATIONS = [
    Mutation("a cell of one class shaded through a surfCol site of its own", "frag4.glsl",
             "  return classesCol(c, k, xz, pix) / soft;",
             "  return all(equal(c, c.xxxx)) ? surfCol(c.x, xz, pix) : classesCol(c, k, xz, pix) / soft;", GATE,
             rebuild=False),
    Mutation("the castle's pixels left to the other program", "frag5.glsl",
             "  if ((int(a0.y) & 7) < 4) discard; ", "  if ((int(a0.y) & 7) < 5) discard; ", EVERY_PIXEL),
    Mutation("the trees' pixels left to the other program", "frag5.glsl",
             "  if ((int(a0.y) & 7) > 3) discard;", "  if ((int(a0.y) & 7) > 2) discard;", EVERY_PIXEL),
    Mutation("a failed shading program goes unreported", "template_b.html",
             "  try { await linked(landP); await linked(builtP); }", "  try { await linked(landP); }", FAILURES),
    Mutation("the programs after the march's go unchecked", "template_b.html",
             "    for (const p of sent) if (p !== builtP && p !== landP) await linked(p);\n", "", FAILURES),
]
