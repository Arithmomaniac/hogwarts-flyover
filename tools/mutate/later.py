"""Mutations that the tests of the later books' hidden pieces must catch: a piece shown by default or left in one pass, its
lights lit or its shadow kept after it is hidden, the tour stopping at what is hidden or losing its place when the pieces
come and go, or going far from it where the tours with and without them part: python -X utf8 -m tools.mutate.run later, with HOG_GPU set."""
from tools.mutate.run import Mutation

PIECES = "test_render_later.LaterPiecesTests."
OPENING = (PIECES + "test_the_page_opens_without_them_unless_asked",)
FRAME = (PIECES + "test_a_hidden_piece_is_in_neither_the_pre_pass_nor_the_g_buffer",)
SHADOW = (PIECES + "test_a_hidden_piece_casts_no_shadow",)
TOUR = "test_render_tour.TourFramingTests."
BOX = ("test_ui.OverlayTests.test_the_controls_box_shows_the_later_books_pieces_and_the_tour_keeps_its_place",)
PART = ("test_ui.OverlayTests.test_where_the_two_tours_part_the_switch_stays_near_and_switching_back_returns",)

MUTATIONS = [
    Mutation("the later books' pieces shown by default", "template_b.html",
             'let laterOn = Q.get("later") === "1";', 'let laterOn = Q.get("later") !== "0";', OPENING),
    Mutation("the passes draw every group", "template_b.html",
             "groups: all.groups.filter((g) => shown(g.levels[0][0])),", "groups: all.groups,",
             FRAME + SHADOW + (PIECES + "test_a_hidden_piece_has_no_reflection",)),
    Mutation("the depth pre-pass alone draws every group", "template_c.html",
             '    for (const c of picked("main")) {                 // exactly the chunks drawMeshes draws\n',
             "    for (const c of meshUpload.groups.flatMap((g) => g.levels[g.pick.main ?? 0])) {\n", FRAME),
    Mutation("the shadow layers keep the last selection", "template_b.html", "{ gen: ++meshGens,", "{ gen: 1,", SHADOW),
    Mutation("a hidden piece's light points drawn", "template_b.html",
             "count: laterOn ? lights.count : lights.early }", "count: lights.count }",
             (PIECES + "test_a_hidden_pieces_lights_are_out",)),
    Mutation("the light points of the later pieces not last", "template_b.html",
             "new Float32Array(early.concat(late))", "new Float32Array(late.concat(early))",
             (PIECES + "test_a_hidden_pieces_lights_are_out",)),
    Mutation("the tour stops at hidden pieces", "template_c.html",
             "WP.filter((w) => later || !w[7])", "WP", (TOUR + "test_the_tour_captions_the_stops_it_makes",)),
    Mutation("the tour keeps its time, not its place", "template_c.html",
             "    simT = b0 + (j + (share - B[j]) / (B[j + 1] - B[j])) / N * (b1 - b0);\n", "", BOX),
    Mutation("the tour keeps its share of the time, not of the way", "template_c.html",
             "way.push(way[i - 1] + Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]));", "way.push(way[i - 1] + 1);", PART),
    Mutation("the dialogs' focus skips the box", "template_c.html",
             'dialog.querySelectorAll("button, a[href], input")', 'dialog.querySelectorAll("button, a[href]")', BOX),
]
