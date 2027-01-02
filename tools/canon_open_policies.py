"""Pass conditions for the measurements of rows whose last judged result was a failure or stayed unsettled. Standard library
only: the Pages reader imports this through canon_evidence.

Where a number comes from is said each time, as in canon_part_policies.py. "The register's" is in the row's own accepted
check. "Our convention" was set from the statement's wording alone by a reviewer who had seen no measurement (30 December
2026), or, where it says "ours, set with the condition", by the author before measuring; none of these is the owner's number,
and none is the book's. Where a result falls between a convention and the loosest fair reading given beside it, the
procedure leaves the row unsettled for the owner instead of failing it. An "accepted" condition is the owner's: he set it
later that day by accepting what had been measured, and it says what had been asked for first."""

import functools

from tools.canon_part_policies import READ_BEFORE, least, least_m, limit as part_limit, most, most_m, policy, ruled

accepted = functools.partial(ruled, day=30)


def limit(procedure, metric):
    """The limit a policy here puts on one of its values."""
    return part_limit(procedure, metric, POLICIES)



SEEN = READ_BEFORE + " "
DRAWN = (
    " Trees are tried by the shapes the page draws, near and far; where those disagree about enough of the view to change "
    "the result, the row stays unsettled."
)
SEARCH = " A search: if no place is found the row stays unsettled."
BOTH_DRAWINGS = "Trees are tried by the shapes the page draws, near and far, and a view counts only where both let it by."
UPPER_BODY = "A person counts as seen when head, shoulders and chest are in clear view, as before."

POLICIES = {
    # ------------------------------------------------------------ the first-years' arrival
    "train-wild-country-v1": policy(
        "ps6-approaches-rail-run-through",
        "d6b62713ec340edc87047b80e76b0f708f2fc838c7a418296fc9f6a63eb7dc75",
        "Woods and mountains along the line into the station",
        [
            least("wooded", 25, 2),
            least("mountains", 50, 2),
            least_m("line", 3000),
        ],
        "The register's: the last 3 km of line, a quarter of it beside trees, and a skyline at least 3 degrees above "
        "level on either side. The ruling of 30 December: the 1.1 km that the scene lays is not enough, so the "
        "register's 3 km decides. Trees beside the line are a stand of at least five trunks within 50 m of it: our "
        "convention for the 50 m, and ours, set with the condition, for the five. The skyline must hold on both "
        "sides over at least half of the run: ours, set with the condition.",
        {
            "wooded": "Share of the line with a stand of trees within 50 m",
            "mountains": "Share of the line with a skyline of 3 degrees or more on both sides",
            "line": "Length of line the scene lays",
        },
        "The line from where it comes out of the hill to the platform and round the loop, every 10 m, from an eye 3 m above "
        "the track bed, which is 2.5 m above the rails; the ground to 30 km.",
        "Only the line the scene lays is tested, not the journey before it. Trees may hide the skyline from a window.",
        {"wooded": "%", "mountains": "%"},
        known=SEEN + "They say the scene's line is a loop of about 435 by 425 m with a portal 180 m up the main line."
        " The owner ruled on it on 30 December 2026, after seeing: the scene lays 1.1 km of line, with woods beside "
        "60% of it and mountains on both sides all along it.",
    ),
    "castle-first-sight-v1": policy(
        "ps6-castle-opens-view-first",
        "6ceb5d616582b1f017c2a4018eb1d1de3fd6c2f57215ddc42abb751f43a2c4f6",
        "Where the castle first comes into view on the first-years' way",
        [
            accepted(most("seen_before", 11.35), "The register's check had asked for at most 5%."),
            least("seen_at_end", 30, 3),
            most_m("first_sight_from_end", 20),
            least("bend", 30, 3),
        ],
        "The ruling of 30 December accepts the 11.3% of the castle's upper parts that shows from the arriving train "
        "as a glimpse; the limit is that figure to its last digit. The register's check had asked for at most 5% "
        "from the train as it comes in, the platform and the walk before its last stretch. It asks for at least 30% "
        "from the walk's end, counted as the check counts them: the points that no ground, tree or other building "
        "hides. Our conventions: the first proper sight, 30% again, comes within 20 m of the walk's end, after a "
        "turn of at least 30 degrees within 20 m of path. If the most seen before is over the ruling's figure but "
        "under 30%, the row stays open.",
        {
            "seen_before": "Most of the castle in view before the last 40 m",
            "seen_at_end": "...and from the walk's end",
            "first_sight_from_end": "First place with 30% in view, before the walk's end",
            "bend": "Sharpest turn within 20 m of path over the last 40 m",
            "seen_from_train": "Most in view from the line or the platform",
        },
        "The line from the hill to the front of the first coach at the platform, every metre from eyes 3 m above the track bed "
        "on both sides (2.5 m above the rails, between a seated and a standing passenger's); the platform; and the first-years' "
        "walk every 4 m from eyes 1.6 m up. The 150 points on the castle more than 10 m above its platform that the site's own "
        "test of the arrival uses.",
        "The coaches' own walls do not count as hiding anything." + DRAWN,
        {"seen_before": "%", "seen_at_end": "%", "bend": "degrees", "seen_from_train": "%"},
        known=SEEN + "They say that the castle's top shows from 16 of 121 places on the line."
        " The owner ruled on it on 30 December 2026, after seeing: up to 11.3% showed from the arriving train, and "
        "pictures taken from that window. He called it borderline.",
    ),
    "first-years-downhill-v1": policy(
        "ps6-downhill-walk-station-first",
        "67500335815ee9e5854bea444ef68da837b2878a04d3ab7ef05662c523d1c854",
        "How far and how steeply the first-years' walk goes down",
        [least_m("fall", 5), least("steepest", 15, 2)],
        "The register's fall of at least 5 m. For the slipping, 15 degrees over 5 m of path somewhere on it: our convention. If "
        "the steepest 5 m lie between 5 and 15 degrees, wet earth might do it and the row stays unsettled for the owner.",
        {
            "fall": "From the platform's way out down to the shore",
            "steepest": "Steepest 5 m of the way down",
            "climb": "Climbs on the way, added up",
            "length": "Length of the walk",
        },
        "The walk as the build traces it, on the page's ground every metre.",
        "How wet or rough the path is, is not measured.",
        {"steepest": "degrees"},
        known=SEEN + "They say the walk is 266.7 m long and loses 7.6 m.",
    ),
    "first-view-castle-v1": policy(
        "ps6-first-view-across-lake",
        "b34c85aa1bcf4e6c9b4fa9ab620316cf6c83f40a47cd61bd80cd3f0260ecc618",
        "The castle across the water from the end of the first-years' walk",
        [
            least("seen_at_end", 100 * 20 / 60, 3),
            most("seen_farther_back", 100 * 2 / 60),
            least("towers_in_view", 5),
            least("turrets_in_view", 2),
            least("towers_in_all", 10),
            least_m("castle_long", 250),
            least("looks_wide", 10, 0.5),
            least_m("base_above_water", 20),
            least("over_water", 50, 5),
        ],
        "The register's ten towers or turrets and 250 m of castle, and its sudden view: a third of the castle's "
        "points show from the walk's end, and from 16 m back or more at most 2 in 60, counted as for the first "
        "sight. The ruling of 30 December: a view that builds up over the last 28 m is not sudden. Our conventions "
        "for what shows from the shore: at least five of them half in view, two of those turrets, the castle at "
        "least 10 degrees wide, and its foot at least 20 m above the water. Half in view is half of what a tower "
        "would show from there if nothing but the castle itself stood in front of it. A turret is a round under 3 m "
        "in radius, and at least half of the way there lies over the lake: ours, set with the condition.",
        {
            "seen_at_end": "The castle in view from the walk's end",
            "seen_farther_back": "Most of it in view from 16 to 60 m before that",
            "towers_in_view": "Towers and turrets at least half in view",
            "turrets_in_view": "...of them turrets",
            "towers_in_all": "Towers and turrets the castle has",
            "castle_long": "The castle's length",
            "looks_wide": "How wide it looks from the shore",
            "base_above_water": "Its platform above the lake",
            "over_water": "Share of the way to it that lies over the lake",
        },
        "One pair of eyes 1.6 m above the walk's last point, turning the head; each tower's side towards the shore from the "
        "castle's platform up. The places farther back are 16, 28, 40 and 60 m before that point.",
        DRAWN.strip(),
        {
            "seen_at_end": "%",
            "seen_farther_back": "%",
            "towers_in_view": "towers",
            "turrets_in_view": "turrets",
            "towers_in_all": "towers",
            "looks_wide": "degrees",
            "over_water": "%",
        },
        known=SEEN + "They say that the platform rises 7.3 degrees from there and the castle's top 20.7."
        " The owner ruled on it on 30 December 2026, after seeing: the view is there from the walk's end, but 13% of "
        "the castle showed from 16 m back and 9% from 28 m.",
    ),
    "ivy-opening-v1": policy(
        "ps6-low-opening-cliff-screened",
        "67d7a6513cd441cb49461650f064c91328fdca40c9270d35d8c7e46338bec0c3",
        "Ivy over the opening in the cliff, from a boat",
        [least_m("opening_wide", 3), least("hidden", 95, 3)],
        "The register's 3 m of open arch at the water. Hidden is at least 95% of the opening covered, all the way in to 10 m "
        "from it: our convention. The register also accepts an opening partly concealed, so from 50% to 95% the row stays "
        "unsettled for the owner.",
        {
            "opening_wide": "Width of the open arch at the water",
            "hidden": "Least of the opening hidden on the way in, by ivy or by the cliff",
            "hidden_far": "...from 60 m out",
        },
        "Eyes 1.2 m above the water on the line from the first-years' shore to the opening, every 5 m from 60 m to 10 m out; a "
        "grid of points every 10 cm over the opening between the water and the arch.",
        "The boats are left out of the scene by an earlier ruling.",
        {"hidden": "%", "hidden_far": "%"},
        known=SEEN + "They say the arch is 4.5 m wide. The build's own notes on how far the ivy spreads were read too.",
    ),
    "harbour-passage-v1": policy(
        "ps6-opening-let-boat-continue",
        "232a0fc9edca54cb60ecf889fcca314947b5a3f02bac2266a8a05a286a3d8c25",
        "How far a boat's way runs on behind the opening",
        [least("rays_past_10m", 50, 5)],
        "The register's: most lines from a boat's eye just outside run on more than 10 m past the mouth, as into a passage.",
        {
            "rays_past_10m": "Lines that run on more than 10 m past the mouth",
            "deepest": "Farthest any line gets past the mouth",
        },
        "The register's eyes, 0.9 and 1.2 m above the water and 4 m out, and 54 lines into the open channel from each.",
        "The scene closes the opening on purpose, as a recess. The boats are left out by an earlier ruling.",
        {"rays_past_10m": "%"},
        known="The audits had found that a stone wall closes the channel 10 m in, and that the row does not hold.",
    ),
    # ------------------------------------------------------------ the lake and its shore
    "shaded-shallows-v1": policy(
        "ps16-lake-warm-shallows-wade",
        "8c0a77f76c0011727d970fd55f5c59e84f2963afcd32211569faeb9aa7710889",
        "Grassy banks with shade and shallows",
        [least("wading_banks", 20), least("shaded_banks", 1)],
        "The register's: at least 20 grassy banks with water under 0.6 m deep 4 m out. The shade is our convention: at least one "
        "of those has a tree's crown over at least a square metre of its grass. A bank's grass comes within 4 m of the water, as "
        "elsewhere in this scorecard, and every bank counted must be reached on foot from the castle's steps.",
        {
            "wading_banks": "Grassy banks with water under 0.6 m deep 4 m out",
            "shaded_banks": "...with a tree's crown over their grass",
            "nearest": "The nearest of those from the main steps, on foot",
        },
        "Every place 2 m or so apart along the lake's shore with lawn or meadow within 4 m of the water, which a strip of shingle "
        "mostly parts from it; the trees the page stands.",
        "How warm the water is cannot be shown.",
        {"wading_banks": "banks", "shaded_banks": "banks"},
        known=SEEN + "They count 742 grassy banks.",
    ),
    "far-bank-figure-v1": policy(
        "ps20-figure-lakes-far-bank",
        "759a16edaadda629b42df608596686478eeea23ec2eea5262ec41eb9a18ff68b",
        "Someone on the lake's far bank, seen across the water",
        [least("places", 5)],
        "The register's bush, 298 m on foot from the hut, and the bank 66 m across from it, 353 m from the Willow. The scene marks "
        "neither, so the ten pairs of facing banks most like those three figures are tried, and half of them must do: ours, set "
        "with the condition. "
        + UPPER_BODY
        + " Each is seen from the other. The register's: at least 80% of the line lies over water and the two banks face each "
        "other. Our conventions: at most 500 m apart, with at least 20 m of water between, unbroken from one to the other.",
        {
            "places": "Of the ten pairs of banks, those that will do",
            "across": "The most like the register's of them, bank to bank",
            "over_water": "Share of its line over water",
            "walk_from_willow": "Walk to the one from the Willow",
            "walk_from_hut": "Walk to the other from the hut",
        },
        "Banks within 600 m on foot of the Willow and of the hut, every 8 m.",
        "That the creature gallops over the water is magic; only its way is tested." + DRAWN,
        {"places": "pairs", "over_water": "%"},
        known=SEEN
        + "They give one such pair, 66 m apart with 97% of the line over water. An earlier form of this measurement had "
        "been run and found many pairs elsewhere on the lake.",
    ),
    "lake-edge-on-run-v1": policy(
        "poa21-harry-sees-dementors-converging",
        "623d36f073f295178f3abc4e25258dd2fca9adf14e6a2df99c33fb0b6c1b404e",
        "The lake's edges in view on the run from the hut's door",
        [least_m("run_in_view", 1)],
        "By the ruling of 26 November the sighting can come anywhere on the run. Our conventions: over at least 1 m of it, at "
        "least 5 m of the lake's edge is in view with people standing at both ends of that stretch. "
        + UPPER_BODY
        + " The lake's surface shows beside them. Ours, set with the condition: those people stand at least 20 m from the "
        "runner, and the run stops counting 5 m short of the water.",
        {
            "run_in_view": "How much of the run has the lake's edge in view",
            "first_view": "First such place, from the hut's door",
            "run": "The whole run, from the hut's front door to the bank",
            "edge_in_view": "Most of the lake's edge in view at once",
        },
        "The shortest way over open ground from the hut's front door to the bank most like the register's bush, every metre from eyes 1.6 m up; the lake's "
        "edge every 2.5 m within 300 m.",
        "The Dementors are not in the scene, nor a bush where the run ends; people of 1.75 m stand for the Dementors."
        + DRAWN,
        known=SEEN + "They found that no eye at the door itself sees the lake's banks.",
    ),
    "shore-cover-two-banks-v1": policy(
        "poa21-lakeshore-reached-willow-castle",
        "0cc71ae90abab1faafc9e063edf404d9c2e46fde3305934dbffcba160eacb345",
        "Cover on the shore, the far bank, the West Tower and the windows to its right",
        [
            least("places", 1),
        ],
        "All from one place, reached on foot from the Willow, behind a hedge or bush at least 1.2 m high and 1 m "
        "wide and at most 2 m from the water: our convention. A person counts as seen when head, shoulders and chest "
        "are in clear view, as before. The register's: someone on the far bank is seen on a line at least 80% over "
        "water, and at least three of the castle's upper windows show to the right of the West Tower. Our "
        "conventions: half of the tower is in view, and the windows lie within 60 degrees of it. The ruling of 30 "
        "December: the row fails while no place qualifies.",
        {
            "places": "Places that qualify",
            "across": "The best of them, from the far bank",
            "tower_in_view": "West Tower in view from it",
            "windows_to_right": "Upper windows in view to the tower's right",
            "walk_from_willow": "Walk to it from the Willow",
        },
        "Every hedge or bush that stands within 2 m of the lake, from the ground within 1.5 m of it, from eyes 1.6 m up.",
        "What the bush hides one from is measured for another statement. " + BOTH_DRAWINGS,
        {"places": "places", "tower_in_view": "%", "windows_to_right": "windows"},
        known=SEEN
        + "They give a bush 298 m on foot from the hut and a far bank 66 m away. Hedges by the lake had been seen in "
        "the scene."
        " The owner ruled on it on 30 December 2026, after seeing: the only hedges at the water stood east of the "
        "castle, and none had the tower in view.",
    ),
    "shore-hiding-v1": policy(
        "ootp38-possible-hide-waters-edge",
        "ff911b762f55d977ac0c32962c2da64a0192d22857960e9791cc0fb6fb8e6856",
        "Cover to hide behind at the water's edge",
        [least("places", 1)],
        "The register's: growth at the bank within 400 m of the main steps' foot, in a straight line. Our conventions: at least 1.2 m high, 1 m long "
        "and at most 2 m from the water, and it hides someone crouching on its water side from an eye 1.6 m up on the land side. "
        "That side of it can be walked to from the steps.",
        {
            "places": "Places that qualify",
            "from_steps": "The nearest of them from the main steps, on foot",
            "growth_high": "Height of the growth there",
            "hidden": "How much of someone crouching it hides from the land",
        },
        "Every hedge, bush and tree within 2 m of the lake; a body 0.5 m wide and 1.1 m high crouched on its water side; eyes "
        "5, 10 and 20 m off on the land side, over 90 degrees.",
        "Only growth the scene builds or stands is tried, not the grass." + SEARCH,
        {"places": "places", "hidden": "%"},
        pass_only=True,
        known=SEEN + "Hedges by the lake had been seen in the scene.",
    ),
    "lake-bottom-lost-v1": policy(
        "gof12-lake-deep-swimmer-soon",
        "f0e792e4f6bc95f99cefd40213f85e67aef8ce62b3fd081d3c853a6492fa194d",
        "How soon a swimmer loses sight of the bottom",
        [
            least_m("deepest", 5.5),
            accepted(most_m("out_from_typical_bank", 17.0, uncertainty=0.0), "A blind reviewer had asked for 10 m."),
        ],
        "The register's three fathoms (5.5 m) at the deepest. The page lets a bed's colour through the water less by "
        "depth, and at 5% of it the bed is out of sight: our convention. The ruling of 30 December accepts 17 m out "
        "from the typical bank as soon. A blind reviewer had asked for 10 m. If it takes longer than that from the "
        "typical bank but not from the best, the row stays open.",
        {
            "deepest": "Deepest water in the lake",
            "out_from_typical_bank": "How far out the bottom is lost, from the middling bank",
            "out_from_best_bank": "...and from the bank where it comes soonest",
            "lost_at": "Depth at which the bottom is lost",
        },
        "Straight ways out from every bank of the lake, square to the shore, looking straight down.",
        "How well a swimmer's eyes see under water, and a bed much paler than the rest, are not measured.",
        known=SEEN + "They say that 4.6 m of water is reached 16 to 20 m from the shore, and that the lake is 12 m deep."
        " The owner ruled on it on 30 December 2026, after seeing: the bottom was out of sight 17 m from a typical "
        "bank and 7 m from the best.",
    ),
    "lake-bed-unseen-v1": policy(
        "gof26-away-edge-deep-water",
        "23539c4b9f37362ddf8faecf7759aaeb6f27e587b5e91a9b46f83668580609a9",
        "Where the lake's bed is out of sight",
        [least("bed_unseen", 50, 3)],
        "The bed is out of sight where 5% or less of its colour comes through the water: our convention. Away from the shore is "
        "more than 20 m from it, and the bed must be lost over at least half of that water: ours, set with the condition.",
        {
            "bed_unseen": "Share of the lake more than 20 m out where the bed cannot be seen",
            "lost_at": "Depth at which it is lost",
            "median_depth": "Middling depth there",
        },
        "The whole lake, looking straight down.",
        "At a slant the bed is lost sooner; how the sky's reflection hides it is not counted.",
        {"bed_unseen": "%"},
        known=SEEN + "They say that the lake's median depth is about 7.2 m.",
    ),
    "tomb-reflection-v1": policy(
        "hbp30-under-shoreside-beech-look",
        "8412e9fd745af255295c4e85ffe0a1a4a2ed919bd4e448ca636d737d073824a8",
        "The tomb and its reflection from beside a beech on the shore",
        [least("places", 1), least("wider_places", 10)],
        "Our conventions: within 2 m of the trunk of a beech that stands at most 5 m from the water, half of the tomb is in view "
        "and half of its image in the water too. The register's: at least half of the line there lies over water. The register "
        "asks for ten places within 12 m of a tall broadleaf, on low banks within reach of the main steps; those counted here are "
        "round beeches within 15 m of the water, at most 1.5 m above it. With "
        "only one of the two the row stays unsettled for the owner.",
        {
            "places": "Beeches that qualify",
            "tomb_in_view": "Most of the tomb in view beside one",
            "reflection_in_view": "...and of its reflection from the same place",
            "beech_from_water": "That beech from the water",
            "wider_places": "Places within 12 m of a beech near the shore that qualify",
        },
        "Every beech within 15 m of the lake; eyes 1.6 m up all round its trunk; the tomb where the scene keeps it, and rays by "
        "way of the water, clear on both legs, past the plain trees of the page's mirror on the second.",
        "The tomb is hidden until a visitor asks for it; it is measured where it stands." + DRAWN,
        {"places": "beeches", "tomb_in_view": "%", "reflection_in_view": "%", "wider_places": "places"},
    ),
    # ------------------------------------------------------------ the castle
    "front-doors-slope-v1": policy(
        "cos5-main-entrance-substantial-oak",
        "3b617c0aa5a44d7626cf5307b79daa3a0b64cb8488a85d5f248314fbb373ab8c",
        "The oak front doors at the top of the grass slope from the Willow",
        [
            least_m("doorway_wide", 3),
            least_m("doorway_high", 5),
            least("oak", 100),
            least_m("rise", 1),
            accepted(least("grass", 83.35), "A blind reviewer had asked for 80%, give or take 5."),
            most_m("higher_on_the_way", 0),
        ],
        "The register's: oak double doors in a doorway at least 3 m wide and 5 m high. The ruling of 30 December "
        "accepts the 83.4% of the way that is grass; the limit is that figure to its last digit. A blind reviewer "
        "had asked for 80%, give or take 5, so between 75% and the ruling the row stays open. Our conventions: the "
        "ground rises at least 1 m from the Willow to the steps' foot, and it may dip. The doors are at its top if "
        "no ground on the way lies higher than their threshold: ours, set with the condition.",
        {
            "doorway_wide": "The doorway's width",
            "doorway_high": "...and height",
            "oak": "Share of the leaves that is oak",
            "rise": "From the ground by the Willow up to the steps' foot",
            "grass": "Share of the way over grass",
            "higher_on_the_way": "Highest ground on the way over the doors' threshold",
        },
        "The shortest way over open ground from the Willow to the foot of the main steps, every 2 m.",
        "Iron straps on the leaves are not counted against the oak.",
        {"oak": "%", "grass": "%"},
        known=READ_BEFORE
        + " The owner ruled on it on 30 December 2026, after seeing: 83.4% of the way was grass, and everything else "
        "met its limit.",
    ),
    "courtyard-step-v1": policy(
        "cos6-castle-contains-open-air",
        "6e2c99b2af054355694686ca7d23b68250809fbfdc8d3866c150309fe9890810",
        "A stone step to sit on in a castle court",
        [least("courts_with_step", 1)],
        "The register's: a court of at least 60 square metres, open to the sky and enclosed by the castle; the garden under the "
        "Head's tower will do. A step to sit on is stone, 0.15 to 0.6 m above where the feet rest, which may be a lower step: "
        "our convention. At least 0.45 m wide and 0.25 m deep: ours, set with the condition.",
        {
            "courts_with_step": "Courts with such a step",
            "court": "Size of the largest of them",
            "step_high": "Height of its best step above the ground or step before it",
        },
        "Every level stone surface in every enclosed court.",
        "Whether the court is the one in the story is not known.",
        {"courts_with_step": "courts", "court": "m2"},
        uncertainty=0.05,
    ),
    "lawn-top-lake-middle-v1": policy(
        "gof15-lawn-top-before-castle",
        "74890c40dac0774570825789cdbdb70829e8f1845c7895e92cf8996e0941cc46",
        "The lake's middle from the lawn before the front doors",
        [least("middle_in_view", 50, 5)],
        "By the ruling of 26 November the lawn is the one at the top of the slope before the doors; the register takes it as "
        "within 75 m of the doors' axis. Half of a round of water 10 m across about the lake's middle, its centre included, from "
        "one place: our convention.",
        {
            "middle_in_view": "Most of the lake's middle in view from one place",
            "if_trees_allow": "The same, if trees the drawings disagree about let it by",
            "places": "Places tried on the lawn",
            "nearest_view": "Nearest lawn from the doors' axis that does see it",
        },
        "The grass within 75 m of the doors' axis, 3 to 75 m out from the steps' foot and no more than 3 m below it, every 4 m, "
        "from eyes 1.6 m up. The lake's middle is its point farthest from any shore. Lawn outside that is tried as well, for "
        "the last figure only.",
        "The whirlpool is not in the scene." + DRAWN,
        {"middle_in_view": "%", "if_trees_allow": "%", "places": "places"},
        known=SEEN
        + "They found the middle hidden by the castle's south-west range from every place they tried within 75 m of "
        "the axis, and in view from lawn 90 to 135 m along the front.",
    ),
    "owlery-bare-windows-v1": policy(
        "gof15-windows-circular-owlery-open",
        "9bebd4ef74a6872b83e90d2318a11d62437d837e6ff2eef03904ba7254a79d59",
        "Glass in the round Owlery's windows",
        [most("glazed_windows", 0), most("out_of_round", 10, 1)],
        "The register's, and our convention: none of the round room's windows has glass in it. The room is round if its wall "
        "stays within 10% of one radius: ours, set with the condition.",
        {
            "glazed_windows": "Windows of the top storey with glass",
            "windows": "Windows of the top storey",
            "out_of_round": "How far the wall strays from a round",
        },
        "The top storey of the West Tower.",
        "The room behind the windows is not modelled.",
        {"glazed_windows": "windows", "windows": "windows", "out_of_round": "%"},
        known="The audits had found glass in them, and the row does not hold.",
    ),
    "ship-topsail-v1": policy(
        "gof29-least-suitably-placed-upper",
        "aac736dbb4a8340fe90b3dcba6364b14a803ad5f28497ef1993579d7856352ed",
        "The ship's topmost sail from the castle's upper windows",
        [least("sail_in_view", 50, 5)],
        "From one upper window half of the sail is in clear view: our convention. If 10% to 50% shows, the row stays unsettled "
        "for the owner.",
        {
            "sail_in_view": "Most of the topmost sail in view from one window",
            "if_trees_allow": "The same, if trees the drawings disagree about let it by",
            "windows": "Upper windows with half of it in view",
        },
        "Every upper window that faces the ship, from the middle of its glass and its corners; the sail where the ship lies "
        "moored, with the ship's own masts in the way where they are.",
        "The ship is hidden until a visitor asks for it; it is measured where it lies. Which window is meant is not known."
        + DRAWN,
        {"sail_in_view": "%", "if_trees_allow": "%", "windows": "windows"},
        known=SEEN + "One audit had found windows with a clear line to a point 2 m under the masthead.",
    ),
    "carriage-steps-v1": policy(
        "ootp11-stone-steps-rise-approach",
        "8d2e24f24a6799d0c9da5e8f1e08a114f0af5fbb84e2b3494289cee35a9a10a2",
        "The carriage road at the foot of the main steps",
        [most_m("road_to_step", 3), least("steps", 3), most_m("level_before_doors", 5)],
        "The road's edge comes within 3 m of the lowest step, on ground one can walk, and the level ground between the top step "
        "and the doors is at most 5 m: our conventions. A flight has at least three steps: ours, set with the condition.",
        {
            "road_to_step": "The road's edge from the lowest step",
            "steps": "Stone steps up to the doors",
            "level_before_doors": "Level ground from the top step to the doors",
            "steps_rise": "The steps' whole rise",
        },
        "The steps of the main doors and the drive as the page paves it.",
        "The carriages are not in the scene.",
        {"steps": "steps"},
    ),
    "beard-evening-sun-v1": policy(
        "redo2a-cabin-view-sunlit-descending-beard",
        "f66f171a77bc232aa6d5cfb3f2bde9a30fa015198b77ac877e71e7be1a4c6e91",
        "Evening sun on the main steps, seen from the hut's window",
        [least("minutes", 1)],
        "The evening of 6 June 1994, the day in the story. Our conventions: the sun is at most 15 degrees up and going down, it "
        "shines straight onto a beard 1.45 m above one of the steps, and that place is in clear view from a window of the hut. The "
        "register allows light from behind.",
        {
            "minutes": "How long both hold",
            "sun_height": "The sun's height at the middle of that time",
            "steps_lit": "Steps where it can happen",
        },
        "Every tread of the main steps, a person at its middle and either side; every window of the hut, nine places on each; "
        "the sun every minute, past the hills to 30 km, the castle and the trees.",
        "Clouds are not considered." + DRAWN,
        {"minutes": "minutes", "sun_height": "degrees", "steps_lit": "steps"},
        known=SEEN + "They say the steps stay sunlit until 21:20 that evening and are in view from both front windows.",
    ),
    "castle-silhouette-air-v1": policy(
        "new-castle-silhouette-airborne",
        "ab7ed191a83387245dd8f450b99d276cddfb676cf05e1b8b280ebce08511b460",
        "The castle's towers against the sky from over the lake",
        [least("towers", 2)],
        "From one place over the lake at least two towers stand against open sky over half of what shows of each from there, "
        "their tops included: our convention. The place must be in the air, so at least 10 m above the water: ours, set with the condition.",
        {
            "towers": "Towers against the sky from the best place",
            "from_castle": "That place from the castle",
            "above_water": "...and above the water",
            "highest_place": "Highest place with two towers against the sky",
        },
        "Places over the lake every 200 m to 1,500 m from the castle, at 10, 20, 30, 50, 75 and 100 m above the water; hills to 30 "
        "km with trees on them, and the castle behind each tower.",
        SEARCH.strip(),
        {"towers": "towers"},
        pass_only=True,
        known=SEEN
        + "They found that towers stand against the sky from 30 m over the lake and against the hills from 100 m up.",
    ),
    "dormitory-beech-v1": policy(
        "ootp29-shoreside-beech-visible-upper",
        "c0918f66936b76d502735111aefb0d6461e42405a4192088d2ae6b250d91a45b",
        "A tall beech by the lake from a Gryffindor Tower window",
        [least("beeches", 1)],
        "The accepted reading takes a full-grown tree of 11 m as tall. Our conventions: it stands at most 10 m from the water, and "
        "half of its crown is in clear view from one window, no more than 60 degrees to the side. The register allows 15 m from "
        "the water, so a beech between 10 and 15 m leaves the row unsettled for the owner.",
        {
            "beeches": "Beeches that qualify",
            "crown_in_view": "Most of such a beech's crown in view from one window",
            "beech_high": "That beech's height",
            "beech_from_water": "...and how far it stands from the water",
            "tallest_near_shore": "Tallest beech within 15 m of the lake that the tower's side can see at all",
        },
        "All of Gryffindor Tower's windows and every beech of 11 m or more within 15 m of the lake and 600 m of the tower.",
        "Which windows are the dormitories' is not modelled. A reviewer who had seen no measurement would ask for 20 m; no "
        "broadleaved tree the page stands is over 19 m." + DRAWN,
        {"beeches": "beeches", "crown_in_view": "%"},
        known=SEEN + "They found one beech of 11 to 12.6 m in view from one pane.",
    ),
    # ------------------------------------------------------------ the village
    "inn-from-high-street-v1": policy(
        "ootp24-inn-found-down-street",
        "9aa0ecf5600cbd14946891784e03f7a19a91bff6b2e5f831121f6e131d43f4ff",
        "The Hog's Head glimpsed from the High Street",
        [least("front_in_view", 10, 2), least("features_in_view", 1)],
        "A glimpse is at least a tenth of the inn's front, with its door, its sign or a window whole, from one place in the High "
        "Street: our convention.",
        {
            "front_in_view": "Most of the inn's front in view from the High Street",
            "features_in_view": "Its door, sign or windows whole in that view",
            "from_inn": "That place from the inn",
        },
        "Eyes 1.6 m up every 2 m along the High Street and 2 m either side of its middle, within 250 m of the inn and in front of "
        "it.",
        "Which way the walkers look is not tested." + DRAWN,
        {"front_in_view": "%", "features_in_view": "features"},
        known=SEEN + "The inn's place on its side street was measured on 26 December.",
    ),
    "teashop-small-v1": policy(
        "ootp25-madam-puddifoots-small-teashop",
        "4472a05f8d493c56184b9f355f74727794ac16613ee1ccf64919a1da2d515700",
        "The teashop's size, and its side road",
        [
            accepted(most("plan_share", 92.85), "A blind reviewer had asked for at most 75%."),
            least_m("from_high_street", 15),
        ],
        "The ruling of 30 December accepts the teashop as small at 92.8% of the middling plan of the other named "
        "shops; the limit is that figure to its last digit. A blind reviewer had asked for at most 75%. It is off "
        "the High Street if its front stands at least 15 m from the street's middle, a house's depth behind the "
        "street's own fronts: ours, set with the condition. By the ruling of 26 November the side road need not "
        "climb. The register asks only that it be smaller than an inn, so if it is that but larger than the ruling "
        "accepts, the row stays open.",
        {
            "plan_share": "Its plan as a share of the other shops' middling one",
            "plan": "Its plan",
            "from_high_street": "Its front from the High Street's middle",
            "way_from_high_street": "...by the streets",
        },
        "The plans of the named shops and inns of the village.",
        "Rooms and tables are not modelled.",
        {"plan_share": "%", "plan": "m2"},
        known=READ_BEFORE
        + " The owner ruled on it on 30 December 2026, after seeing: its plan was 74 square metres, less than the "
        "Hog's Head's 80 and 93% of the other shops' middling one.",
    ),
    "high-street-windows-v1": policy(
        "ootp25-villages-main-street-shopfronts",
        "3a646aade3585052b8383f132b0c0ec5eab95950edc7f987bd9e38ef87126141",
        "Shops on the High Street with windows to look into",
        [least("shops_with_windows", 2), least("share", 50, 1)],
        "At least two shops, and more than half of those on the street: our convention. A window to look into is on the street "
        "side, at least 0.6 m wide, not boarded, and has some of its glass at the height of an eye 1.6 m above the pavement: "
        "ours, set with the condition.",
        {
            "shops_with_windows": "Shops with such a window",
            "share": "...of all the shops on the street",
            "shops": "Shops whose fronts face the High Street",
        },
        "The named shops and inns whose fronts face the High Street and stand within 15 m of its middle.",
        "What stands behind the glass is not modelled.",
        {"shops_with_windows": "shops", "share": "%", "shops": "shops"},
    ),
    "street-skyline-v1": policy(
        "dh28-skyline-beyond-hogsmeade-show",
        "e39fe5dcca5a2d6cba96774793b9c7752ccd910469c44eee686512607f05ac17",
        "Mountains over the High Street's dark shops, and the bend ahead",
        [least("skyline_wide", 10, 1), least("bend", 30, 3), most_m("bend_ahead", 100)],
        "The register's skyline at least 3 degrees above level. Our conventions: from one place in the street at least 10 degrees "
        "of it show over or between the houses, no more than 60 degrees round from a shop's front, and the road towards school "
        "turns by at least 30 degrees within 30 m of road, starting at most 100 m ahead.",
        {
            "skyline_wide": "Mountain skyline in view from the best place",
            "bend": "The road's turn ahead of it",
            "bend_ahead": "Where that turn starts",
            "skyline_high": "Highest of that skyline above level",
        },
        "Eyes 1.6 m up every 5 m along the High Street; the ground to 30 km, and the houses and trees in front of it.",
        "Windows that glow at night are a matter for a picture." + DRAWN,
        {"skyline_wide": "degrees", "bend": "degrees", "skyline_high": "degrees"},
        known=SEEN + "They say that southern peaks rise 9 to 11 degrees and that the road bends and climbs.",
    ),
    "shack-sealed-v1": policy(
        "poa14-outside-shack-cannot-simply",
        "1b1846913bab42f47ffe6d65a2291acf1fb44454d720781865eab42d4044bb4c",
        "Ways into the Shrieking Shack from outside",
        [most("ways_in", 0), most("open_doors", 0)],
        "The register's: the door shut and boarded, each window boarded or glazed. A way in is a gap of at least 0.4 m by 0.6 m "
        "that goes through: our convention.",
        {
            "ways_in": "Gaps a person could crawl through",
            "open_doors": "Doorways without boards across them",
            "largest_gap": "Largest open patch in the walls and roof",
        },
        "Lines every 5 cm straight in at every wall, and down at the roof.",
        "The tunnel from the Willow is underground and not modelled.",
        {"ways_in": "gaps", "open_doors": "doors", "largest_gap": "m2"},
        known=SEEN + "They say that its door is boarded, one window is clear and 22 openings are boarded.",
    ),
    # ------------------------------------------------------------ the station, the drive and the pitch
    "station-earth-track-v1": policy(
        "poa5-track-beyond-station-takes",
        "230b19a8390dc467f57638d77d6ce514c3eaea89c6c0370bc4feaac2adba8b37",
        "Earth track outside the station",
        [
            least("earth_about", 60, 3),
            accepted(least("earth_first_30m", 67.15), "A blind reviewer had asked for 80%."),
        ],
        "The register's 60% of the road within 150 m of the station. The ruling of 30 December accepts the 67.2% of "
        "the way's first 30 m that is earth; the limit is that figure to its last digit. A blind reviewer had asked "
        "for 80%. If only the register's holds and at least half of those 30 m are earth, the row stays open.",
        {
            "earth_about": "Earth track, of the road within 150 m of the station",
            "earth_first_30m": "Earth track, of the first 30 m from the station's door",
        },
        "The road as the page paves it, outside the platform, and the way from the station building's road door along it.",
        "Whether it is muddy depends on the weather.",
        {"earth_about": "%", "earth_first_30m": "%"},
        known=SEEN + "They say that 80% of the nearby road is earth track."
        " The owner ruled on it on 30 December 2026, after seeing: the first 5.5 m from the door were grass, and 67% "
        "of the first 30 m earth.",
    ),
    "coach-park-v1": policy(
        "redo2b-station-hundred-coach-capacity",
        "4d3335b1a2fca44805c7393d2d07d9244a69a389ea75ac8671af75523024fc6a",
        "How many coaches the ground by the station takes",
        [least("coaches", 90)],
        "About a hundred is at least ninety, each with its pair of animals in 8 m by 3 m: our convention. They stand side by side "
        "in rows, and two rows share a lane 6 m wide to drive off by: ours, set with the condition.",
        {
            "coaches": "Coaches the ground takes",
            "packed_solid": "Coaches it would take with no lanes at all",
            "ground": "Level open ground by the station",
        },
        "Road and open ground within 150 m of the station building, no steeper than 5% and joined to its road door, clear of "
        "trees, buildings and rails; rows at every 10 degrees.",
        "The coaches are not in the scene.",
        {"coaches": "coaches", "packed_solid": "coaches", "ground": "m2"},
        known=SEEN + "They give a forecourt of 5,220 square metres, and 99 coaches under other sizes.",
    ),
    "stadium-from-drive-v1": policy(
        "ootp25-people-way-school-village",
        "fce89a0cc3b43f7a31679d6d45a5e884c7c903764c5bde8c072754f2054f5a44",
        "Players over the stadium, from the drive",
        [
            accepted(most_m("passes_at", 52.6, uncertainty=0.0), "A blind reviewer had asked for 30 m."),
            least_m("walk_in_view", 1),
        ],
        "The ruling of 30 December accepts that the drive passes the stadium at 52.6 m from its stands. A blind "
        "reviewer had asked for 30 m. The register accepts 250 m, so between the ruling and that the row stays open. "
        "The register's players fly 5 m above the stands; two of them are in clear view from at least 1 m of the "
        "walk.",
        {
            "passes_at": "The drive's nearest point to the stands",
            "walk_in_view": "How much of the drive has two players in view",
            "players_in_view": "Most players in view at once, of 24",
        },
        "The drive from the main steps to the gates, every 2 m, from eyes 1.6 m up; 24 players spread round 5 m above the stands' "
        "top.",
        "The players are not in the scene." + DRAWN,
        {"players_in_view": "players"},
        known=SEEN + "One judge had called it a failure and the other had not settled it."
        " The owner ruled on it on 30 December 2026, after seeing: the drive's nearest point was 52.6 m from the "
        "stands, with players in view from 374 m of it.",
    ),
    "stadium-under-edge-trees-v1": policy(
        "ootp30-people-emerging-forest-see",
        "1e60313c1d0a7c7d3089da9edb8b721fb59589a271e8561039362bfc05833648",
        "The stadium from under the Forest's last trees",
        [
            least("stadium_in_view", 50, 5),
        ],
        "From one place under a tree's crown, at most 5 m inside the Forest's edge: our convention. The register's: "
        "within 250 m of the hut. Half of the stands' and hoops' side towards the eye is in clear view: our "
        "convention. The ruling of 30 December: the hoops' tops alone are not enough. If 10% to 50% shows, or only "
        "eyes 3 m up see 10% of it, the row stays open.",
        {
            "stadium_in_view": "Most of the stadium in view from one place",
            "if_trees_allow": "The same, if trees the drawings disagree about let it by",
            "from_3_m_up": "...from eyes 3 m up, as Hagrid's",
            "hoops_in_view": "Hoops' tops in view at once from eyes 1.6 m up",
            "from_hut": "That place from the hut",
            "places": "Places tried",
        },
        "Open ground inside the Forest's edge every 2 m, under a crown, from eyes 1.6 m up; 60 points over the stands and the "
        "hoops, of which each eye is asked for those that face it.",
        DRAWN.strip(),
        {"stadium_in_view": "%", "if_trees_allow": "%", "from_3_m_up": "%", "hoops_in_view": "hoops", "places": "places"},
        known=SEEN
        + "They found that a few eyes 3 m up reach a stadium target, and that from the path's mouth its top is hidden."
        " The owner ruled on it on 30 December 2026, after seeing: all six hoops' tops showed from the best place, "
        "and none of the stands from any.",
    ),
    "pitch-oval-v1": policy(
        "new-pitch-canon-oval-dimensions",
        "1394d574cc44af98b576f4bc28a3c00a2dfa5867b2b1bde50c237bd3f26a7b6c",
        "The playing field's length and width",
        [most("length_off", 1, 0.3), most("width_off", 1, 0.5)],
        "The companion book's 500 by 180 feet, 152.4 by 54.9 m, which an earlier ruling lets count. Within 1% on each: our "
        "convention.",
        {
            "length_off": "Length, out by",
            "width_off": "Width, out by",
            "length": "The field's length",
            "width": "...and width",
        },
        "The field's boundary line as the page's shading paints it, outer edge to outer edge, through its middle along it "
        "and across. Until 1 January 2027 this read the mown squares of the 2 m ground layer, which reach up to half a "
        "square beyond the field they stand for: a field of exactly the book's size would have read 1.5% too wide.",
        "How plainly the lines and the centre circle show is for a picture.",
        {"length_off": "%", "width_off": "%"},
        known="The audits had measured about 184 by 90 m, and the row does not hold.",
    ),
    "boundary-wall-climb-v1": policy(
        "hbp8-school-enclosing-wall-addition",
        "35033805108aa1b32b4152d7580c7869d18a8bef538bc741d6730cc87abc51b9",
        "The school's boundary wall on the flight from Hogsmeade",
        [least("crossings", 1), least_m("wall_high", 0.9), most_m("wall_high", 2.5)],
        "The register's: the straight line from the High Street to the castle crosses the wall, which is 1.5 to 3 m high. Low "
        "enough to climb is 0.9 to 2.5 m: our convention, so a wall of 2.5 to 3 m leaves the row unsettled for the owner.",
        {
            "crossings": "Times the line crosses the wall",
            "wall_high": "The wall's height above the ground where it does",
            "wall_high_all_round": "Its middling height all round",
            "from_gates": "The crossing from the gates",
        },
        "The boundary wall's stone with its coping, against the ground 1 m out on the higher side and the lower.",
        "How easy its face is to grip is not measured.",
        {"crossings": "crossings"},
        known=SEEN + "The wall's height in the build's own notes, 2.2 m, had been read.",
        uncertainty=0.1,
    ),
    # ------------------------------------------------------------ the hut, the beds and the Willow
    "patch-detour-v1": policy(
        "hbp22-vegetable-patch-night-cabins",
        "61be5ee2a381022855b5bced5cd7847e1377f573c6e4c1617a20f5a7eac65a66",
        "The vegetable beds as a detour, and the hut's window from their wall",
        [least_m("extra_walk", 1), least_m("wall_high", 0.7), most_m("wall_high", 1.6), least("window_in_view", 50, 5)],
        "The register's low wall, 0.7 to 1.6 m high, and a hut window in view from it. A detour is at least 1 m longer than the "
        "straight walk to the hut: our convention. Half of a window that lights up is in clear view: the convention for buildings.",
        {
            "extra_walk": "Extra walk to the hut by way of the beds",
            "wall_high": "The low wall's middling height",
            "window_in_view": "Most of a lit window in view from the wall or the beds",
            "from_window": "That window from there",
        },
        "The shortest walks from the main steps to the hut's front door, direct and by the beds' nearest edge; eyes 1.6 m up "
        "over the beds and beside the wall.",
        "That the window is lit at night is in the build's materials." + DRAWN,
        {"window_in_view": "%"},
        known=SEEN + "The wall's build heights had been read.",
        uncertainty=0.1,
    ),
    "doors-to-forest-v1": policy(
        "ootp33-front-doors-down-steps",
        "5147531ddb9f8d1d70be860e0807aa15a4144377bde15d22189f49a20b2bf49f",
        "Straight from the front steps over the grass to the Forest",
        [
            most("longer_by", 10, 1),
            accepted(least("grass", 92.55), "A blind reviewer had asked for 90%, give or take 3."),
        ],
        "The walk is at most a tenth longer than a straight line: our convention. The ruling of 30 December accepts "
        "the 92.6% of it that is grass; the limit is that figure to its last digit. A blind reviewer had asked for "
        "90%, give or take 3, so between 87% and the ruling the row stays open.",
        {
            "longer_by": "How much longer the walk is than a straight line",
            "grass": "Share of the walk over grass",
            "walk": "The walk",
        },
        "The shortest way over open ground from the foot of the main steps to the nearest of the Forest's first trees.",
        "Lawn, meadow and rough grass all count as grass.",
        {"longer_by": "%", "grass": "%"},
        known=READ_BEFORE
        + " The owner ruled on it on 30 December 2026, after seeing: the walk was straight, and 92.6% of it grass.",
    ),
    "dog-round-hut-v1": policy(
        "ootp38-person-dog-get-round",
        "1dbe4e47462c8307244a10b4454b3ffea0d904e6c5dbeb825115af10ac10f46c",
        "The way round the hut from the back garden to the front door",
        [least_m("way_wide", 0.6), most("longer_by", 25, 3)],
        "At least 0.6 m clear all the way for a large dog, and at most 25% longer than going straight round the corner: our "
        "conventions.",
        {
            "way_wide": "Clear width at its narrowest",
            "longer_by": "How much longer it is than straight round the corner",
            "way": "The way, from behind the back door to the front door",
        },
        "The ground round the hut on a 5 cm grid; everything of the hut and its garden between 0.1 m and 0.9 m above the ground "
        "is in the way.",
        "The garden gate is as the scene has it.",
        {"longer_by": "%"},
        uncertainty=0.05,
    ),
    "outside-lake-view-v1": policy(
        "new-cabin-lake-view-screen",
        "624d5d0b3228c543042ac44292a6df3b4131ed66a69a69be8228118b966fb7ec",
        "People by the lake, seen from round the hut and from its windows",
        [least("gain", 10, 2)],
        "The best place outside shows at least ten points in a hundred more of what goes on by the lake than the best place at a "
        "window: our convention. What goes on is people standing on the lake's bank. " + UPPER_BODY,
        {
            "gain": "How much more shows from outside",
            "outside": "People by the lake in view from the best place outside",
            "window": "...and from the best place at a window",
        },
        "The lake's bank within 400 m of the hut, every 5 m; the ground within 3 m of the hut's walls from eyes 1.6 m up; nine "
        "places on the glass of every window.",
        "Ours, set with the condition: moving around the hut means within 3 m of it." + DRAWN,
        {"gain": "points", "outside": "%", "window": "%"},
        known="The audits had found that neither the windows nor the ground round the hut shows the lake's water, and the row does "
        "not hold.",
    ),
    "cabin-oak-v1": policy(
        "new-cabin-edge-oak-screen",
        "ceb1b4a5692fa23cd60ea231be272cb2bd480aa5251f0cb725c236ce5ba6dc2c",
        "An oak by the hut broad enough to hide behind",
        [least_m("trunk_wide", 0.7)],
        "The register's: an oak within 110 m of the hut's front door, its trunk at least 0.7 m across at chest height, with the "
        "door in view from beside it. Two people one behind the other could do with 0.6 m: our convention, so between the two the "
        "row stays unsettled for the owner.",
        {
            "trunk_wide": "Widest such trunk at chest height",
            "from_door": "That oak from the door",
            "door_in_view": "The door in view from beside its trunk",
            "oaks": "Oaks within 110 m of the door",
        },
        "Every oak within 110 m of the door that the page stands, as it is drawn close up.",
        "A few trees whose drawing is not certain are left out; if one of them could be broad enough, the row stays unsettled.",
        {"door_in_view": "%", "oaks": "oaks"},
        uncertainty=0.03,
        known="The audits had found no trunk near the hut over 0.65 m, a measurement for another statement gave 0.41 m for an oak "
        "by the Forest's edge, and the row does not hold.",
    ),
    "pumpkin-shed-v1": policy(
        "redo2a-pumpkin-shed-scale",
        "50766115b52f39a47da799279479cf429595f414c0646113b306955dd4f961ae",
        "Hagrid's largest pumpkins against a small shed",
        [least("pumpkins", 2)],
        "A small garden shed is 1.8 m by 1.2 m and 2 m high, and a pumpkin compares with it if its three sizes, largest first, are "
        "each at least 75% of the shed's: our convention. Some is at least two.",
        {
            "pumpkins": "Pumpkins that qualify",
            "largest_across": "The largest one's greatest width",
            "largest_high": "...and its height",
            "least_share": "Its worst size, against the shed's",
        },
        "Every pumpkin in the hut's garden, as it stands.",
        "Only the outsides are compared.",
        {"pumpkins": "pumpkins", "least_share": "%"},
        uncertainty=0.02,
        known=SEEN + "They give pumpkins 1.5 to 2.0 m across and 0.9 to 1.2 m high.",
    ),
    "willow-knot-v1": policy(
        "poa17-low-height-reachable-knot",
        "bb2656a5a6ffd4856d6a3cb89dcdd7b303964b2f77b38f897c754e8aee12ca15",
        "The knot low on the Willow's trunk",
        [
            least_m("knot_up", 0.15),
            most_m("knot_up", 0.7),
            most_m("knot_from_middle", 2),
            least("knot_in_view", 30, 3),
            most_m("lawn_from_knot", 0.3),
        ],
        "The register's: 0.15 to 0.7 m up, within 2 m of the trunk's middle, and at least 30% of it in sight from the lawn. A cat "
        "can stand on the ground at most 0.3 m out from under it: our convention.",
        {
            "knot_up": "The knot's middle above the ground",
            "knot_from_middle": "...from the trunk's middle",
            "knot_in_view": "Most of its outer side in view from the lawn",
            "lawn_from_knot": "Nearest ground a cat can stand on, from under the knot",
        },
        "The knot's own faces; eyes 0.3 m up, 1 to 4 m out all round; the ground round the trunk on a 5 cm grid, clear of the "
        "tree's wood up to 0.35 m.",
        "Pressing it does nothing in the scene.",
        {"knot_in_view": "%"},
        uncertainty=0.05,
    ),
    "willow-whips-v1": policy(
        "dh32-outer-branches-slender-reach",
        "c826d9d6336956253af98aa19579b54c3b4a4d35b8a486545b1bf0ee379b876d",
        "Thin branches over the way in at the Willow's roots",
        [least("whips", 2)],
        "At least two branches at most 30 mm thick and at least 50 times as long as they are thick, hanging at most 1 m to the "
        "side of the hole and 2 m above its top: our convention.",
        {
            "whips": "Branches that qualify",
            "nearest_above": "Lowest thin branch over the hole, above its top",
            "thinnest": "Thickness of the thinnest branch about it",
            "whips_in_all": "Branches that thin and long on the whole tree",
        },
        "Every separate branch of the tree, its thickness at its middle and its length along it.",
        "How the branches swing is not in the still scene.",
        {"whips": "branches", "whips_in_all": "branches"},
        uncertainty=0.002,
        known=SEEN + "The build's own twig thickness, 30 mm at its base, had been read after the limit was set.",
    ),
    # ------------------------------------------------------------ the Forest
    "screened-willow-view-v1": policy(
        "poa21-screened-location-near-forest",
        "4477d1595e28517686f9580950dfa1a6b046a585c3de8bb2974832b028dc1a29",
        "A screened place by the Forest with the Willow in view",
        [
            accepted(least("bearings_closed", 52.55), "A blind reviewer had asked for 75%."),
            least("willow_in_view", 50),
        ],
        "From one place at most 20 m inside the Forest's edge: ours, set with the condition. It is screened if "
        "people on open ground, the nearest at least 40 m off, fail to see someone there on enough of the bearings "
        "out of the Forest that come to such ground, which must be at least half of them: our convention. A person "
        "counts as seen when head, shoulders and chest are in clear view, as before. The ruling of 30 December "
        "accepts 52.6% of them; the limit is that figure to its last digit. A blind reviewer had asked for 75%. Half "
        "of the Willow's crown is in clear view from it: our convention.",
        {
            "places": "Places hidden on 75% of the bearings or more, the reviewer's figure",
            "bearings_closed": "Bearings on which the best place is hidden",
            "willow_in_view": "The Willow in view from it",
            "from_willow": "That place from the Willow",
        },
        "The Forest's margin within 300 m of the Willow or the hut, every 7 m, from eyes 1.6 m up; 19 bearings over the half turn "
        "that faces out of the Forest.",
        "The register accepts any eye with trees close about it." + DRAWN + SEARCH,
        {"places": "places", "bearings_closed": "%", "willow_in_view": "%"},
        pass_only=True,
        known=READ_BEFORE
        + " The owner ruled on it on 30 December 2026, after seeing: 116 places had half of the Willow in view, and "
        "the best was hidden on 53% of the bearings.",
    ),
    "willow-gap-screened-v1": policy(
        "new-willow-gap-outlooks",
        "9d666576829a3e809f7070c42d1b18bc6490f6b25f88aee8cde21f17dd5d90ab",
        "The hole in the Willow's roots from a screened place by the Forest",
        [
            least("places", 1),
        ],
        "A place screened as for the Willow itself, but on at least 75% of the bearings, a blind reviewer's figure, "
        "with half of the hole at its roots in clear view: our conventions. The ruling of 30 December: 11% is not "
        "screened enough, so the row fails while no place qualifies.",
        {
            "places": "Places that qualify",
            "bearings_closed": "Bearings on which the best place with the view is hidden",
            "hole_in_view": "The hole in view from it",
            "from_willow": "That place from the Willow",
        },
        "The Forest's margin within 300 m of the Willow, every 7 m, from eyes 1.6 m up.",
        BOTH_DRAWINGS,
        {"places": "places", "bearings_closed": "%", "hole_in_view": "%"},
        known=READ_BEFORE
        + " The owner ruled on it on 30 December 2026, after seeing: five places had half of the hole in view, and the "
        "best was hidden on 11% of the bearings.",
    ),
    "hideout-steps-willow-v1": policy(
        "redo-forest-hideout-castle-steps-view",
        "a91477282b85c3616d5ca77558bac77d7ea7f05d9e55e088642e7939f51098e6",
        "One screened place with both the front steps and the Willow in view",
        [
            least("places", 1),
        ],
        "A place screened as for the hole at the Willow's roots. From it half of the main steps and half of the "
        "Willow's crown are in clear view, turning the head between them: our conventions. The ruling of 30 "
        "December: the row fails while no place qualifies.",
        {
            "places": "Places that qualify",
            "bearings_closed": "Bearings closed at the best of them",
            "steps_in_view": "The main steps in view from it",
            "willow_in_view": "The Willow in view from it",
        },
        "The Forest's margin within 600 m of the main doors, every 7 m, from eyes 1.6 m up.",
        BOTH_DRAWINGS,
        {"places": "places", "bearings_closed": "%", "steps_in_view": "%", "willow_in_view": "%"},
        known=SEEN + "They found one place with clear lines to both, but did not ask how screened it was."
        " The owner ruled on it on 30 December 2026, after seeing: none of 1,088 places had half of both in view.",
    ),
    "forest-low-branches-v1": policy(
        "new-forest-low-branches",
        "d1f993a76568c1047fa9c9583ce78c1f84614a0e8678159fec447f4e1db155e2",
        "Low branches across the way in the deep Forest",
        [least("on_foot", 2), least("riding", 2)],
        "Within some 50 m of the walk, at least two branches reach into a way 1 m wide less than 2 m above the ground, and two "
        "less than 3 m above it for a rider: our conventions. Deep is at least 300 m in from the Forest's edge, as for the "
        "centaurs' clearing. A branch is wood outside the trunk, as the register has it, and at least 0.5 m up.",
        {
            "on_foot": "Trees with a branch that low, in the best 50 m",
            "riding": "...for a rider",
            "deep_walk": "Length of the walk so deep in the Forest",
            "lines_on_foot": "The same for straight lines through the deep Forest: share with two for someone on foot",
        },
        "The walk towards Grawp's clearing by the Forest path and on through the trees; and 100 straight lines of 50 m through "
        "the deep Forest, for comparison. Trees as they are drawn close up.",
        "Leaves that hang lower than the wood are not counted. One branch is counted for a tree. Trees whose drawing is not certain are left out; if they could make up the number, the "
        "row stays unsettled.",
        {"on_foot": "trees", "riding": "trees", "lines_on_foot": "%"},
        known=SEEN
        + "They say that few of the Forest's crowns start under 1.8 m, and that the lowest side branch is 2.56 m up.",
    ),
    "centaur-clearing-v1": policy(
        "new-forest-centaur-gathering-space",
        "73011d81958b214c68ad96b397706959aa3ffabe3124696af246b41a2d6a4c10",
        "A clearing deep in the Forest for fifty centaurs",
        [
            least("open_ground", 500, 10),
            least_m("depth", 300),
            least("canopy_round", 80, 3),
        ],
        "10 square metres for each of fifty: our convention, and more than the register's 250 in all. The ruling of "
        "30 December: 190 m from the Forest's edge is not deep. He gave no number. At least 300 m from the Forest's "
        "outer edge, and crowns over at least 80% of the 20 m round it, are a blind reviewer's.",
        {
            "open_ground": "Ground clear of trunks and scrub in the clearing",
            "depth": "The clearing from the Forest's outer edge",
            "canopy_round": "Crowns over the 20 m round it",
        },
        "The clearings the build names in the Forest: since 1 January 2027 the centaurs' own, Grawp's and Aragog's. The one "
        "that comes nearest to all three limits is given.",
        "Chance gaps in the trees are not tried. The best known, at (-602, 886), where the centaurs' clearing now lies, had "
        "crowns over only 54% of the 20 m round it. How dark it is under the trees is a matter for a picture.",
        {"open_ground": "m2", "canopy_round": "%"},
        known=SEEN + "They give 7,264 square metres for Grawp's clearing in forest 76% under crowns."
        " The owner ruled on it on 30 December 2026, after seeing: Grawp's clearing had room, lay 190 m from the "
        "edge and had crowns over 69% of the ground round it; and three deeper gaps in the trees, which nobody made "
        "as clearings.",
    ),
    "oak-party-cover-v1": policy(
        "redo2a-forest-oak-party-cover",
        "afa3986d7baafffaf4a53440b0213968440daa3e8ddf36b4cfdca470a2d4a5d9",
        "An oak by the Forest path for three to hide behind",
        [least_m("trunk_wide", 1.5), least_m("oak_high", 25)],
        "At most 3 m from the path, its trunk 1.5 m wide at chest height, which hides Hagrid with the others behind him, and 25 m "
        "high to be towering: our conventions.",
        {
            "trunk_wide": "Widest oak's trunk within 3 m of the path",
            "oak_high": "Tallest oak there",
            "oaks": "Oaks within 3 m of the path",
            "low_leaves": "Lowest leaves of the widest one, above the ground",
        },
        "The Forest path from its mouth by the hut to its ends; every oak the page stands beside it, as it is drawn close up.",
        "Trees whose drawing is not certain are left out; no tree the page stands could meet either limit.",
        {"oaks": "oaks"},
        uncertainty=0.05,
        known="The audits had found trunks of 0.44 to 0.75 m by the path, and the row does not hold. The page's tallest "
        "broadleaved tree is 19 m.",
    ),
    "grawp-pines-v1": policy(
        "ootp31-grawp-uproot-some-pines",
        "f8ff225cebd9b339e2dfba05a218bbc3b1c80ef8da9610c8d8ef4822473a69df",
        "Pines about twenty feet tall by Grawp's clearing",
        [least("pines", 2)],
        "Twenty feet is 6.1 m; about that is 5.5 to 6.7 m, for at least two pines within 60 m of the clearing: our convention for "
        "the height, and ours, set with the condition, for the 60 m.",
        {
            "pines": "Pines of that height",
            "shortest": "The shortest pine there",
            "pines_in_all": "Pines within 60 m of the clearing",
        },
        "Every conifer the page stands in Grawp's clearing or within 60 m of it.",
        "Felled trees are not in the scene.",
        {"pines": "pines", "pines_in_all": "pines"},
        known="Pines round the clearing had been measured at 9.4 m and more, and the row does not hold.",
    ),
}
