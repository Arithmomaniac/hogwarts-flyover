"""The scorecard's evidence contract. Standard library only, including in the Pages reader."""
import hashlib
import json
import math
from pathlib import Path

from tools import canon_open_policies, canon_part_policies

VERSION = 4
EVALUATION_VERSION = 1
MIN_SAMPLES = 3
MODELS = {"opus": "claude-opus-5.5", "astra": "gpt-6.2-astra"}
PASS = "supported-pass"
FAIL = "supported-failure"
UNRESOLVED = "unresolved"
SUFFICIENT = "sufficient"
COVERAGE = (SUFFICIENT, "partial", "none")
MISSING = "missing-evidence"
LEGACY = "legacy-evidence"
STALE = "stale-evidence"
NO_USABLE_STILLS = "no-usable-stills"
NO_USABLE_STILLS_REASON = "No usable still: every frame of this row is blank or blocked by something close to the camera."
TOO_FEW = "too-few-samples"
INCOMPLETE = "incomplete-coverage"
UNSTABLE = "unstable"
CONFLICT = "conflicting-evidence"
ERROR = "execution-error"
MEASURED = "measured-evidence"
PARTIAL_MEASUREMENT = "partial-measurement"
MEASUREMENT_VERSION = 1
HUT_MEASUREMENT = "hut-shell-v1"
RISE_MEASUREMENT = "gates-hut-walk-v2"
SHACK_MEASUREMENT = "shack-above-village-v1"
SHIP_MEASUREMENT = "ship-plank-gap-v1"
LONDON_MEASUREMENT = "london-bearing-v1"
HOLLOW_MEASUREMENT = "vegetable-hollow-v1"
APPROACH_MEASUREMENT = "greenhouse-approach-beds-v1"
DESCENT_MEASUREMENT = "castle-lawn-descent-v1"
RING_MEASUREMENT = "hut-open-ring-v1"
LAWN_MEASUREMENT = "flying-lawn-v1"
ROAD_MEASUREMENT = "village-road-climb-v1"
PUDDIFOOTS_RUN_MEASUREMENT = "puddifoots-inn-run-v1"
GRAWP_WALK_MEASUREMENT = "grawp-last-walk-v1"
STADIUM_WALK_MEASUREMENT = "stadium-grass-walk-v1"
WINDOW_CROWD_MEASUREMENT = "cabin-window-crowd-v1"
TASK_TREES_MEASUREMENT = "first-task-way-in-trees-v1"
WILLOW_KNOT_MEASUREMENT = "willow-knot-branch-v1"
DRAGON_CLUMP_MEASUREMENT = "dragon-approach-clump-v1"
HONEYDUKES_MEASUREMENT = "honeydukes-inn-encounter-v1"
OVERSHOOT_MEASUREMENT = "puddifoots-overshoot-v1"
HONEYDUKES_WAY_MEASUREMENT = "honeydukes-inn-way-v1"
LANE_MOUTH_MEASUREMENT = "scrivenshafts-lane-mouth-v1"
SHOPPING_MEASUREMENT = "teashop-shopping-order-v1"
INN_ROUTE_MEASUREMENT = "inn-school-route-v1"
GATES_CLIMB_MEASUREMENT = "high-street-gates-climb-v1"
TEA_WALK_MEASUREMENT = "castle-hut-walk-v1"
DRIVE_END_MEASUREMENT = "drive-far-end-v1"
STATION_LANE_MEASUREMENT = "station-gates-lane-v1"
LAKESIDE_SLOPE_MEASUREMENT = "lakeside-hut-slope-v1"
CASTLE_LAWNS_MEASUREMENT = "castle-lawns-down-v1"
FOREST_PATH_MEASUREMENT = "forest-path-length-v1"
FOREST_FORK_MEASUREMENT = "forest-path-fork-v1"
FOREST_STREAM_MEASUREMENT = "forest-path-stream-v1"
ARAGOG_RETURN_MEASUREMENT = "aragog-return-drive-v1"
ARAGOG_DESCENT_MEASUREMENT = "aragog-way-descent-v1"
GOALS_MEASUREMENT = "goal-heights-v1"
THREE_TOWERS_MEASUREMENT = "three-highest-towers-v1"
RAVENCLAW_MEASUREMENT = "ravenclaw-west-side-v1"
WADING_MEASUREMENT = "lake-wading-v1"
SHALLOWS_MEASUREMENT = "lake-stony-shallows-v1"
HIGH_GROUND_MEASUREMENT = "castle-high-ground-v1"
LANE_END_MEASUREMENT = "hogs-head-lane-end-v1"
SWEEPING_DRIVE_MEASUREMENT = "sweeping-drive-v1"
CASTLE_HUT_LAWN_MEASUREMENT = "castle-hut-lawn-v1"
SWIM_DEPTH_MEASUREMENT = "lake-swimming-depth-v1"
ANCHORAGE_MEASUREMENT = "ship-anchorage-v1"
BED_MEASUREMENT = "cabin-bed-v1"
RETIRED_MEASUREMENTS = {"gates-hut-rise-v1"}       # replaced; a stored record of one is out of date, not an error
# A policy's conditions are each a minimum or maximum of one of its values: in metres (`minimum_m`, `maximum_m`, within
# `uncertainty_m` unless the condition gives its own `uncertainty`), or in the unit `units` names for that value
# (`minimum`, `maximum` and its own `uncertainty`). Missing one fails the requirement, unless the condition or the whole
# policy is `pass_only`: that search can show that something exists, but not that nothing does. A policy with no
# conditions reports only. `basis` says where each number comes from, and `known_before` what had already been seen of the
# result when it was fixed, which tools/canon_conditions.json dates.
MEASUREMENTS = {
    HUT_MEASUREMENT: {
        "row": "cos14-cabin-large-enough-hagrid",
        "requirement_key": "08f51225258f8fab08e79886f51f139387ec663f2f3a28f9fed42c43b69b9abf",
        "title": "Hut shell height above the foot of the front door",
        "conditions": [{"metric": "ridge_above_floor", "minimum_m": 4.0}], "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"ridge_above_floor": "Gable ridge above floor", "eaves_above_floor": "Side eaves above floor"},
        "scope": "The accepted exterior-shell reading and its existing 4 m ridge check.",
        "limitations": "Does not show an interior, a ceiling or an occupant; those are not modelled.",
    },
    RISE_MEASUREMENT: {
        "row": "gof24-rise-gates-towards-cabin",
        "requirement_key": "e29c0f85910e0bedf88c9d17126c07c5f74c61ab0cbf5b033b70750aa288d633",
        "title": "Walk from the gates up to Hagrid's hut",
        "conditions": [{"metric": "net_rise", "minimum_m": 0.0}], "uncertainty_m": 0.25,
        "basis": "The way rises on balance, so only the sign is needed. 0.25 m is the register's tolerance for ground heights.",
        "coverage": SUFFICIENT,
        "values": {"net_rise": "Hut's front above the gates", "walk_length": "Length of the walk",
                   "lowest_relative_to_gates": "Lowest point of the walk relative to the gates"},
        "scope": "The shortest walk from just inside the gates to the hut's front over ground clear of buildings, walls, "
                 "hedges, water and trees, with the page's ground every 2 m.",
        "limitations": "The shortest clear walk stands for the walkers' own way.",
    },
    SHACK_MEASUREMENT: {
        "row": "poa14-shack-stands-uphill-above",
        "requirement_key": "80d873441bb02b76c71863a28d0c414fe9924b9ec7b749b75a9dea9da14edd8e",
        "title": "Shrieking Shack floor above the village's buildings",
        "conditions": [{"metric": "above_highest_other_building", "minimum_m": 0.0},
                       {"metric": "above_three_broomsticks", "minimum_m": 10.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"above_highest_other_building": "Shack floor above the highest other building's floor",
                   "above_three_broomsticks": "Shack floor above the Three Broomsticks' floor"},
        "scope": "Every built village building's floor, taken as the highest ground along its front, as the village "
                 "tests take it.",
        "limitations": "Floors stand for the ground each building stands on; the path up to the Shack is not traced.",
    },
    SHIP_MEASUREMENT: {
        "row": "gof15-ship-able-approach-bank",
        "requirement_key": "7f852cdd857ad2fde14e3250d0665ad313f09ebf24b5a76703f80619d9b6c089",
        "title": "Gap from the ship's hull to dry ground",
        "conditions": [{"metric": "gap_to_dry_ground", "maximum_m": 10.0}],
        "uncertainty_m": 0.5,
        "coverage": SUFFICIENT,
        "values": {"gap_to_dry_ground": "Hull at the waterline to the nearest dry ground",
                   "deck_above_lake": "Highest hull within 3 m of that point, above the lake",
                   "plank_length": "Plank from the deck to that ground"},
        "scope": "Hull triangles within 1 m of the lake surface against the page's ground, sampled every 0.5 m within "
                 "30 m of the hull.",
        "limitations": "The moored hull is static; boarding steps, gangway fittings and a disembarkation pose are not "
                       "modelled.",
    },
    LONDON_MEASUREMENT: {
        "row": "poa5-journey-london-broadly-north",
        "requirement_key": "1ab05a77a03e947a548c51cc5236eae12b616351eb798b50d225caad6e3126fe",
        "title": "Great-circle course from King's Cross to the site",
        "conditions": [{"metric": "distance", "minimum_m": 300000.0}, {"metric": "north_lead", "minimum_m": 0.0}],
        "uncertainty_m": 1000.0,
        "coverage": SUFFICIENT,
        "values": {"distance": "Great-circle distance from King's Cross",
                   "north_lead": "Northward part of the initial course beyond its east-west part, over that distance"},
        "scope": "The initial great-circle bearing and distance from King's Cross station (51.5320 N, 0.1233 W) to the "
                 "castle's recorded latitude and longitude; the northward lead is positive exactly when the course is "
                 "within 45 degrees of due north.",
        "limitations": "Measures the regional placement only; the railway's own course and its last loop are not traced.",
    },
    HOLLOW_MEASUREMENT: {
        "row": "ootp18-water-gather-vegetable-patch",
        "requirement_key": "99bc0c71c164183dbbfb4a06a123dba602029f39b550819f498e55de296b6040",
        "title": "Rain standing on the vegetable patch, and the walk to the greenhouses across it",
        "conditions": [{"metric": "median_depth_over_patch", "minimum_m": 0.2},
                       {"metric": "walk_on_patch", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"median_depth_over_patch": "Median depth rain stands over the patch",
                   "deepest_over_patch": "Deepest rain over the patch",
                   "walk_on_patch": "Walk from the castle doors to the northern greenhouses on the patch",
                   "walk_length": "Length of that walk"},
        "scope": "A priority flood of the page's ground round the largest plot of beds, drained by the lake and every "
                 "watercourse; the shortest walk from the foot of the main doors' steps to the nearest northern "
                 "greenhouse that avoids buildings, castle masonry, walls, hedges and water, on 2 m texels.",
        "limitations": "Rain is ponded on the 2 m ground layer without infiltration or drains; the walk is the shortest "
                       "clear one, not a traced pupils' path.",
    },
    APPROACH_MEASUREMENT: {
        "row": "new-greenhouse-approach-layout",
        "requirement_key": "c6d0f8bf06597ad6fbebef92f809c6066f8f0837acb508c7816b0479fde6647b",
        "title": "Walks from the castle and the hut to the greenhouses across the vegetable beds",
        "conditions": [{"metric": "castle_walk_on_patch", "minimum_m": 0.0},
                       {"metric": "cabin_walk_on_patch", "minimum_m": 0.0}],
        "uncertainty_m": 2.0,
        "coverage": SUFFICIENT,
        "values": {"castle_walk_on_patch": "Walk from the castle doors to a greenhouse group on the beds",
                   "cabin_walk_on_patch": "Walk from the hut's front to a greenhouse group on the beds"},
        "scope": "For each start, the shortest walk to the nearest greenhouse of each group that avoids buildings, castle "
                 "masonry, walls, hedges and water, on 2 m texels; the group whose walk crosses the beds most counts.",
        "limitations": "The shortest clear walk stands for the route; worn paths and gates in the patch's low wall are "
                       "not modelled.",
    },
    DESCENT_MEASUREMENT: {
        "row": "ootp28-possible-walk-downhill-castle",
        "requirement_key": "6a116973a324abf7d6f19db3a0545a28b1e8d79d6b9efcea6c56ce233450cd11",
        "title": "Walk down from the castle steps to a low bank of the lake",
        "pass_only": True,         # one candidate walk is tested: it can show that such a walk exists, not that none does
        "conditions": [{"metric": "bank_above_lake", "maximum_m": 1.5}, {"metric": "lawn_lead", "minimum_m": 0.0},
                       {"metric": "net_descent", "minimum_m": 0.0}],
        "uncertainty_m": 0.5,
        "coverage": SUFFICIENT,
        "values": {"bank_above_lake": "Bank reached, above the lake",
                   "lawn_lead": "Lawn on the walk beyond the rest of it",
                   "walk_length": "Length of the walk",
                   "net_descent": "Fall from the steps' foot to the bank",
                   "greatest_climb": "Greatest climb along the way"},
        "scope": "Every walk from the foot of the main doors' steps over open ground (no building, castle masonry, wall, "
                 "hedge, water or trees), no step between neighbouring 2 m texels steeper than 30%, to dry lawn or "
                 "shingle within 4 m of the lake; the shortest walk to a bank within 1.5 m of the water, else to the "
                 "lowest reached.",
        "limitations": "Steps between texel centres stand for the slope; tree cover is read from the page's density "
                       "layer, not from individual trunks.",
    },
    RING_MEASUREMENT: {
        "row": "gof16-open-ground-lies-about",
        "requirement_key": "0f6dd0970a35054d6b0cdf642abc90fc414b2c574177f19dcee3e7aed6a3fbac",
        "title": "Open ground 170-196 m from the hut's front door",
        "conditions": [{"metric": "open_on_mid_ring", "minimum_m": 459.93}],
        "uncertainty_m": 23.0,
        "coverage": SUFFICIENT,
        "values": {"open_on_mid_ring": "Open share of the rings, as a length of the 183 m ring (40% is 459.9 m)"},
        "scope": "Every 2 m texel 170-196 m from the hut's front door, open when meadow or lawn with no trees, "
                 "building, wall, hedge or water.",
        "limitations": "Tree cover is read from the page's density layer; the carriage itself is not placed.",
    },
    LAWN_MEASUREMENT: {
        "row": "ps9-first-flying-lesson-held",
        "requirement_key": "e18c413d35f346963f6d3d050e83ca3cfe920ca4f71ed7460f6af30d20b2d5d2",
        "title": "Flat lawn on the far side of the castle from the Forest",
        "conditions": [{"metric": "largest_side", "minimum_m": 40.0}],
        "uncertainty_m": 2.0,
        "coverage": SUFFICIENT,
        "values": {"largest_side": "Side of a square as large as the biggest such lawn (1,600 m2 is 40 m)"},
        "scope": "Connected open lawn (no trees, building, wall, hedge or water) with a local grade under 5% on 2 m "
                 "texels, whose bearing from the castle differs by more than 90 degrees from that of the Forest body, "
                 "the largest dense stretch of the page's forest layer.",
        "limitations": "Smoothness is the ground's grade only; tussocks and the lawn's surface are not modelled.",
    },
    ROAD_MEASUREMENT: {
        "row": "gof27-walking-hogsmeade-towards-hogwarts",
        "requirement_key": "2010303b3a2d59ab398148bcb96f23a5145ea87ff19f4ed0f0c4754a85799d85",
        "title": "Road from the High Street up to the gates",
        "conditions": [{"metric": "highest_above_junction", "minimum_m": 0.0},
                       {"metric": "platform_above_high_street", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "coverage": SUFFICIENT,
        "values": {"highest_above_junction": "Highest point of the road above where it leaves the High Street",
                   "gates_above_junction": "Gates above where the road leaves the High Street",
                   "total_ascent": "Total climb along the road",
                   "lowest_relative_to_junction": "Lowest point of the road relative to the High Street",
                   "platform_above_high_street": "Castle platform above the High Street's highest ground"},
        "scope": "The page's ground every 2 m along the cheapest road-keeping path from just outside the gates to the "
                 "High Street's traced centre line, and along that centre line.",
        "limitations": "The road is the essay map's road layer on 2 m texels; carriageway surfacing is not modelled.",
    },
    PUDDIFOOTS_RUN_MEASUREMENT: {
        "row": "new-puddifoots-inn-direction-distance",
        "requirement_key": "9d8141dea740ba7076ee311628a70c2992e79df4b78aab01fd8d277f11e3d45b",
        "title": "Street route from Madam Puddifoot's to the Three Broomsticks",
        "conditions": [{"metric": "route_length", "maximum_m": 450.0},
                       {"metric": "sharpest_right_turn", "minimum": 45.0, "uncertainty": 10.0}],
        "uncertainty_m": 10.0,
        "units": {"sharpest_right_turn": "degrees"},
        "basis": "450 m is the ruling's 3 minutes at 2.5 m a second. A bend counts as a right turn when it is nearer a "
                 "right angle than straight on, so from 45 degrees. 10 m covers the two doors' places and the 2 m texels; "
                 "10 degrees covers headings read over 10 m of a route on them.",
        "coverage": SUFFICIENT,
        "values": {"route_length": "Length of the street route", "sharpest_right_turn": "Sharpest right turn on it",
                   "right_turn_after": "Walk before that turn"},
        "scope": "The shortest route that keeps to the mapped streets, from outside the teashop's front to outside the "
                 "inn's, with each bend's change of heading over 10 m either side of it.",
        "limitations": "Doors stand for the middle of each front; other pedestrians and the weather are not modelled.",
    },
    GRAWP_WALK_MEASUREMENT: {
        "row": "ootp30-further-substantial-walk-deep",
        "requirement_key": "44ccea3dddc60d821df7eceba8ba15a2c72a8c8b8e0f47ad59f426c775e1d0c4",
        "title": "Last walk from the Forest path to Grawp's clearing",
        "conditions": [{"metric": "shortest_last_walk", "maximum_m": 800.0},
                       {"metric": "longest_last_walk", "minimum_m": 440.0}],
        "uncertainty_m": 20.0,
        "basis": "The ruling's 440 to 800 m. The walk may leave the path anywhere along it, so some last walk is in that "
                 "range exactly when the shortest is at most 800 m and the longest at least 440 m. 20 m covers the path's "
                 "texels and the clearing's 8 m outline.",
        "coverage": SUFFICIENT,
        "values": {"shortest_last_walk": "Least the last walk can be: straight from the path's nearest point to the clearing's edge",
                   "longest_last_walk": "Straight to it from the path's farthest point",
                   "leaving_depth": "How far inside the Forest the nearest point lies"},
        "scope": "Every point of the mapped path that enters the Forest by the hut, inside the Forest, against the outline "
                 "of Grawp's clearing.",
        "limitations": "The least is a lower bound, not the walk in the story, which leaves the path at a place the scene does "
                       "not mark and winds between trees. It can show the walk is too long, never how long it is.",
    },
    STADIUM_WALK_MEASUREMENT: {
        "row": "redo-stadium-lawn-forest-route",
        "requirement_key": "848dddac089a338fbf38b5f773a628b15689d64b1a314e72495daf610a5dc2dc",
        "title": "Grass walk from the stadium's stands to the Forest's edge",
        "pass_only": True,         # one walk is traced: it can show that such a walk exists, not that none does
        "conditions": [{"metric": "along_paths", "maximum_m": 0.0}],
        "uncertainty_m": 0.0,
        "basis": "The ruling: a footpath may be crossed, not followed. A stretch on a path no longer than twice the path's "
                 "width is a crossing (at 30 degrees to it, or squarer); anything longer counts as following it. That rule "
                 "already allows for the texels, so there is no further allowance.",
        "coverage": SUFFICIENT,
        "values": {"along_paths": "Walk that follows a path rather than crossing it", "walk_length": "Length of the walk",
                   "on_paths": "Walk on paths in all, crossings included"},
        "scope": "The walk from any grass beside the stands to any grass beside the Forest that keeps off paths as far as "
                 "it can, over meadow and lawn with no trees, building, wall, hedge or water.",
        "limitations": "Grass is read from the page's ground colours on a 2 m grid, and trees from how dense the woods are.",
    },
    WINDOW_CROWD_MEASUREMENT: {
        "row": "redo2a-cabin-crowd-window-capacity",
        "requirement_key": "db654ced72e9be83810eb1497d34700b5665989eafb6d77da5dd949bde920873",
        "title": "Pupils who can stand with their faces at the hut's four windows",
        "pass_only": True,         # the ruling: failing a slot count alone does not contradict the book
        "conditions": [{"metric": "fewest_faces", "minimum": 11, "uncertainty": 0}],
        "uncertainty_m": 0.01,
        "units": {"fewest_faces": "pupils", "most_faces": "pupils", "fewest_upright": "pupils", "windows": "windows"},
        "basis": "The rulings' class of 20, most of it at least 11, one rank, every width from 0.40 to 0.45 m, and only faces at "
                 "the glass. Each pupil is placed, not counted by spacing: a head 0.16 m wide with its nose at the glass and "
                 "clear of the window's edges, and a body as wide as the pupil and 0.24 m deep standing on the floor, clear of "
                 "the wall and of the next one. Leaning in by about 13 degrees puts the nose 0.15 m ahead of the chest, so a "
                 "shoulder may stand behind the wall beside the glass; its depth is taken as anything up to that.",
        "known_before": "This count was already measured, 12 at every width, before the ruling chose it over the upright places.",
        "coverage": SUFFICIENT,
        "values": {"fewest_faces": "Places with a face at the glass, at the least roomy width",
                   "most_faces": "Places with a face at the glass, at the roomiest width",
                   "fewest_upright": "Upright places inside the openings, at the least roomy width",
                   "windows": "Glazed windows", "narrowest_window": "Narrowest glazed opening"},
        "scope": "The modelled glass of each window, with one rank placed at every 5 mm of width from 0.40 to 0.45 m and every "
                 "depth of wall behind the glass from none to 0.15 m, taking the worst.",
        "limitations": "The hut's inside is not modelled: its wall's depth is assumed, and its furniture is not placed.",
    },
    TASK_TREES_MEASUREMENT: {
        "row": "redo2a-task-ground-adjoining-trees",
        "requirement_key": "4c07ca2cb382a9faba7b38ae2c90c10d1986d7d7e39f6748d1e26497d65f65b9",
        "title": "Trees bordering the way in to the first task's ground",
        "pass_only": True,         # one way in is traced
        "conditions": [{"metric": "trees_passed", "minimum": 2, "uncertainty": 1}],
        "uncertainty_m": 2.0,
        "units": {"trees_passed": "trees", "trees_on_left": "trees", "trees_on_right": "trees"},
        "basis": "The ruling's two standing trees, bordering the way in and passed before the clearing, with no one distance. Our "
                 "working definition of bordering, not the owner's: nothing stands between the tree and the walker, no other "
                 "crown, wall or building, and the gap from the walked line to its crown is narrower than that crown. A tree is "
                 "passed when the walk comes nearest it at least a stride (1 m) before the clearing. The way in is the walk's "
                 "last stretch outside the clearing, as long as the clearing's own radius. One tree either way covers a hash "
                 "the GPU may round differently.",
        "known_before": "The nearest crown, 1.03 m from the line, and 11 trees within 15 m of it had been counted before; how many "
                        "border it in this sense had not.",
        "coverage": SUFFICIENT,
        "values": {"trees_passed": "Standing trees that border the way in and are passed before the clearing",
                   "trees_on_left": "Of them, on the left", "trees_on_right": "Of them, on the right",
                   "widest_gap": "Widest gap from the walk to one of their crowns",
                   "way_in_length": "Length of the way in", "clearing_radius": "Radius of the clearing's largest open circle"},
        "scope": "The clearing at the place recorded for the dragons' standing ground, the walk to it from the hut "
                 "round the Forest's edge, and the trees the page stands along that walk's last stretch.",
        "limitations": "Other ways in are not traced. The tent, the fence and the dragons are not modelled.",
    },
    WILLOW_KNOT_MEASUREMENT: {
        "row": "redo2a-willow-branch-operated-knot",
        "requirement_key": "bb718dc68fc748982afda69e09bbcff0d2ddc4ec6447447565ad779628c38f76",
        "title": "Reaching the Willow's knot with a 3 m branch",
        "pass_only": True,         # a sampled search
        "conditions": [{"metric": "clear_stances", "minimum": 1, "uncertainty": 0}],
        "uncertainty_m": 0.05,
        "units": {"clear_stances": "stances", "stances_tried": "stances"},
        "basis": "The ruling's branch, 3 m from hand to tip, held by someone standing on the ground. The hand is 0.8 to "
                 "1.4 m up, from hip to shoulder; the branch is 5 cm thick; the body is an upright column 0.5 m across and "
                 "1.75 m tall standing 0.3 m behind the hand.",
        "coverage": SUFFICIENT,
        "values": {"clear_stances": "Stances that reach the knot with nothing in the way", "stances_tried": "Stances tried",
                   "knot_height": "Knot above the ground at its foot"},
        "scope": "Stances every 5 degrees round the knot and every 0.1 m of hand height, against the Willow's modelled "
                 "trunk, roots and limbs and the page's ground.",
        "limitations": "The Willow's limbs are taken as still.",
    },
    DRAGON_CLUMP_MEASUREMENT: {
        "row": "redo2b-dragon-approach-tree-clump",
        "requirement_key": "c2cbb75b771c56c0920b711805ace25799c0ecd4b660e0df2ba2522ea1fdeec1",
        "title": "Clump of trees on the way to the dragons' ground",
        "pass_only": True,         # one way round the Forest's edge is traced
        "conditions": [{"metric": "bulge_against_half_circle", "minimum": 1.0, "uncertainty": 0.15},
                       {"metric": "bulge_area", "maximum": 5000.0, "uncertainty": 300.0},
                       {"metric": "trees_in_bulge", "minimum": 3, "uncertainty": 1},
                       {"metric": "bulge_before_clearing", "minimum_m": 0.0}],
        "uncertainty_m": 2.0,
        "units": {"bulge_against_half_circle": "times", "bulge_area": "m2", "trees_in_bulge": "trees", "trees_in_clump": "trees"},
        "basis": "The ruling: a bulge of the Forest's edge counts if it is a distinct local feature that the walk passes before the "
                 "clearing. Our working definition, not the owner's. Distinct: it stands out from the edge at least as far as a "
                 "half circle on its neck would, by area, the test the Law of the Sea convention (article 10) uses to tell a "
                 "bay from a mere curve of the coast. Local: under half a hectare, below which the National Forest Inventory "
                 "does not count trees as woodland. Passed: the walk keeps within 15 m of its whole edge, from one end of the "
                 "neck to the other, before the clearing. At least three trees stand in it. 0.15 and 300 m2 cover an edge read "
                 "on a 2 m grid, one tree a hash the GPU may round differently.",
        "known_before": "The Forest's southern lobe was known to lie between the hut and the clearing, and the largest separate clump "
                        "to have two trees; no bulge had been measured.",
        "coverage": SUFFICIENT,
        "values": {"bulge_against_half_circle": "Bulge's area against a half circle's on its neck", "bulge_area": "Bulge's area",
                   "bulge_neck": "Width of its neck", "trees_in_bulge": "Standing trees in it",
                   "bulge_before_clearing": "Walk left from the end of the bulge to the clearing",
                   "trees_in_clump": "Trees in the largest clump apart from the Forest that the walk passes",
                   "walk_length": "Length of the walk"},
        "scope": "The walk from the hut round the Forest's edge to the clearing recorded as the dragons' standing ground, and "
                 "every bulge of that edge the walk goes round, taking the most distinct.",
        "limitations": "One walk is traced. Whether the bulge hides the clearing is not tested.",
    },
    HONEYDUKES_MEASUREMENT: {
        "row": "redo2b-honeydukes-broomsticks-encounter",
        "requirement_key": "d257987f3a1d2cb94babc53827d9ca758312c1702dee8027a5752b34b31404aa",
        "title": "Someone beside Honeydukes and someone outside the Three Broomsticks",
        "conditions": [{"metric": "closest_pair", "maximum_m": 20.0},
                       {"metric": "clear_pairs", "minimum": 1, "uncertainty": 0, "pass_only": True}],
        "uncertainty_m": 1.0,
        "units": {"clear_pairs": "pairs"},
        "basis": "The ruling's 20 m with a clear view, between places along the Honeydukes wall and along the street just "
                 "outside the inn: within 0.5 m of the one and 3 m of the other. 1 m covers the walls' footprints.",
        "coverage": SUFFICIENT,
        "values": {"closest_pair": "Closest two such places", "clear_pairs": "Pairs within 20 m that see each other"},
        "scope": "Standing places every metre round both buildings; pairs within 20 m are checked at eye height against the "
                 "village's buildings and the page's ground.",
        "limitations": "People, carts and stalls in the street are not modelled.",
    },
    OVERSHOOT_MEASUREMENT: {
        "row": "redo2b-puddifoots-scrivenshafts-nearby",
        "requirement_key": "b79dd5137543e91a3900f9774ee2e293bc21193bde481053187c62560022bdd1",
        "title": "Overshooting Madam Puddifoot's to land near Scrivenshaft's",
        "conditions": [],          # the ruling leaves open where the jump starts, so nothing can be passed or failed yet
        "uncertainty_m": 2.0,
        "units": {"slight_enough": "%", "slight_and_beyond": "%"},
        "basis": "The ruling's two conditions, an overshoot of at most half the jump and a landing within 30 m of "
                 "Scrivenshaft's, are applied to every start; where the jump starts has not been ruled, so no result is "
                 "drawn.",
        "coverage": "partial",
        "values": {"least_overshoot": "From outside Puddifoot's to within 30 m of Scrivenshaft's",
                   "least_jump": "Shortest jump for which that is at most half",
                   "longest_jump_in_village": "Longest jump to Puddifoot's from open ground in the village",
                   "slight_enough": "Open ground in the village far enough away for that overshoot to be slight",
                   "slight_and_beyond": "Open ground from which the landing is also farther on than Puddifoot's"},
        "scope": "Every open spot of a 2 m grid within the village's extent as the start, the front of Puddifoot's as the aim, "
                 "and any point within 30 m of Scrivenshaft's as the landing.",
        "limitations": "Where the jump starts has not been ruled, so this settles nothing yet.",
    },
    HONEYDUKES_WAY_MEASUREMENT: {
        "row": "poa10-way-between-honeydukes-three",
        "requirement_key": "0e6d46ff4efaaa0a1b4529dfb493974b7d18387e6e969f5044048e84eb554929",
        "title": "Honeydukes, the inn and the shops between them",
        "conditions": [{"metric": "opposite_sides", "minimum_m": 0.0},
                       {"metric": "post_office_above_honeydukes", "minimum_m": 0.0},
                       {"metric": "zonkos_above_post_office", "minimum_m": 0.0}],
        "uncertainty_m": 2.0,
        "basis": "Only signs are needed: opposite sides of the street, and the order of the shops. 2 m covers the traced "
                 "centre line.",
        "coverage": SUFFICIENT,
        "values": {"opposite_sides": "Nearer front's distance from the street's centre line, positive when the two are on "
                                     "opposite sides",
                   "post_office_above_honeydukes": "Post Office farther up the street than Honeydukes",
                   "zonkos_above_post_office": "Zonko's farther up the street than the Post Office"},
        "scope": "The middle of each named shop's front, placed along and across the High Street's traced centre line; up is "
                 "towards its castle end.",
        "limitations": "The shops' order is by the middles of their fronts.",
    },
    LANE_MOUTH_MEASUREMENT: {
        "row": "ootp16-scrivenshafts-lies-high-street",
        "requirement_key": "541245306de0681192b8261315fc522f8090624c2c38bb8814b497161ebae48a",
        "title": "Scrivenshaft's on the High Street by the Hog's Head's lane",
        "conditions": [{"metric": "from_lane_mouth", "maximum_m": 60.0},
                       {"metric": "buildings_before_front", "maximum": 0, "uncertainty": 0}],
        "uncertainty_m": 5.0,
        "units": {"buildings_before_front": "buildings"},
        "basis": "The register's 60 m from the lane's mouth. A shop is on the street when no building stands between its "
                 "front and the street's centre line. 5 m covers where a lane's mouth begins.",
        "coverage": SUFFICIENT,
        "values": {"from_lane_mouth": "Along the High Street from the lane's mouth to the shop",
                   "buildings_before_front": "Buildings between the shop's front and the street",
                   "lane_length": "Length of the inn's side lane"},
        "scope": "The shortest street route from the Hog's Head's front to the High Street's centre line, and the shop's "
                 "front along that line.",
        "limitations": "Doors stand for the middle of each front.",
    },
    SHOPPING_MEASUREMENT: {
        "row": "redo-village-teashop-shopping-sequence",
        "requirement_key": "7f63c9d6957b5dbad5620942da539f66d441d1ebe843bf0e6fa2abff04140a54",
        "title": "Walking from the school past the shops to Madam Puddifoot's",
        "conditions": [{"metric": "doubled_back", "maximum_m": 10.0, "uncertainty": 5.0, "pass_only": True},
                       {"metric": "passes_scrivenshafts", "maximum_m": 16.0, "pass_only": True},
                       {"metric": "scrivenshafts_past_dervish", "minimum_m": 0.0},
                       {"metric": "teashop_turn_past_scrivenshafts", "minimum_m": 0.0},
                       {"metric": "teashop_off_street", "minimum_m": 16.0}],
        "uncertainty_m": 2.0,
        "basis": "The words give an order: into the village towards Dervish & Banges, past Scrivenshaft's, up the side road. So "
                 "one walk must do it in that order, and without doubling back, which they do not mention; 10 m allows for "
                 "stepping up to a shop. It passes a shop when it goes by within the 16 m either side of the traced line in "
                 "which the village builder looks for the street's own road, and the teashop is off the street beyond that. "
                 "2 m covers the line.",
        "coverage": SUFFICIENT,
        "values": {"doubled_back": "Street walked twice", "passes_scrivenshafts": "Nearest the walk comes to Scrivenshaft's front",
                   "scrivenshafts_past_dervish": "Scrivenshaft's farther down the street than Dervish & Banges",
                   "teashop_turn_past_scrivenshafts": "Turn to the teashop farther down than Scrivenshaft's",
                   "teashop_off_street": "Teashop's front from the street's centre line", "walk_length": "Length of the walk",
                   "shorter_way_doubles_back": "Street walked twice if they take the shortest way in"},
        "scope": "A walk that keeps to the mapped streets from just outside the gates to Dervish & Banges' front without using "
                 "the High Street below it, and on from there to the teashop's front.",
        "limitations": "The shoppers need not enter any shop. The lane that avoids doubling back need not be the shortest way in.",
    },
    INN_ROUTE_MEASUREMENT: {
        "row": "redo-broomsticks-school-high-street-route",
        "requirement_key": "6aa84a531463e0b7966112666bb2db6a1c20a9ee63380a6bea3de8aa34495b54",
        "title": "Passing the Three Broomsticks between school and village",
        "conditions": [{"metric": "passes_inn", "maximum_m": 16.0, "pass_only": True},
                       {"metric": "street_before_inn", "minimum_m": 0.0, "pass_only": True},
                       {"metric": "buildings_before_inn", "maximum": 0, "uncertainty": 0}],
        "uncertainty_m": 2.0,
        "units": {"buildings_before_inn": "buildings"},
        "basis": "The inn is on the route when a walk between the school and the shops beyond it goes along the High Street and "
                 "by its front, within the 16 m either side of the traced line in which the village builder looks for the "
                 "street's own road. Its place along the street alone would not show that anyone walks past. 2 m covers the "
                 "line.",
        "coverage": SUFFICIENT,
        "values": {"passes_inn": "Nearest the walk comes to the inn's front",
                   "street_before_inn": "High Street walked before reaching the inn",
                   "buildings_before_inn": "Buildings between the inn's front and the street", "walk_length": "Length of the walk"},
        "scope": "The shortest walk that keeps to the mapped streets from just outside the gates to Honeydukes, which stands "
                 "farther down the High Street than the inn.",
        "limitations": "The street's slope is not part of this requirement. Other ways reach the village's far end.",
    },
    GATES_CLIMB_MEASUREMENT: {
        "row": "gof24-trip-high-street-castle",
        "requirement_key": "ea8b063d7252a3b1ed9f62571411323e714517df7125518a536932222cfcf5a8",
        "title": "Climb from the inn's door up to the school",
        "conditions": [{"metric": "gates_above_inn", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "basis": "Uphill on balance: the gates higher than where the trip starts, outside the inn. 0.25 m is the register's "
                 "tolerance for ground heights.",
        "coverage": SUFFICIENT,
        "values": {"gates_above_inn": "Gates above the street outside the inn", "road_length": "Length of the road",
                   "total_ascent": "Total climb along the road", "highest_above_inn": "Highest point of the road above the inn"},
        "scope": "The page's ground every 2 m along the shortest street route from outside the Three Broomsticks to just "
                 "outside the gates.",
        "limitations": "The road also falls on the way; only the balance is tested.",
    },
    TEA_WALK_MEASUREMENT: {
        "row": "ps8-walk-castle-hagrids-hut",
        "requirement_key": "8f8f52936ade153ef08098053e97b5e1a61efcdb7d6cfa1bcd7ee9b981ab2525",
        "title": "How long the walk to tea at Hagrid's is",
        "conditions": [{"metric": "walk_length", "maximum_m": 450.0}],
        "uncertainty_m": 10.0,
        "units": {"minutes": "minutes"},
        "basis": "The register's 450 m, about six minutes at 1.25 m a second. 10 m covers both doors and the 2 m texels.",
        "coverage": SUFFICIENT,
        "values": {"walk_length": "Length of the walk", "minutes": "Time at 1.25 m a second"},
        "scope": "The shortest walk from the foot of the main doors' steps to the hut's front over ground clear of "
                 "buildings, castle masonry, walls, hedges, water and trees.",
        "limitations": "The shortest clear walk stands for the pupils' own way.",
    },
    DRIVE_END_MEASUREMENT: {
        "row": "hbp25-gates-drives-lower-far",
        "requirement_key": "ab7d8298c780847b509f764eb8ff98869ac1c5aa4e8db9b89aa1cbcbe14f1278",
        "title": "Gates at the far, lower end of the drive",
        "conditions": [{"metric": "steps_above_gates", "minimum_m": 0.0},
                       {"metric": "gates_beyond_drive", "minimum_m": 0.0, "uncertainty": 2.0}],
        "uncertainty_m": 0.25,
        "basis": "The owner's reading: the gates are the drive's far end from the castle, not its lowest point. Only signs "
                 "are needed: the gates below the steps, and farther from the castle than the rest of the drive. 0.25 m is "
                 "the register's tolerance for ground heights, 2 m a texel.",
        "coverage": SUFFICIENT,
        "values": {"steps_above_gates": "Foot of the castle steps above the gates",
                   "gates_beyond_drive": "Gates farther from the steps than any other point of the drive",
                   "drive_length": "Length of the drive", "lowest_below_gates": "Drive's lowest point below the gates"},
        "scope": "The shortest route that keeps to the mapped drive, from the foot of the main doors' steps to just inside "
                 "the gates, with the page's ground every 2 m.",
        "limitations": "The last 20 m before the gates are not compared with the gates themselves.",
    },
    STATION_LANE_MEASUREMENT: {
        "row": "ootp11-lane-between-station-gates",
        "requirement_key": "29bbba4a38796e271fa0e8193298c971373ce9de69667c1d4af2c79088b91603",
        "title": "Lane from the station to the winged-boar gates",
        "conditions": [{"metric": "lane_length", "minimum_m": 1000.0, "uncertainty": 25.0},
                       {"metric": "gates_above_station", "minimum_m": 0.0},
                       {"metric": "boars_on_pillars", "minimum": 2, "uncertainty": 0},
                       {"metric": "gates_above_inn", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "units": {"boars_on_pillars": "statues"},
        "basis": "The register's 1 km, net climb towards the gates and two boars. The village road goes back up on the trip the "
                 "row quotes, from the Three Broomsticks to the gates, so its ends are the inn and the gates; upper Hogsmeade "
                 "stands above the gates, which the register accepts. 25 m covers where the lane starts at the station; 0.25 m "
                 "is the register's tolerance for ground heights.",
        "coverage": SUFFICIENT,
        "values": {"lane_length": "Length of the lane", "gates_above_station": "Gates above the lane's start",
                   "boars_on_pillars": "Winged boars standing above head height at the gates",
                   "gates_above_inn": "Gates above the street outside the Three Broomsticks",
                   "gates_above_street_top": "Gates above the High Street's castle end"},
        "scope": "The shortest route that keeps to the mapped roads from the station building's road side to just outside "
                 "the gates, the page's ground at its ends and in the village, and the modelled boar statues.",
        "limitations": "The lane's own ups and downs are not bounded; hedges and surfacing are not tested.",
    },
    LAKESIDE_SLOPE_MEASUREMENT: {
        "row": "ps16-lakeside-grassy-slope-scrambled",
        "requirement_key": "c2f826d87cb483a7f23f2b9d4e633ebadee1a131dd62522eb6df93ea5845fa0d",
        "title": "Grassy slope from the lakeside up to Hagrid's hut",
        "pass_only": True,         # one way up is traced
        "conditions": [{"metric": "lawn_share", "minimum": 80.0, "uncertainty": 3.0},
                       {"metric": "climb", "minimum_m": 10.0}],
        "uncertainty_m": 0.5,
        "units": {"lawn_share": "%"},
        "basis": "The register's 80% lawn and 10 m climb. 3 points and 0.5 m cover the 2 m texels at the bank and the hut.",
        "coverage": SUFFICIENT,
        "values": {"lawn_share": "Share of the way on lawn", "climb": "Hut's front above the bank",
                   "walk_length": "Length of the way"},
        "scope": "The way from any dry bank of the lake to the hut's front that keeps to lawn as far as it can, no step "
                 "between neighbouring points of a 2 m grid steeper than 45 degrees, clear of trees, buildings, walls and hedges.",
        "limitations": "A scramble allows steeper ground than a walk; footing is not modelled.",
    },
    CASTLE_LAWNS_MEASUREMENT: {
        "row": "ps9-lawns-run-down-pitch",
        "requirement_key": "f8faae1cd745ffe0e73f0c2f3270856ae97f8c79d98bd8635b4a950518b11bc8",
        "title": "Lawns below the castle, to the smooth lawn, the pitch and the Willow",
        "conditions": [{"metric": "fall_to_smooth_lawn", "minimum_m": 0.0, "pass_only": True},
                       {"metric": "smooth_lawn_share", "minimum": 50.0, "uncertainty": 3.0, "pass_only": True},
                       {"metric": "smooth_lawn_side", "minimum_m": 40.0, "uncertainty": 2.0},
                       {"metric": "climb_from_pitch", "minimum_m": 20.0},
                       {"metric": "pitch_lawn_share", "minimum": 80.0, "uncertainty": 3.0, "pass_only": True},
                       {"metric": "climb_from_willow", "minimum_m": 10.0},
                       {"metric": "willow_lawn_share", "minimum": 50.0, "uncertainty": 3.0, "pass_only": True}],
        "uncertainty_m": 0.5,
        "units": {"smooth_lawn_share": "%", "pitch_lawn_share": "%", "willow_lawn_share": "%"},
        "basis": "The lawns lead down to the smooth lawn itself, so a walk must reach it, falling, and mostly on lawn (over "
                 "half); that lawn is the one flying-lawn-v1 bounds, 40 m on a side. The register adds 20 m of climb and 80% "
                 "lawn from the pitch, and 10 m from the Willow. No walk is steeper than the 30% used for walks here. 3 points "
                 "and 0.5 m cover the texels at each end.",
        "coverage": SUFFICIENT,
        "values": {"fall_to_smooth_lawn": "Steps' foot above the smooth lawn where the walk reaches it",
                   "smooth_lawn_share": "Lawn on that walk down",
                   "smooth_lawn_side": "Side of a square as large as that lawn, across from the Forest",
                   "climb_from_pitch": "Steps' foot above the pitch's entrance", "pitch_lawn_share": "Lawn on the walk from it",
                   "climb_from_willow": "Steps' foot above the Willow's ground", "willow_lawn_share": "Lawn on the walk from it"},
        "scope": "The biggest flat lawn more than 90 degrees round from the Forest, and the walks to it, from the pitch's "
                 "entrance and from beside the Willow, between each and the foot of the main doors' steps, that keep to lawn "
                 "as far as they can.",
        "limitations": "One walk of each kind is traced, so too little lawn on it settles nothing.",
    },
    FOREST_PATH_MEASUREMENT: {
        "row": "cos15-path-before-leaving-aragog",
        "requirement_key": "c00859653f464a330be4b0cf9a0ec9d9934b91649e0ff24f41e42b41dcaa1ab4",
        "title": "Length of the path into the Forest by the hut",
        "conditions": [{"metric": "farthest_along_path", "minimum_m": 1000.0, "pass_only": True},
                       {"metric": "whole_path", "minimum_m": 1000.0}],
        "uncertainty_m": 25.0,
        "basis": "The register's 1 km, twenty minutes at a slow night walk of 3 km an hour. The path fails only if all its "
                 "branches together are shorter than that. 25 m covers where the Forest's edge crosses it.",
        "coverage": SUFFICIENT,
        "values": {"farthest_along_path": "Along the path from the Forest's edge to its farthest point",
                   "whole_path": "All the path's branches inside the Forest together"},
        "scope": "The mapped earth path that enters the Forest nearest the hut, followed inside the Forest.",
        "limitations": "The path is the earth track the page draws, on a 2 m grid, carried on over breaks of up to 15 m such as "
                       "a ford; a way with no track drawn is not counted.",
    },
    FOREST_FORK_MEASUREMENT: {
        "row": "ps15-walk-forest-split-left",
        "requirement_key": "6cda8cf266d41fb229c4bf081728fb0721b3b33aa238c107e009103e5fc6e437",
        "title": "Where the Forest path divides",
        "conditions": [{"metric": "forks", "minimum": 1, "uncertainty": 0}, {"metric": "first_fork", "maximum_m": 300.0}],
        "uncertainty_m": 10.0,
        "units": {"forks": "forks", "arms_apart": "degrees"},
        "basis": "The register's 300 m from the Forest's edge. A branch counts when it runs at least 30 m on from the fork, "
                 "well beyond the spurs that thinning leaves on a path about 6 m wide. 10 m covers the edge and the fork.",
        "coverage": SUFFICIENT,
        "values": {"forks": "Places where the path divides", "first_fork": "Along the path from the Forest's edge to the first",
                   "arms_apart": "Angle between that fork's two ways on"},
        "scope": "The mapped earth path that enters the Forest nearest the hut, with every branch that runs on at least 30 m.",
        "limitations": "Which way each party went is not modelled.",
    },
    FOREST_STREAM_MEASUREMENT: {
        "row": "ps15-running-water-within-wood",
        "requirement_key": "564fd77355951f9c46549f6091f18e51f424993874cb16eef346f32a311f00bd",
        "title": "Running water near the Forest path",
        "conditions": [{"metric": "nearest_stream", "maximum_m": 50.0}],
        "uncertainty_m": 3.0,
        "basis": "The register's 50 m from a path inside the Forest. 3 m covers the path's and the stream's 2 m texels.",
        "coverage": SUFFICIENT,
        "values": {"nearest_stream": "From the path inside the Forest to the nearest running water",
                   "along_path": "Along the path from the Forest's edge to that point"},
        "scope": "The mapped earth path that enters the Forest nearest the hut, against every watercourse; the lake does not "
                 "count.",
        "limitations": "How far the sound carries is not modelled.",
    },
    ARAGOG_RETURN_MEASUREMENT: {
        "row": "cos15-return-through-trees-takes",
        "requirement_key": "0a712002652cb221bb49709d888de0237f78acfcf34f498804538aea0ed9bc98",
        "title": "A way for the enchanted car out of Aragog's hollow to the Forest's edge",
        "conditions": [{"metric": "average_speed", "minimum": 3.0, "uncertainty": 0.15, "pass_only": True},
                       {"metric": "average_speed", "maximum": 30.0, "uncertainty": 0.15, "pass_only": True},
                       {"metric": "straight_distance", "maximum_m": 5000.0},
                       {"metric": "start_inside_hollow", "minimum_m": 0.0, "uncertainty": 5.0},
                       {"metric": "climb_out", "minimum_m": 0.0, "uncertainty": 1.0},
                       {"metric": "wooded_share", "minimum": 50.0, "uncertainty": 5.0, "pass_only": True},
                       {"metric": "nearest_trunk", "minimum_m": 1.1, "uncertainty": 0.05, "pass_only": True},
                       {"metric": "sharpest_turn", "maximum": 58.0, "uncertainty": 3.0, "pass_only": True},
                       {"metric": "deepest_water", "maximum_m": 0.25, "uncertainty": 0.05, "pass_only": True}],
        "uncertainty_m": 25.0,
        "units": {"wooded_share": "%", "sharpest_turn": "degrees", "steepest_climb": "%", "steepest_tilt": "%",
                  "average_speed": "km/h"},
        "basis": "The owner's ruling: the car is enchanted and has no slope limit, but needs room to drive, on one way from inside the "
                 "hollow, up its side, to the Forest's edge. The register's ten minutes at 3 to 30 km an hour, so 0.5 to 5 km. Room, "
                 "ours: a Ford Anglia is 1.46 m wide and turns in a circle about 9.8 m across, and sweeps about 2.2 m at full lock, "
                 "so no trunk stands within 1.1 m of the line, on the hollow's side as in the wood, and over 5 m the line turns at "
                 "most 58 degrees. Water stays below its hubs, 0.25 m. It drives through trees, so over half the way is wooded. "
                 "The way keeps off ground too steep for an ordinary car (50% to stand on, 1 in 3 to climb) wherever it can, and "
                 "how steep it gets is reported.",
        "known_before": "The owner ruled knowing that the hollow's gentlest side is 70% steep and that the row would probably pass. A "
                        "2,061 m way with room for the car had been traced from the rim; the way up the side had been traced "
                        "without regard to the trees on it, so whether the car has room there was not known.",
        "coverage": SUFFICIENT,
        "values": {"route_length": "Length of the way", "average_speed": "Speed that covers it in ten minutes",
                   "straight_distance": "Straight from the hollow to the Forest's edge by the hut",
                   "start_inside_hollow": "Where the car starts, in from the hollow's edge",
                   "climb_out": "Hollow's rim, where the car leaves it, above its floor", "wooded_share": "Dense Forest on the way",
                   "nearest_trunk": "Nearest trunk to the car's line", "sharpest_turn": "Sharpest turn, over 5 m",
                   "steepest_climb": "Steepest climb or fall along it", "steepest_tilt": "Steepest ground the car stands on",
                   "too_steep_for_an_ordinary_car": "Length of it too steep for an ordinary car",
                   "deepest_water": "Deepest water crossed"},
        "scope": "The shortest way found on a 1 m grid from the hollow's lowest ground to where the path by the hut enters the "
                 "Forest, within 250 m of the straight line, between the trunks of the trees the page stands.",
        "limitations": "The page's small bumps, up to about a metre, and fallen wood are not in the ground measured. Branches "
                       "may brush the car, as they do in the book.",
    },
    ARAGOG_DESCENT_MEASUREMENT: {
        "row": "cos15-least-part-off-path",
        "requirement_key": "41d2be9ed16e1bc1b7bca88742b9a746c2e5f8d12616f0db7a7119c86761333b",
        "title": "Ground falling on the way to Aragog",
        "pass_only": True,         # straight ways off the path are tried, not every way
        "conditions": [{"metric": "greatest_fall", "minimum_m": 20.0}],
        "uncertainty_m": 1.0,
        "basis": "The register's fall of at least 20 m over a stretch of at least 300 m inside the Forest, short of the "
                 "hollow's own rim. 1 m covers the regional ground's 10 m texels.",
        "coverage": SUFFICIENT,
        "values": {"greatest_fall": "Greatest fall over a wooded stretch of 300 m or more", "stretch": "Length of that stretch"},
        "scope": "Straight ways from every 50 m of the path by the hut to the hollow's rim, with the page's ground every 10 m, "
                 "counting only stretches wholly inside the dense Forest.",
        "limitations": "The walkers' own way through the trees is not traced.",
    },
    GOALS_MEASUREMENT: {
        "row": "ps10-goals-approximately-feet-tall",
        "requirement_key": "b40c73f76e59206524a84ce08a0b17fb1779a6068d3ae9e0d5e08fce6bb55ae8",
        "title": "Height of the Quidditch goals",
        "conditions": [{"metric": "lowest_goal", "minimum_m": 13.7}, {"metric": "highest_goal", "maximum_m": 16.8},
                       {"metric": "ends_with_goals", "minimum": 2, "uncertainty": 0}],
        "uncertainty_m": 0.25,
        "units": {"ends_with_goals": "ends", "goals": "goals"},
        "basis": "The register's 13.7 to 16.8 m (45 to 55 ft) at both ends, with its 0.25 m tolerance for ground heights.",
        "coverage": SUFFICIENT,
        "values": {"lowest_goal": "Top of the lowest goal above the pitch", "highest_goal": "Top of the highest goal above it",
                   "ends_with_goals": "Ends of the pitch with goals", "goals": "Goals"},
        "scope": "Every standing gold pole with its hoop at the modelled pitch, from the page's ground at its foot to its top.",
        "limitations": "The goals' width and number are not part of this requirement.",
    },
    THREE_TOWERS_MEASUREMENT: {
        "row": "dh31-three-towers-dominate-other",
        "requirement_key": "4386d718d984dc6d123f5317907a4a396109ab56c79646e34010524204067fa1",
        "title": "The castle's three highest towers",
        "conditions": [{"metric": "lowest_named_above_others", "minimum_m": 0.0}],
        "uncertainty_m": 0.25,
        "basis": "Only the order is needed: the lowest of the three above everything else the castle has, whether or not the "
                 "scene lists it as a tower. Anything more than 2 m outside the three towers' own radii counts as the rest. "
                 "0.25 m is the register's tolerance.",
        "coverage": SUFFICIENT,
        "values": {"lowest_named_above_others": "Lowest of the three above the rest of the castle",
                   "ravenclaw": "Ravenclaw Tower's top above the platform", "astronomy": "Astronomy Tower's top above it",
                   "gryffindor": "Gryffindor Tower's top above it", "highest_other": "Highest point of the rest above it"},
        "scope": "The highest modelled castle masonry or roof within each of the three towers' own radius, and anywhere else on "
                 "the castle.",
        "limitations": "Heights are of the building only; nothing is said of what each tower is used for.",
    },
    RAVENCLAW_MEASUREMENT: {
        "row": "ootp18-ravenclaw-dormitory-lies-castles",
        "requirement_key": "cf86bb77ea29b298018b4e17605e6200a4d16decaeb9d0c0475611ea604c102a",
        "title": "Ravenclaw Tower on the castle's west side",
        "conditions": [{"metric": "from_west_end", "maximum": 50.0, "uncertainty": 2.0},
                       {"metric": "from_west_end", "maximum": 25.0, "uncertainty": 2.0, "pass_only": True}],
        "uncertainty_m": 2.0,
        "units": {"from_west_end": "%"},
        "basis": "The register's western quarter to pass. The book says only the west side, so it fails only if the tower is "
                 "in the eastern half. 2 points cover the tower's recorded centre.",
        "coverage": SUFFICIENT,
        "values": {"from_west_end": "Ravenclaw Tower's place across the castle, from its west end"},
        "scope": "The tower's recorded centre against the modelled castle's whole extent from west to east.",
        "limitations": "Which rooms are in the tower is not modelled.",
    },
    WADING_MEASUREMENT: {
        "row": "gof26-bather-wade-shallow-water",
        "requirement_key": "742bd68e1c06419f1e73251ba4b487bc2bbd0382f26e3e934733e624c6223516",
        "title": "Wading into the lake",
        "pass_only": True,         # sampled places along the shore
        "conditions": [{"metric": "wading_places", "minimum": 1, "uncertainty": 1}],
        "uncertainty_m": 0.25,
        "units": {"wading_places": "places", "places_tried": "places"},
        "basis": "Knee-deep at 0.45 m and waist-deep at 1.0 m, the depths the register gives for new-lake-far-end-shallows, "
                 "then deeper than 1.5 m. Wading needs a bed no steeper than the 30% used for walks here. One place either "
                 "way covers a stray texel.",
        "coverage": SUFFICIENT,
        "values": {"wading_places": "Shore places with such a way in", "places_tried": "Shore places tried",
                   "gentlest_to_waist": "Longest wade from the edge to waist depth"},
        "scope": "A straight way out from every dry point of a 2 m grid beside the lake, square to the shore, with the page's water depth every "
                 "0.5 m, growing all the way to waist depth.",
        "limitations": "How a bather reaches each place is not tested.",
    },
    SHALLOWS_MEASUREMENT: {
        "row": "new-lake-far-end-shallows",
        "requirement_key": "b42a17a9de743f763bcdd02d15d562b8c09beee46c6135088b215b056d49a89d",
        "title": "Stony shallows at the lake's edge",
        "pass_only": True,         # sampled places along the shore
        "conditions": [{"metric": "widest_shelf", "minimum_m": 2.0}],
        "uncertainty_m": 1.0,
        "units": {"stony_places": "places"},
        "basis": "The register's knee to waist depth (0.45 to 1.0 m) over at least 2 m on a stony bed before the lake deepens "
                 "past 1.5 m. 1 m is half a texel at each end of the shelf.",
        "coverage": SUFFICIENT,
        "values": {"widest_shelf": "Widest stony stretch between knee and waist depth",
                   "stony_places": "Shore places with one at least 2 m wide",
                   "deepest_shingle": "Deepest stony bed where one can wade"},
        "scope": "The same ways out from the shore as for wading, counting only those whose bed the page draws as shingle all "
                 "the way from knee to waist depth.",
        "limitations": "The page draws one shingle surface: single flat stones, slime and silt are not modelled.",
    },
    HIGH_GROUND_MEASUREMENT: {
        "row": "poa22-departing-train-eventually-lose",
        "requirement_key": "26b7c29db2e5a1a01821093f39f2bf0da57e3de853827bdc596bf9be933f0e92",
        "title": "High ground where the railway leaves",
        "pass_only": True,
        "conditions": [{"metric": "lowest_skyline_ahead", "minimum": 1.0, "uncertainty": 0.2}],
        "uncertainty_m": 1.0,
        "units": {"hidden_bearings": "%", "railway_leaves_at": "degrees", "railway_heads": "degrees",
                  "lowest_skyline_ahead": "degrees"},
        "basis": "The register's ground rising at least 1 degree, 2 km or more away, but on the railway's own bearings, not "
                 "on most of them: high ground elsewhere cannot hide the castle from the train. The railway is modelled only "
                 "to a point inside its tunnel, so even that would show only what lies ahead of it. 0.2 degrees covers the "
                 "whole degrees sampled.",
        "coverage": "partial",
        "values": {"lowest_skyline_ahead": "Lowest skyline between where the modelled railway ends and where it is heading",
                   "railway_leaves_at": "Bearing from the castle to the modelled railway's end",
                   "railway_heads": "The railway's own heading there", "railway_end_distance": "That end from the castle",
                   "hidden_bearings": "Bearings all round on which such ground rises"},
        "scope": "The page's ground from 2 to 30 km out on every whole degree, dropped for the earth's curve, seen from the "
                 "top of the castle's highest tower, against the modelled railway's last bearing and heading.",
        "limitations": "The railway's course beyond its tunnel is not modelled, so whether and where a train loses the castle "
                       "cannot be shown until it is.",
    },
    LANE_END_MEASUREMENT: {
        "row": "ootp16-hogs-head-lies-side",
        "requirement_key": "fed5597864a090b3669ef095512d52eebb788badd3d1b007eac6536864fbfd3c",
        "title": "Hog's Head at the end of its side street",
        "conditions": [{"metric": "post_office_past_zonkos", "minimum_m": 0.0},
                       {"metric": "side_street_past_post_office", "minimum_m": 0.0},
                       {"metric": "fronts_beyond_inn", "maximum": 0, "uncertainty": 0},
                       {"metric": "runs_past_inn", "maximum_m": 2.0, "uncertainty": 1.5},
                       {"metric": "turnings_before_inn", "maximum": 0, "uncertainty": 0, "pass_only": True}],
        "uncertainty_m": 2.0,
        "units": {"fronts_beyond_inn": "buildings", "turnings_before_inn": "turnings"},
        "basis": "The ruling's order, Zonko's, the Post Office, then the side street, and no other building fronting the street "
                 "between the inn and its end; it sets no distance. What counts as between is a convention, not the owner's: a "
                 "reviewer set it from the text without seeing any measurement. Fronts on both sides count. One wholly beyond the "
                 "inn's fails; every other must end level with or before the inn's far end, or overlap the inn's front and run at "
                 "most 2 m past it. Fronts are placed along the street by the street's own direction over the last 20 m before "
                 "the inn; 1.5 m covers outlines traced from a map of 0.72 m a pixel and a direction 5 degrees "
                 "out. A front is on the street where a point 2, 4 or 6 m straight out from any part of it is. Our working "
                 "definitions: a street ends where it stops, where it meets the High Street, or at a junction where no way on "
                 "keeps within 45 degrees of straight ahead; a branch shorter than 30 m is a yard, not a street. The way to the "
                 "inn must not turn off into another street. 2 m is a step of the grid.",
        "known_before": "This row had been measured, and was unsettled, before the reviewer's rule. That reading, on the 2 m grid, had "
                        "the house opposite run about 4 m past the inn's front; the reviewer had not seen it.",
        "coverage": SUFFICIENT,
        "values": {"post_office_past_zonkos": "Post Office past Zonko's, down the street from the castle end",
                   "side_street_past_post_office": "Side street's mouth past the Post Office",
                   "fronts_beyond_inn": "Other buildings whose whole front lies beyond the inn's",
                   "runs_past_inn": "Farthest another front runs past the far end of the inn's",
                   "turnings_before_inn": "Turnings into another street on the way to the inn",
                   "lane_to_inn": "Side street from its mouth to the inn", "lane_beyond_inn": "Side street from the inn to its end"},
        "scope": "The built shops' fronts along the High Street's traced line, and the mapped side street from its mouth past the "
                 "inn's front to its end, with the front of every village building on either side of it.",
        "limitations": "A side wall on the street is not a front. Which doors are used is not modelled.",
    },
    SWEEPING_DRIVE_MEASUREMENT: {
        "row": "poa5-long-sloping-sweeping-drive",
        "requirement_key": "ecd966bbe8809ab4688524be698262a745f2d84e1e7855869d95b96e89c53145",
        "title": "Length, climb, width and curves of the castle drive",
        "conditions": [{"metric": "drive_length", "minimum_m": 400.0, "uncertainty": 10.0},
                       {"metric": "steps_above_gates", "minimum_m": 10.0},
                       {"metric": "lowest_below_gates", "maximum_m": 12.0},
                       {"metric": "narrowest_width", "minimum_m": 6.1, "uncertainty": 1.0},
                       {"metric": "tightest_radius", "minimum_m": 16.0, "uncertainty": 1.5},
                       {"metric": "largest_turn", "minimum": 45.0, "uncertainty": 3.0}],
        "uncertainty_m": 0.25,
        "units": {"largest_turn": "degrees"},
        "basis": "The ruling's 6.1 m, White Hound's 20 ft for two carriages, all along the tested line, and broad continuous "
                 "curves; the register's 400 m, 10 m of climb and the 12 m dip the owner accepted. Our working definition of the "
                 "curves, agreed before measuring and not the owner's numbers: read over 10 m either side, no bend is tighter "
                 "than a 16 m radius, and at least one stretch keeps turning the same way through 45 degrees; the 16 m comes "
                 "from what a carriage can take, not from the scene. The reader was first tried on made-up roads drawn as the "
                 "build draws the map's: a straight one wobbles by up to 3.8 degrees, so turning back by up to 4 degrees is "
                 "ignored; the narrowest width reads up to 1.0 m out, a radius near 16 m up to 1.4 m, a turn up to 2.5 degrees. "
                 "A 45 degree corner reads 15 to 17 m, so it cannot pass.",
        "known_before": "Old notes gave this drive's widths, 5.4 to 15.5 m with a middle value of 7.2, and its length and climb had "
                        "been measured. The drive had been seen on a map picture when the curves were defined; its radii and "
                        "turns had not been measured.",
        "coverage": SUFFICIENT,
        "values": {"drive_length": "Length of the tested line", "steps_above_gates": "Foot of the castle steps above the gates",
                   "lowest_below_gates": "Drive's lowest point below the gates", "narrowest_width": "Drive's narrowest width",
                   "tightest_radius": "Tightest bend's radius", "largest_turn": "Largest turn that keeps going the same way",
                   "narrow_length": "Length narrower than 6.1 m", "usual_width": "Middle value of its widths"},
        "scope": "The drive's middle line, a point every metre, from 5 m inside the gates to one drive's width before the grass "
                 "island its turning loop goes round, with its edges read across it and the page's ground every 2 m.",
        "limitations": "Bends in the first and last 10 m are not read, nor is the loop. Where a path joins, the drive's own "
                       "edge is carried across the opening.",
    },
    CASTLE_HUT_LAWN_MEASUREMENT: {
        "row": "gof13-route-herbology-toward-hut",
        "requirement_key": "0691ce8130be1f147a2935b26503d0fa23470e4e70571822edfea88a6369aecd",
        "title": "Lawn from the castle steps down to Hagrid's hut",
        "conditions": [{"metric": "fall_to_hut", "minimum_m": 0.0},
                       {"metric": "narrowest_lawn", "minimum_m": 4.0, "uncertainty": 0.0},
                       {"metric": "longest_narrowing", "maximum_m": 4.0, "uncertainty": 0.0},
                       {"metric": "narrow_share", "maximum": 10.0, "uncertainty": 0},
                       {"metric": "forecourt", "maximum_m": 15.0, "uncertainty": 2.0, "pass_only": True},
                       {"metric": "hut_yard", "maximum_m": 15.0, "uncertainty": 2.0, "pass_only": True},
                       {"metric": "other_ground_at_ends", "maximum": 0, "uncertainty": 0, "pass_only": True}],
        "uncertainty_m": 0.25,
        "units": {"narrow_share": "%", "steepest": "%", "other_ground_at_ends": "places"},
        "basis": "The ruling: the lawn is continuous and ends lower by more than the 0.25 m the register allows ground heights; "
                 "climbs are reported and not capped. What counts as continuous is a convention, not the owner's: a reviewer set "
                 "it from the text without seeing any measurement. Squares of lawn join edge to edge, never only at corners, and "
                 "the lawn is at least 6 m wide across the direction of travel. It may narrow to 4 m for at most 4 m of travel "
                 "at each narrowing, and for at most a tenth of the way in all. Only squares known to be lawn count, and a path "
                 "breaks it. It may start where the paving at the steps ends, if the two touch. The limits are on the page's own "
                 "2 m squares, so they carry no further allowance. Ours: two narrowings less than 2 m apart are one, trees, walls "
                 "and buildings are not lawn, and at each end the lawn comes within the 15 m the register already takes as "
                 "arriving, with nothing but paving before it at the steps and nothing but lawn or the hut's own edge after it.",
        "known_before": "This row had been measured, and was unsettled, before the reviewer's rule: a lawn 4 m wide reaches within "
                        "2.3 m of the hut's front and one 6 m wide stops 30 m short. The reviewer had not seen that. How long the "
                        "narrow place is had not been measured.",
        "coverage": SUFFICIENT,
        "values": {"fall_to_hut": "Steps' foot above the ground at the hut's front",
                   "narrowest_lawn": "Lawn's width at its narrowest on the way",
                   "longest_narrowing": "Longest stretch of the way on lawn under 6 m wide",
                   "narrow_share": "Share of the way on lawn under 6 m wide", "forecourt": "Paving from the steps to the lawn",
                   "hut_yard": "From the end of the lawn to the hut's front",
                   "other_ground_at_ends": "Places between the lawn and the steps or the hut that are neither paving nor lawn",
                   "lawn_length": "Length of the way on lawn", "total_climb": "Climbing on the way, added up",
                   "biggest_climb": "Biggest single climb on it", "steepest": "Steepest 2 m of it"},
        "scope": "Every way over the lawn from the edge of the paving at the main doors' steps to the hut's front that is at least "
                 "4 m wide all along, taking the one with the shortest narrowings, with the page's ground every 2 m.",
        "limitations": "The pupils' own line is not told.",
    },
    SWIM_DEPTH_MEASUREMENT: {
        "row": "gof26-swimmable-depth-offshore-relative",
        "requirement_key": "2af4723cf361b7507f07cb8a3bdabcf9f5e64f98ff4dac501fd21cea39323fa1",
        "title": "Depth to swim in, out from the lake's bank",
        "conditions": [{"metric": "deepest_connected", "minimum_m": 3.0},
                       {"metric": "ways_out", "minimum": 1, "uncertainty": 1, "pass_only": True}],
        "uncertainty_m": 0.25,
        "units": {"ways_out": "places", "places_tried": "places"},
        "basis": "The ruling's 3 m, the owner's convention, in water connected to the bank that deepens from it. A way out counts "
                 "when it stays in the water, reaches 3 m, and never gets shallower by more than 0.1 m on the way, which covers "
                 "reading between the grid's points. 0.25 m is the register's tolerance for heights; one place either way "
                 "covers a stray point.",
        "known_before": "Old notes gave the lake's greatest depth as 12 m and 7.6 m reached a middle value of 80 m out, so a pass was "
                        "expected.",
        "coverage": SUFFICIENT,
        "values": {"deepest_connected": "Deepest water connected to the bank", "ways_out": "Shore places with such a way out",
                   "places_tried": "Shore places tried", "nearest_3_m": "Shortest swim out from a bank to 3 m of water"},
        "scope": "A straight way out of up to 120 m from every dry point of a 2 m grid beside the lake, square to the shore, with "
                 "the page's water depth every 0.5 m, and the whole connected lake in the detailed map.",
        "limitations": "How a swimmer reaches each place is not tested, nor whether the bottom can be seen.",
    },
    ANCHORAGE_MEASUREMENT: {
        "row": "gof15-ship-move-shallow-water",
        "requirement_key": "25e6ca0f610d4801c10f49f2903a555a7a79b524371057d1458bc96fbe4c911f",
        "title": "Water under and beside the ship at its mooring",
        "conditions": [{"metric": "least_clearance", "minimum_m": 0.5},
                       {"metric": "deepens_again", "maximum_m": 0.25, "uncertainty": 0.0},
                       {"metric": "distance_to_bank", "maximum_m": 30.0, "uncertainty": 0.5, "pass_only": True}],
        "uncertainty_m": 0.25,
        "basis": "The ruling: the whole hull floats, with a clearance declared first, and the water beside it gets shallower towards a "
                 "bank that can be reached; nothing is tied to the draught from above. The declared clearance is 0.5 m, about a "
                 "tenth of the hull's 5 m draught, as harbours allow in sheltered water. From the hull to the nearest bank "
                 "reachable on foot from the castle steps, the water may not deepen again by more than the register's 0.25 m "
                 "for heights. A bank farther than 30 m, the reach already used for the ship's plank, settles nothing.",
        "known_before": "The hull was known to lie within 10 m of dry ground; the depth under it had not been measured.",
        "coverage": SUFFICIENT,
        "values": {"least_clearance": "Least water between the hull and the lake bed", "draught": "Hull below the lake's surface",
                   "deepens_again": "Most the water deepens again on the way to the bank",
                   "distance_to_bank": "Hull at the waterline to the nearest bank reachable on foot",
                   "depth_beside_ship": "Depth beside the hull where that way starts"},
        "scope": "Every part of the modelled hull below the lake's surface at the ship's real position, every 0.5 m, against the "
                 "page's lake bed, and the straight way from its waterline to that bank.",
        "limitations": "The ship may be hidden by default; its place in the scene is measured all the same. Waves and the anchor are "
                       "not modelled.",
    },
    BED_MEASUREMENT: {
        "row": "redo2a-cabin-massive-bed-envelope",
        "requirement_key": "8c807534ac500788d9913a35771979f0852f2a75dbaa1b2f9f8c9c86c73c643b",
        "title": "A massive bed on the hut's floor",
        "conditions": [{"metric": "spare_along", "minimum_m": 0.0}, {"metric": "spare_across", "minimum_m": 0.0}],
        "uncertainty_m": 0.1,
        "units": {"floor_left": "m2"},
        "basis": "The ruling's bed, 3.35 by 2.13 m, White Hound's figure and the owner's convention. The usable floor is the outside "
                 "walls' plan less 0.5 m a side for the walls, as the register already takes it, less a clear way as wide as "
                 "the doors between the front and back doors, and on the side away from the stovepipe, where the stove would "
                 "stand. 0.1 m covers the walls' boards.",
        "known_before": "Old notes had already fitted this bed in the 9.67 by 5.40 m floor, though not clear of the way between the "
                        "doors, so a pass was expected.",
        "coverage": SUFFICIENT,
        "values": {"spare_along": "Room left past the bed's end", "spare_across": "Room left between the bed and the way through",
                   "floor_left": "Floor left over in the whole hut", "floor_length": "Inside length", "floor_depth": "Inside depth",
                   "door_width": "Width of the way between the doors"},
        "scope": "The modelled hut's outside walls and doors, with the bed laid along a side wall.",
        "limitations": "The hut's inside is not modelled: the walls' depth is assumed, and no other furniture is placed.",
    },
}

MEASUREMENTS.update(canon_part_policies.POLICIES)           # those that need the scene's parts by name
MEASUREMENTS.update(canon_open_policies.POLICIES)           # and those last judged failures or left unsettled
REASONS = {
    MISSING: "No current evidence for a required reviewer.",
    LEGACY: "Earlier judgments did not assess evidence coverage under this protocol.",
    STALE: "The evidence belongs to a different requirement, request or scene version.",
    NO_USABLE_STILLS: "No usable stills were available, so no model review was run.",
    TOO_FEW: "Fewer than three independent current samples from a reviewer.",
    INCOMPLETE: "The available observations do not cover the requirement or a decisive contradiction.",
    UNSTABLE: "A reviewer's repeated current judgments differ.",
    CONFLICT: "Current evidence supports conflicting outcomes.",
    ERROR: "An evaluation failed; this is not a scene failure.",
    SUFFICIENT: "Both image reviewers consistently report sufficient current evidence.",
    MEASURED: "A current, requirement-bound measurement settles the accepted condition.",
    PARTIAL_MEASUREMENT: "A measurement is available, but its coverage or uncertainty does not settle the requirement.",
}
LABELS = {PASS: "Supported pass", FAIL: "Supported failure", UNRESOLVED: "Unresolved"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def requirement_key(row):
    requirement = {k: row.get(k) for k in ("id", "assertion", "reading", "quote", "wh", "object", "waiver")}
    requirement["alternatives"] = [{k: a.get(k) for k in ("by", "reading", "followed", "basis")}
                                   for a in row.get("alternatives", [])]
    return digest(requirement)


def look_for(row):
    """What the image reviewers are told to look for: the first live check's expectation (or selection), else the
    assertion. A live check is one not superseded (all of them if every one is)."""
    live = [c for c in row["check"] if not c.get("superseded")] or row["check"]
    for c in live:
        for k in ("expect", "select"):
            if c.get(k):
                return c[k]
    return row["assertion"]


def instruction_key(row):
    """Binds image samples to the reviewers' instructions that the requirement key does not cover."""
    return digest({"look_for": look_for(row)})


def is_no_usable_stills(verdict):
    if verdict.get("evaluation") or verdict.get("files"):
        return False
    return verdict.get("code") == NO_USABLE_STILLS or (
        verdict.get("verdict") == "cannot-tell"
        and verdict.get("confidence") == 1.0
        and verdict.get("images") == []
        and verdict.get("reason") == NO_USABLE_STILLS_REASON
    )


def is_required_seat(seat, model):
    return seat in MODELS and MODELS[seat] == model


def has_required_model_error(errors, seat_models):
    return any(
        error.get("seat") is None
        or is_required_seat(error["seat"], seat_models.get(error["seat"]))
        for error in errors
    )


def validate_version(card):
    if card and card.get("version") not in (None, 1, 2, 3, VERSION):
        raise ValueError(f"unsupported scorecard version: {card.get('version')!r}")


def seat_state(row, verdict, page_hash, model):
    if not verdict:
        return {"reason": MISSING}
    evaluation = verdict.get("evaluation")
    if not evaluation:
        if verdict.get("source_page_hash") and verdict["source_page_hash"] != page_hash:
            return {"reason": STALE}
        if is_no_usable_stills(verdict):
            return {"reason": NO_USABLE_STILLS}
        return {"reason": LEGACY}
    if evaluation.get("version") != EVALUATION_VERSION:
        raise ValueError(f"{row['id']}: unsupported image evaluation version")
    if (evaluation.get("stale") or evaluation.get("requirement_key") != requirement_key(row)
            or evaluation.get("instruction_key") != instruction_key(row)
            or evaluation.get("page_hash") != page_hash or evaluation.get("model") != model
            or not evaluation.get("request_key")):
        return {"reason": STALE}
    samples = {}
    for sample in evaluation.get("samples", []):
        sid = sample.get("id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"{row['id']}: image sample has no identity")
        if sid in samples and samples[sid] != sample:
            raise ValueError(f"{row['id']}: conflicting duplicate sample {sid}")
        samples[sid] = sample
    result = {"samples": len(samples)}
    if len(samples) < MIN_SAMPLES:
        return dict(result, reason=TOO_FEW)
    answers = [s["verdict"] for s in samples.values()]
    for answer in answers:
        if answer.get("coverage") not in COVERAGE or answer.get("verdict") not in (
                "holds", "shows", "omits", "cannot-tell"):
            raise ValueError(f"{row['id']}: invalid image assessment")
        if any(o.get("image") not in answer.get("images", []) or not isinstance(o.get("detail"), str)
               or not o["detail"].strip() for o in answer.get("observations", [])):
            raise ValueError(f"{row['id']}: observation must describe a cited image")
        if (answer["coverage"] != SUFFICIENT or answer["verdict"] == "cannot-tell"
                or not answer.get("observations") or not answer.get("images")
                or (answer["verdict"] == "holds" and answer.get("missing"))):
            return dict(result, reason=INCOMPLETE)
    if len({a["verdict"] for a in answers}) != 1:
        return dict(result, reason=UNSTABLE)
    return dict(result, reason=SUFFICIENT, outcome=PASS if answers[0]["verdict"] == "holds" else FAIL)


def image_review_key(row, seats, page_hash):
    return digest({"requirement": requirement_key(row), "instructions": instruction_key(row), "page": page_hash,
                   "requests": {name: seats.get(name, {}).get("evaluation", {}).get("request_key") for name in MODELS}})


def assess_images(row, seats, page_hash, review=None):
    states = {name: seat_state(row, seats.get(name), page_hash, model) for name, model in MODELS.items()}
    reason = next((s["reason"] for s in states.values() if s["reason"] != SUFFICIENT), SUFFICIENT)
    outcome = UNRESOLVED
    if reason == SUFFICIENT:
        outcomes = {s["outcome"] for s in states.values()}
        if len(outcomes) == 1:
            outcome = outcomes.pop()
        else:
            reason = CONFLICT
    result = {"outcome": outcome, "route": "images", "reason": reason, "seats": states}
    if review is not None:
        if review.get("version") != 1 or not review.get("reason") or not review.get("by"):
            raise ValueError(f"{row['id']}: invalid image coverage review")
        current = review.get("evidence_key") == image_review_key(row, seats, page_hash)
        result["image_review_current"] = current
        if current:
            result.update(outcome=UNRESOLVED, reason=INCOMPLETE)
    return result


def measurement_key(row):
    checks = [{k: c.get(k) for k in ("kind", "anchor", "select", "sample", "expect", "from", "to", "tolerance")}
              for c in row.get("check", []) if c["kind"] != "still" and not c.get("superseded")]
    return digest({"requirement": requirement_key(row), "checks": checks})


def bound(condition):
    """A condition's bound and whether it is a minimum, in its value's own unit."""
    [(key, limit)] = [(k, condition[k]) for k in ("minimum_m", "maximum_m", "minimum", "maximum") if k in condition]
    return limit, key.startswith("minimum")


def margin(policy, condition, value):
    """How far a value lies on the passing side of a condition's bound, and that condition's uncertainty."""
    limit, is_minimum = bound(condition)
    return value - limit if is_minimum else limit - value, condition.get("uncertainty", policy["uncertainty_m"])


def condition_key(policy):
    """Binds everything in a policy that decides an outcome, so a bound cannot change unnoticed once it is fixed."""
    return digest({k: policy.get(k) for k in ("row", "requirement_key", "conditions", "uncertainty_m", "units", "coverage",
                                              "pass_only", "basis")})


def measurement_inputs(root):
    """Conservatively bind decoded geometry and its local Python procedures, without importing the renderer. Files are
    hashed with CRLF line endings read as LF, as Git stores this repository's text, so a Windows working copy whose
    files have CRLF endings fingerprints as the LF checkout that Pages builds."""
    root = Path(root)
    paths = [root / "build" / f"{name}.js" for name in ("data", "meshes")]
    paths += [root / "tools" / f"{name}.py" for name in ("canon_measurements", "canon_evidence", "canon_ground",
                                                     "canon_measure_village", "canon_measure_grounds", "canon_measure_forest",
                                                     "canon_measure_drive", "canon_part_policies", "canon_parts", "canon_sight",
                                                     "canon_measure_views", "canon_measure_parts", "canon_open_policies",
                                                     "canon_trees", "canon_measure_shore", "canon_measure_paths",
                                                     "canon_measure_outlook")]
    paths += [root / "requirements.lock.txt", root / "georef.json"]
    paths += sorted(p for p in (root / "src").glob("*.py") if not p.name.startswith("test_"))
    paths += sorted((root / "src").glob("*.json"))
    paths += sorted(p for p in (root / "src" / "vendor" / "meshoptimizer").glob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if p.is_file() else None for p in paths}


def measurement_state(row, record, page_hash, inputs):
    if record.get("procedure") in RETIRED_MEASUREMENTS:
        return {"outcome": UNRESOLVED, "reason": STALE}
    if record.get("version") != MEASUREMENT_VERSION or record.get("procedure") not in MEASUREMENTS:
        raise ValueError(f"{row['id']}: unsupported measurement procedure or version")
    policy = MEASUREMENTS[record["procedure"]]
    if (row["id"] != policy["row"] or record.get("row") != row["id"]
            or measurement_key(row) != policy["requirement_key"]
            or record.get("requirement_key") != policy["requirement_key"]
            or record.get("page_hash") != page_hash
            or not inputs or not all(inputs.values()) or record.get("inputs") != inputs):
        return {"outcome": UNRESOLVED, "reason": STALE}
    values = record.get("observed", {})
    if (record.get("units") != "m" or record.get("other_units", {}) != policy.get("units", {})
            or set(values) != set(policy["values"])
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values.values())):
        raise ValueError(f"{row['id']}: measurement needs finite values in its policy's units")
    margins = [margin(policy, c, values[c["metric"]]) for c in policy["conditions"]]
    outcome = UNRESOLVED
    if record.get("inconclusive"):
        pass
    elif any(m + u < 0 for m, u in margins):
        fails = any(m + u < 0 and not (policy.get("pass_only") or c.get("pass_only"))
                    for (m, u), c in zip(margins, policy["conditions"]))
        outcome = FAIL if fails else UNRESOLVED
    elif all(m - u >= 0 for m, u in margins) and policy["coverage"] == SUFFICIENT:
        outcome = PASS
    return {"outcome": outcome, "reason": MEASURED if outcome != UNRESOLVED else PARTIAL_MEASUREMENT}


def assess(row, seats, page_hash, measurement=None, inputs=None, image_review=None):
    images = assess_images(row, seats, page_hash, image_review)
    if measurement is None:
        return images
    measured = measurement_state(row, measurement, page_hash, inputs)
    result = dict(images, measurement=measured)
    if images["reason"] == CONFLICT:
        return dict(result, route="images + measurement")
    if images["outcome"] != UNRESOLVED:
        if measured["outcome"] == UNRESOLVED:
            return result
        if measured["outcome"] != images["outcome"]:
            return dict(result, outcome=UNRESOLVED, reason=CONFLICT, route="images + measurement")
        return dict(result, route="images + measurement")
    if measured["reason"] == STALE and any(s["reason"] in (INCOMPLETE, UNSTABLE, TOO_FEW, SUFFICIENT)
                                           for s in images["seats"].values()):
        return result           # current images stay the evidence shown; the stale measurement only needs rerunning
    return dict(result, outcome=measured["outcome"], reason=measured["reason"], route="measurement")
