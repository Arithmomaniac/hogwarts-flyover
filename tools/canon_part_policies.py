"""Pass conditions for the measurements that need the scene's parts by name (tools/canon_parts.py). Standard library only:
the Pages reader imports this through canon_evidence.

Where a number comes from is said each time. "The register's" is in the row's own accepted check. "Our convention" was set
from the statement's wording alone by a reviewer who had seen no measurement (29 December); none of these is the owner's
number, and none is the book's. A "ruled" condition is the owner's: he set it later that day by accepting what had been
measured, and it says what had been asked for first. Where a result falls between a convention and the loosest fair
reading, the procedure leaves the row unsettled instead of failing it."""

READ_BEFORE = (
    "The audits' older figures for this row were in the register and its checks were read while the condition was "
    "written; nothing was measured with this procedure."
)
TREES = (
    " A line through the round that holds a tree counts for neither side, and if only such lines are left the row "
    "stays unsettled."
)
NO_ROOMS = " Rooms are not modelled."


def policy(
    row,
    key,
    title,
    conditions,
    basis,
    values,
    scope,
    limitations,
    units=None,
    uncertainty=0.25,
    pass_only=False,
    known=READ_BEFORE,
):
    out = {
        "row": row,
        "requirement_key": key,
        "title": title,
        "conditions": conditions,
        "uncertainty_m": uncertainty,
        "basis": basis,
        "known_before": known,
        "coverage": "sufficient",
        "values": values,
        "scope": scope,
        "limitations": limitations,
    }
    if units:
        out["units"] = units
    if pass_only:
        out["pass_only"] = True
    return out


def least(metric, n, uncertainty=0):
    return {"metric": metric, "minimum": n, "uncertainty": uncertainty}


def most(metric, n, uncertainty=0):
    return {"metric": metric, "maximum": n, "uncertainty": uncertainty}


def ruled(condition, said, day=29):
    """A condition as the owner set it by accepting what had been measured, with the limit it was first measured against."""
    return dict(condition, accepted=f"The owner accepted this on {day} December 2026, after seeing the measurement. {said}")


def limit(procedure, metric, policies=None):
    """The limit a procedure's policy puts on one of its values."""
    [c] = [c for c in (policies or POLICIES)[procedure]["conditions"] if c["metric"] == metric]
    return next(c[k] for k in ("minimum", "maximum", "minimum_m", "maximum_m") if k in c)


def least_m(metric, n, **more):
    return {"metric": metric, "minimum_m": n, **more}


def most_m(metric, n, **more):
    return {"metric": metric, "maximum_m": n, **more}


POLICIES = {
    # ------------------------------------------------------------ the castle's windows and doors
    "hall-window-by-steps-v1": policy(
        "cos5-base-entrance-steps-ron",
        "df8da26503535e4c73c0ee2e4ad6f23d5d2de156e4ade62e0e6bbf5b8cfbb67b",
        "Lit window by the entrance steps, against the Great Hall",
        [least("windows", 1)],
        "The ruling of 29 December: the window opens on the Hall, and the lit window by the front steps, to the side "
        "of it, is not that window. The register's own limits: lit, its sill at most 1.5 m above the ground outside, "
        "at most 30 m on foot from the steps' foot, and its glass at most 2 m from the Hall's outline.",
        {
            "windows": "Lit windows that qualify",
            "shortest_walk": "Walk from the steps' foot to the best of them, or of those that come closest",
            "lowest_sill": "Its sill above the ground outside",
            "from_hall": "Its glass from the Hall's outline",
            "steps_window_from_hall": "The lit window by the front steps, from the Hall's outline",
            "hall_sill": "Lowest sill of the Hall's own windows above the ground outside",
        },
        "Every castle window that lights up brightly at dusk, and walks over open ground from the foot of the main steps.",
        "The owner ruled on 29 December 2026 that the lit window by the front steps is not this window. An earlier ruling had "
        "accepted it on a wrong distance from the Hall." + NO_ROOMS,
        {"windows": "windows"},
        known="The audits had found one such window, 8.2 m from the steps' foot with its sill 1 m up, and the Hall's "
        "own sills 9 m up."
        " The owner ruled on it on 29 December 2026, after seeing: no lit, low window near the steps lay within 2 m "
        "of the Hall, and the one by the steps lay 14.6 m to the side of it.",
    ),
    "hall-early-sun-v1": policy(
        "dh36-morning-light-enter-great",
        "1ffcc2c2dde59748717f2dcdd5eb01cf6e05a5da6aeb23e01fb386328a01e4b5",
        "Early sun through a Great Hall window onto faces in the Hall",
        [most("minutes_after_first_sun", 15, 2)],
        '2 May 1998, the day of the battle. "Soon after sunrise" is at most 15 minutes after the sun\'s first edge clears the '
        "hills, and faces are 1.4 to 1.8 m above the floor: our conventions. If the first such light comes between 15 "
        "and 60 "
        "minutes after, the row stays unsettled for the owner.",
        {
            "minutes_after_first_sun": "First light on a face in the Hall, after the sun's first edge clears the hills",
            "sun_height_then": "The sun's middle then",
            "sun_bearing_then": "Its bearing then",
            "sill_above_floor": "The window's sill above the floor",
        },
        "Every Great Hall window; faces every 2 m over the Hall's outline and at least 1 m in from it, on a floor "
        "level with the "
        "main doors' threshold; the ground to 30 km, the castle and the page's trees outside.",
        "The Hall's inside is taken as one open room with one level floor." + NO_ROOMS,
        {"minutes_after_first_sun": "minutes", "sun_height_then": "degrees", "sun_bearing_then": "degrees"},
        known="The audits had found that only the far east window shows the early sun, and that through each eye's "
        "nearest window "
        "it first shows late in the morning.",
    ),
    "dormitory-hut-door-v1": policy(
        "ootp29-dormitory-window-beside-nevilles",
        "e93d4ff506641fb17305ceed23474ffdd5f203c7db90fcdbd3f78d6aefd497df",
        "Hagrid's front door from a Gryffindor Tower window",
        [least("doorway_in_view", 50, 5)],
        "Half of the points spread over the doorway in clear view from one window: our convention for seeing someone "
        "at the door "
        "and going in.",
        {
            "doorway_in_view": "Most of the doorway in clear view from one window",
            "doorway_if_trees_allow": "The same, if every tree's round could be seen through",
            "windows_stopped": "Windows whose every line is stopped by the ground or a building",
        },
        "All of Gryffindor Tower's windows, nine places on each one's glass, and 15 points over the hut's front door.",
        "Which windows are the dormitories' is not modelled, so any of the tower's counts." + TREES,
        {"doorway_in_view": "%", "doorway_if_trees_allow": "%", "windows_stopped": "windows"},
        known="The audits had found that trees by the hut stop the lines the castle leaves open; the row does not hold.",
    ),
    "dormitory-forest-edge-v1": policy(
        "ootp29-early-morning-harry-looks",
        "2e7bdac1bcdc4680febfd56778669bf3ac571974322a4cdbd8bf385e416a7489",
        "The Forest's edge by the hut from a Gryffindor Tower window",
        [least("edge_in_view", 100 / 3, 5)],
        "The register's third of the points along the Forest's edge by the hut. \"By the hut\" is the edge within 20 "
        "m of its "
        "nearest point to the hut, our convention. At each point someone of Hagrid's height (3.5 m) stands a metre "
        "out from the "
        "trees, seen from the chest up.",
        {
            "edge_in_view": "Points along the edge where he is in clear view from one window",
            "edge_if_trees_allow": "The same, if every tree's round could be seen through",
            "edge_from_hut": "Nearest point of the edge to the hut",
        },
        "All of Gryffindor Tower's windows, and the Forest's edge every 2 m.",
        "The accepted reading lets glare or a turned head explain the sunlight, so the sun is not tested." + TREES,
        {"edge_in_view": "%", "edge_if_trees_allow": "%"},
    ),
    "dormitory-willow-v1": policy(
        "poa15-willow-visible-gryffindor-dormitory",
        "13da46f7423dd2cb974ac82a3c63776c56b268a1b0859ae323b9033ce5129c88",
        "The Whomping Willow from a Gryffindor Tower window",
        [least("crown_in_view", 50, 5)],
        "Half of the side of the crown that faces the window in clear view from one place: our convention for seeing "
        "the tree "
        "and not a twig of it.",
        {
            "crown_in_view": "Most of the Willow's near side in clear view from one window",
            "crown_if_trees_allow": "The same, if every other tree's round could be seen through",
        },
        "All of Gryffindor Tower's windows, and points over the Willow's modelled leaves and limbs.",
        "Which windows are the dormitories' is not modelled, so any of the tower's counts." + TREES,
        {"crown_in_view": "%", "crown_if_trees_allow": "%"},
    ),
    "dormitory-bed-sky-v1": policy(
        "redo2a-gryffindor-bed-sky-view",
        "026240c02c594ba91a9014211a9fe83eb3e049433e2f1a3720222703b2682387",
        "Sky from a bed in Gryffindor Tower's turrets",
        [least("sky_through_glass", 50, 5)],
        "The least favourable ordinary room, our convention: an eye 0.55 m above the floor, a sill 1.2 m above it, "
        "and the bed "
        "5.5 m from the window. Half of the window's glass must show clear sky, more than the words need; if only "
        "some of it "
        "does, the row stays unsettled.",
        {
            "sky_through_glass": "Most of one window's glass that shows clear sky from the bed",
            "windows": "Turret windows that show at least half",
        },
        "The windows of Gryffindor's three turrets, looking straight out, against the castle, the ground to 30 km and the "
        "page's trees.",
        "The bed, the floor and the room's depth are assumed." + NO_ROOMS,
        {"sky_through_glass": "%", "windows": "windows"},
    ),
    "office-sunset-v1": policy(
        "hbp25-high-office-also-admits",
        "cf6c461599ea2d11f390ee664427fd9742471e00fb5824e619c3dc3e1627898b",
        "The setting sun from the Head's high office",
        [most("sun_above_hills", 5, 0.3)],
        "Early June 1997, the register's date. The sun's middle is at most 5 degrees above the hills where it sets: our "
        "convention for a low sun.",
        {
            "sun_above_hills": "Lowest the sun is in clear view from the office, above the hills there",
            "windows": "Office windows that see it that low",
            "sun_bearing": "Its bearing then",
        },
        "The windows of the Head's tower's two highest storeys, and the sun every two minutes of the evening of 3 "
        "June, over the "
        "ground to 30 km.",
        "The two highest storeys stand for the office." + NO_ROOMS + TREES,
        {"sun_above_hills": "degrees", "windows": "windows", "sun_bearing": "degrees"},
    ),
    "office-sunrise-ridge-v1": policy(
        "ootp37-mountain-horizon-over-sun",
        "b979544ad0460d8982077222033f1b161fb2ecadfd50b950b2411b8be4f9db9c",
        "The sun's first edge over a ridge from the Head's high office",
        [most("sun_above_ridge", 0, 0.05), least_m("ridge_above_castle", 150.0, uncertainty=10.0)],
        "18 June 1996. Only the sun's edge shows, so its middle is not yet above the ridge. The ridge's 150 m above "
        "the castle's "
        "ground is the register's.",
        {
            "sun_above_ridge": "Lowest the sun's middle stands, against the ridge, with its edge in clear view from "
            "the office",
            "ridge_above_castle": "The ridge there above the castle's ground",
            "sun_bearing": "The sun's bearing then",
            "windows": "Office windows that see it",
        },
        "The windows of the Head's tower's two highest storeys, and the sun every minute of the morning, over the "
        "ground to 30 km.",
        "The accepted reading's upper office is the two highest storeys. The page's own sun keeps a September day."
        + TREES,
        {"sun_above_ridge": "degrees", "sun_bearing": "degrees", "windows": "windows"},
        known="The audits had a direct line to the June sunrise from the storey below the top, and none from the top one.",
    ),
    "window-flyer-v1": policy(
        "dh30-classroom-window-figure-flying",
        "fa18620af5a98ff24393360744a0a371de20c6945583e9f80e91aee6b657fe46",
        "Someone flying to the boundary wall from an upper window",
        [least("windows", 1)],
        "The register's flyer: 40 m above the ground at 65, 80 and 95% of the way from the castle to the boundary "
        "wall, all three "
        "in clear view from one window. An upper window's sill is at least 5 m above the ground outside: our convention.",
        {
            "windows": "Upper windows that see all three",
            "windows_tried": "Upper windows tried",
            "bearings": "Bearings they see them on",
        },
        "Upper castle windows facing the way he flies, to the boundary wall on every bearing where it stands.",
        "No room is known for a classroom; any upper window may be one." + NO_ROOMS,
        {"windows": "windows", "windows_tried": "windows", "bearings": "bearings"},
        pass_only=True,
    ),
    "window-tree-below-v1": policy(
        "gof31-upper-castle-window-look",
        "87b6ab7089f5870b846f0bef5031ae88a04b49f696978bcb15bfdb282b2eaba3",
        "Down from an upper window to a tree",
        [least("windows", 1)],
        "The register's trees, 15 to 200 m from the castle, with someone 1.75 m tall standing beside one. The line "
        "runs down to the "
        "tree's crown, to the ground beside it and to them from the chest up, all in clear view from one window. An "
        "upper window's sill is at least 5 m above the ground outside: our convention.",
        {
            "windows": "Upper windows that look down on such a tree",
            "windows_tried": "Upper windows tried",
            "steepest": "Steepest look down to one",
        },
        "Upper castle windows, and the trees the page stands about the castle.",
        NO_ROOMS.strip() + TREES,
        {"windows": "windows", "windows_tried": "windows", "steepest": "degrees"},
        pass_only=True,
        known="A first run had been seen when the rule was tightened: 15 windows saw a tree and the ground beside it.",
    ),
    "corridor-pitch-lake-v1": policy(
        "ootp38-succession-corridor-windows-gives",
        "c8d74bfaa5dafeb67060a65954d050a843b32a0d9a8a299a76897bf0129f86da",
        "Sky over the pitch and over the lake from one row of windows",
        [least("windows_in_row", 2)],
        "Two or more windows in a row on one wall and storey, one showing the Quidditch pitch and the sky over it and "
        "one, or the "
        "same one, the lake and the sky over it: our convention. The pitch is the air 15 m above its middle and the "
        "lake its water, "
        "the register's places. Sky is a clear line a degree above the ground's skyline on that bearing.",
        {"windows_in_row": "Windows in the longest such row", "rows": "Rows that show both", "rows_tried": "Rows tried"},
        "Rows of upper castle windows at most 6 m apart, facing both.",
        NO_ROOMS.strip() + TREES,
        {"windows_in_row": "windows", "rows": "rows", "rows_tried": "rows"},
        pass_only=True,
        known="A first run had been seen when the rule was tightened: 22 rows showed sky on both bearings.",
    ),
    "window-lake-south-v1": policy(
        "poa6-lake-water-seen-southerly",
        "5b77cda97264bbe1fa40c6e4eb66e6470f92a1a813830a9334ee951699179223",
        "Lake water to the south from a castle window",
        [least("windows", 1)],
        "The register's south: within 30 degrees of it.",
        {
            "windows": "Windows with lake water in clear view to the south",
            "windows_tried": "Windows tried",
            "nearest_water": "Nearest such water",
        },
        "Castle windows facing within 75 degrees of south, and the lake's surface within 1.2 km.",
        NO_ROOMS.strip() + TREES,
        {"windows": "windows", "windows_tried": "windows"},
        pass_only=True,
    ),
    "window-pitch-player-v1": policy(
        "ps11-someone-pitch-seen-castles",
        "5bd3c61fd2a601d1f3eac7118c4d98ac33110f42a7722f5ae1ecea9187268f47",
        "Someone on the pitch from an upper castle window",
        [least("windows", 1)],
        "The register's places: the pitch's middle and 55 m either way along it. The head, shoulders and chest of "
        "someone 1.75 m "
        "tall are in clear view, and an upper window's sill is at least 5 m above the ground outside: our conventions.",
        {
            "windows": "Upper windows that see someone there",
            "windows_tried": "Upper windows tried",
            "distance": "Shortest distance to them",
        },
        "Upper castle windows facing the pitch.",
        "How small they look is not judged." + NO_ROOMS + TREES,
        {"windows": "windows", "windows_tried": "windows"},
        pass_only=True,
    ),
    "window-climb-out-v1": policy(
        "redo2a-upper-window-climb-out",
        "eb405896e58ad07b7d816b8fd49365a1d42f286b3d4c297849fdef1c7b6725b9",
        "Out of an upper window onto a waiting hippogriff",
        [least("windows", 1)],
        "A clear opening at least 0.6 m wide and 0.9 m high, as emergency-escape windows have, and open air outside "
        "it 6 m wide, "
        "3 m high and 3 m deep: our conventions.",
        {
            "windows": "Windows with both",
            "width": "Width of the best",
            "height": "Its height",
            "sill": "Its sill above the ground outside",
            "windows_tried": "Windows tried",
        },
        "The windows by the plan's label for Flitwick's office with sills at least 5 m above the ground outside.",
        "The glass is taken as opening. The hippogriff is a block of air." + NO_ROOMS,
        {"windows": "windows", "windows_tried": "windows"},
        uncertainty=0.05,
    ),
    "giant-upper-floor-v1": policy(
        "redo2b-giant-upper-floor-attack",
        "dcdbf7b992cf0748d409be4bf6d7b867b79f1ea6fe2bc70b81e3a3245710206b",
        "A 6.1 m giant's reach against the castle's upper windows",
        [most_m("sill_above_his_ground", 7.1)],
        "He reaches 7.1 m up, a fifth above his height less what a metre's gap from the wall costs, standing on open "
        "ground that "
        "is level to half a metre: our convention.",
        {
            "sill_above_his_ground": "Lowest upper window's sill above ground where he can stand under it",
            "windows": "Upper windows he can reach",
        },
        "Every castle window with its sill at least 5 m above the ground outside.",
        "Weapons and jumps are left out." + NO_ROOMS,
        {"windows": "windows"},
    ),
    "owlery-top-room-v1": policy(
        "gof15-owlery-high-west-tower",
        "72e88e84e2821435aca45622b0f3535ac65c46b1e20a119e82682241fb3e3b33",
        "The room under the West Tower's roof",
        [most_m("roof_above_windows", 4.0), least("windows_lower", 75)],
        "Topmost: less than one 4 m storey between its windows' heads and the roof. High: its sills are above those "
        "of three "
        "quarters of the castle's windows, our convention; between half and three quarters the row stays unsettled.",
        {
            "roof_above_windows": "West Tower's roof above its highest windows' heads",
            "windows_lower": "Castle windows with lower sills",
            "sill_above_ground": "Its sills above the ground at the tower's foot",
            "windows": "Its windows",
        },
        "The highest storey of the plan's West Tower, against every castle window.",
        "That the room is the Owlery is the plan's label; nothing in it is modelled.",
        {"windows_lower": "%", "windows": "windows"},
    ),
    "hospital-wing-rise-v1": policy(
        "new-hospital-wing-rise",
        "dc7dda8d53845588f4d9537c68d5090f487fd90978ff8c113f600d4c33067d64",
        "The hospital wing's walls above the main doors' threshold",
        [least_m("walls_above_threshold", 8.0), least("upper_windows", 1)],
        "The register's 8 m, two storeys, so that an upper ward fits; and a window there, a storey or more above the "
        "threshold.",
        {
            "walls_above_threshold": "The wing's walls above the threshold, nearly all round (the lowest tenth left out)",
            "upper_windows": "Its windows with sills at least 4 m above the threshold",
        },
        "The range that holds the plan's label for the hospital wing.",
        "The ward itself is not modelled.",
        {"upper_windows": "windows"},
    ),
    "great-hall-right-v1": policy(
        "redo2c2-great-hall-right-of-entry",
        "d897066681c652345d5058005e454973622ab5e5d7a8731212a6800144e22e44",
        "The Great Hall's side of the way in",
        [least("hall_on_right", 50, 5), most_m("gap_to_entrance", 2.0)],
        "More than half of the Hall's plan lies to the right of the line straight in through the main doors: our "
        "convention. The "
        "register asks that it adjoin; 2 m allows for the walls between.",
        {
            "hall_on_right": "The Hall's plan to the right of the way in",
            "gap_to_entrance": "From the entrance's block to the Hall",
        },
        "The outlines of the Great Hall and of the block with the main doors.",
        "The doorway between them is not modelled.",
        {"hall_on_right": "%"},
    ),
    "main-doors-evening-sun-v1": policy(
        "new-entrance-admits-evening-sun",
        "b0b5ceb1838d1d8ca9c9061137b419e49d15508cca9947ef18b00e71ab837251",
        "Low evening sun through the castle's doorway",
        [least("minutes", 1)],
        "Early June, the register's date. The sun is low, its middle at most 5 degrees above the hills where it sets, "
        "and shines "
        "clear through the doorway onto the floor 1 to 3 m inside for at least a minute: our conventions.",
        {
            "minutes": "Minutes of low sun through the doorway",
            "sun_bearing": "Its bearing in the middle of them",
            "doors_face": "The way the doors face",
        },
        "The main doors standing open, the sun every minute of the evening of 3 June, the castle, the ground to 30 km "
        "and the trees.",
        "The hall's floor is taken as level with the threshold." + NO_ROOMS + TREES,
        {"minutes": "minutes", "sun_bearing": "degrees", "doors_face": "degrees"},
        known="A first run had been seen when the rule was tightened: the sun shone on the doors' face for 31 minutes.",
    ),
    # ------------------------------------------------------------ the Astronomy Tower
    "astronomy-hut-doorway-v1": policy(
        "ootp31-astronomy-examination-pupils-see",
        "c631534de8e0f1bacab55efd27a90ce0109cf01ee2f4e49cae68658c09f4ad3d",
        "Hagrid's doorway from the Astronomy Tower's top",
        [least("doorway_in_view", 50, 5), least("ground_in_view", 50, 5)],
        "From one place at the parapet, half of the points over the doorway and half of those on the ground 1.5 to 3 "
        "m before it: "
        "our convention.",
        {
            "doorway_in_view": "The doorway in clear view from the best place",
            "ground_in_view": "The ground before it, from the same place",
            "doorway_if_trees_allow": "The doorway, if every tree's round could be seen through",
        },
        "Eyes 1.6 m above the tower's roof every 5 degrees round its parapet.",
        "Darkness and the door's light are not tested." + TREES,
        {"doorway_in_view": "%", "ground_in_view": "%", "doorway_if_trees_allow": "%"},
    ),
    "astronomy-halfway-figure-v1": policy(
        "ootp31-castle-including-astronomy-tower",
        "e235cba31264505f45780e21ed3c8d6a1bf7a0b89747edd640e0de28f4c350b2",
        "Someone halfway from the hut to the castle",
        [least("places_on_tower", 1), least("castle_windows", 1)],
        "Halfway in plan between the hut's door and the main doors, the register's place. The head, shoulders and chest of "
        "someone 1.75 m tall are in clear view: our convention.",
        {
            "places_on_tower": "Places at the Astronomy Tower's parapet that see them",
            "castle_windows": "Upper castle windows that see them",
            "distance": "Distance from the tower",
        },
        "72 places round the parapet, and upper castle windows facing that way.",
        "Light is not tested." + NO_ROOMS + TREES,
        {"places_on_tower": "places", "castle_windows": "windows"},
    ),
    "astronomy-doors-below-v1": policy(
        "ootp31-entrance-lawn-observed-astronomy",
        "930c99c26a2edaea2b9f4272673392bdd2652a59090910b273301531eb285cfe",
        "The main doors under the Astronomy Tower's parapet",
        [most("sill_off_vertical", 15, 1), least("steps_and_lawn", 100), least("doors_in_view", 10, 2)],
        "The register's 15 degrees from the vertical, with the steps and the lawn all in view. The ruling of 29 "
        "December: the doors themselves must show, and the threshold is not enough. A tenth of their leaves is a "
        "blind reviewer's figure for that. The eye leans at most 0.3 m out beyond the parapet, 0.3 m above its "
        "openings, and the lawn just beyond runs 3 m from the steps' foot: our conventions.",
        {
            "sill_off_vertical": "The doors' sill off the vertical, from the best place",
            "steps_and_lawn": "The steps and lawn in clear view from it",
            "doors_in_view": "The doors' leaves in clear view from it",
            "threshold_in_view": "The threshold's outer edge in clear view from it",
            "drop": "The eye above the sill",
        },
        "Eyes every 5 degrees round the parapet; 45 points over the doors' leaves, three on the threshold's edge, one "
        "on each step "
        "and nine on the ground beyond.",
        "The owner ruled on 29 December 2026 that the doors themselves must show; the tenth of them is a reviewer's figure. "
        "Whether someone could safely lean so far is not tested." + TREES,
        {"sill_off_vertical": "degrees", "steps_and_lawn": "%", "doors_in_view": "%", "threshold_in_view": "%"},
        known="A first run had been seen when the rule was corrected: the steps and lawn were in view and three "
        "points by the leaves' foot were not."
        " The owner ruled on it on 29 December 2026, after seeing: the steps, the lawn and the threshold's edge were "
        "all in view, and none of the doors' leaves.",
    ),
    "astronomy-grass-v1": policy(
        "hbp29-person-reach-ground-below",
        "4682d0679c34458839a4bee8ea87c15494fd07091b2d864d98e78eae505fe621",
        "Grass under the Astronomy Tower from the hut's side",
        [most_m("walk_from_steps", 50.0, uncertainty=2.0), least("places_on_way", 1)],
        "The register's walk of at most 50 m from the steps to grass within 8 m of the tower's middle, that grass "
        "being in clear "
        "view from somewhere on the way from the hut.",
        {
            "walk_from_steps": "Walk from the steps' foot to that grass",
            "grass_from_tower": "The grass from the tower's middle",
            "places_on_way": "Places on the hut's way up that see it",
        },
        "Walks over open ground, and eyes 1.6 m up every 5 m of the walk from the hut to the steps.",
        "People and objects are left out." + TREES,
        {"places_on_way": "places"},
    ),
    "astronomy-foot-v1": policy(
        "new-castle-grounded-towers",
        "7c124225f2a555a0118ddbc9753998b8099d7c6ed171b9d87b3431d2b7b885b4",
        "The Astronomy Tower's foot on the grass",
        [
            most_m("foot_above_ground", 0.0),
            ruled(most_m("grass_from_foot", 2.35, uncertainty=0.0), "Our first limit was 2 m."),
        ],
        "The tower's stone meets the ground, and grass comes to its foot. The ruling of 29 December accepts the foot "
        "as measured: the grass 2.3 m from the stem, beyond a wall of the entrance block. The limit is that figure "
        "to its last digit. Our first limit was 2 m, give or take 1 m for the page's squares of ground, and a wall "
        "between left the row open.",
        {
            "foot_above_ground": "The tower's lowest stone above the ground at its foot",
            "grass_from_foot": "Nearest grass outside the walls to its stem",
        },
        "The tower's own stone, the castle's walls and the page's ground.",
        "What the tower's foot is like inside those walls is not modelled.",
        known="A first run had been seen when the uncertainty was corrected: the nearest grass outside the walls lay "
        "about 2.3 m from the stem."
        " The owner ruled on it on 29 December 2026, after seeing: the grass lay 2.3 m from the stem, with the "
        "entrance block's wall between.",
    ),
    # ------------------------------------------------------------ the hut, the gates and the Willow
    "hut-castle-steps-v1": policy(
        "poa16-castle-steps-visible-hagrids",
        "4f94d741ef2c71b494f844d4fae3b8b224309903080c1ff6c4b8c5ee61fdc2cc",
        "People on the castle's steps from Hagrid's hut",
        [least("heads_in_view", 50, 5)],
        "The register's heads, 1.7 m above each step, from the front door or a front window. Half of them from one "
        "eye: our "
        "convention.",
        {
            "heads_in_view": "Heads in clear view from the best eye",
            "heads_if_trees_allow": "The same, if every tree's round could be seen through",
            "distance": "From the hut to the steps",
        },
        "An eye 1.6 m up in the hut's front doorway and nine places on each window of its front, to three places on "
        "each step.",
        NO_ROOMS.strip() + TREES,
        {"heads_in_view": "%", "heads_if_trees_allow": "%"},
    ),
    "gates-hut-windows-v1": policy(
        "ootp11-look-towards-hagrids-windows",
        "2eb1d414302994f60773f794ba9408eb7431372e3b5fcc6cf3e640d15948b5f3",
        "Hagrid's windows from the gates",
        [least("eyes", 1)],
        "The register's: a clear line to a window from part of the way through the gates.",
        {
            "eyes": "Places by the gates with a clear line to a window",
            "eyes_tried": "Places tried",
            "eyes_if_trees_allow": "The same, if every tree's round could be seen through",
        },
        "Eyes 1.6 m up on a 5 m grid within 10 m of the gates' middle, to nine places on each of the hut's windows; "
        "the iron "
        "gates themselves are looked through.",
        TREES.strip(),
        {"eyes": "places", "eyes_tried": "places", "eyes_if_trees_allow": "places"},
    ),
    "gates-castle-foot-v1": policy(
        "hbp8-gates-lantern-bobbing-castles",
        "7e1ba3248fc66410a538628d009433ff1ae54a18471a3b9ab6acff5381cd98a8",
        "A lantern at the castle's foot from the gates",
        [least("lanterns", 1)],
        "The register's: a lantern a metre above the ground about the steps' foot in clear view from the road "
        "outside the gates.",
        {
            "lanterns": "Lantern places in clear view",
            "lanterns_tried": "Lantern places tried",
            "distance": "From the gates to the nearest of them",
        },
        "An eye 1.6 m above the road 5 m outside the gates, to lanterns every 2 m of open ground within 10 m of the "
        "steps' foot; "
        "the iron gates are looked through.",
        "Its light is not tested." + TREES,
        {"lanterns": "places", "lanterns_tried": "places"},
    ),
    "hut-back-spot-v1": policy(
        "poa21-spot-ten-feet-forest",
        "cb08c3149c5ba29b47bbd94f04e1edae587fd9e90f2df1148d61e5d83bb036ee",
        "A place ten feet from the Forest from Hagrid's back door",
        [least("places", 1)],
        "Ten feet is 3.05 m from the nearest tree's trunk. The head, shoulders and chest of someone 1.75 m tall are "
        "in clear view "
        "from the back doorway: our convention.",
        {
            "places": "Such places in clear view",
            "places_tried": "Such places tried",
            "distance": "The nearest in view from the door",
        },
        "Open ground within 60 m behind the hut that lies 3.05 m, within 0.25 m, from the Forest's nearest trunk.",
        TREES.strip(),
        {"places": "places", "places_tried": "places"},
    ),
    "front-steps-birds-v1": policy(
        "ootp30-front-doors-top-steps",
        "580577a5253d40e81db4479681ceb7fc1fca621ee6f611fc89d5199134354917",
        "Air over the trees by Grawp's clearing from the main doors",
        [least("places_in_view", 100)],
        "The register's five places, 30 m above the treetops about the clearing, all in clear view from the top step. The "
        "accepted reading asks only whether the sight is possible.",
        {
            "places_in_view": "Places in clear view",
            "places_if_trees_allow": "The same, if every tree's round could be seen through",
            "distance": "From the doors to the clearing",
        },
        "An eye 1.6 m above the landing; the clearing's middle and four places round it, over treetops 21 m up.",
        "Whether birds could be made out so far away is not judged." + TREES,
        {"places_in_view": "%", "places_if_trees_allow": "%"},
        known="A first run had been seen when the uncertainty was corrected: all five places were in view.",
    ),
    "willow-gap-v1": policy(
        "poa17-human-sized-opening-base",
        "6fdc5cb0144697af6b2f4752196525e5dd1b438bdc0af7ad88cf1e9dd90ed3a8",
        "The gap at the Willow's roots",
        [least_m("open_width", 0.6), most_m("open_width", 2.2)],
        "The register's: open for at least 0.6 m, and closed within 1.1 m either side of the middle.",
        {"open_width": "Width open at 0.3 m above the ground", "open_height": "Height open at its middle"},
        "Lines 0.3 m above the ground from 4 m out, past the Willow's modelled trunk and roots to the hole.",
        "The passage beyond is not modelled.",
        uncertainty=0.05,
    ),
    "harbour-headroom-v1": policy(
        "ps6-reason-boat-passengers-duck",
        "4579be0d6f7f6752cd5f4ab063fc0b350dec83eeafd94295b2a923e752ded4ea",
        "Headroom where the boats enter the cliff",
        [most_m("ivy_above_water", 1.3), most_m("vault_above_water", 2.3), least_m("vault_above_water", 0.9)],
        "The register's: ivy down to at most 1.3 m above the water, below a seated head, under rock at most 2.3 m up "
        "that a bent "
        "head at 0.9 m still clears. The ivy's limit holds for the highest place along its ragged edge over the "
        "middle 2 m, so that "
        "no one could pass upright: our convention.",
        {
            "ivy_above_water": "The highest place along the ivy's lower edge, above the water",
            "vault_above_water": "The rock's lowest underside there",
            "opening_width": "The opening's width at the water",
        },
        "The ivy's edge every 0.25 m across the middle 2 m of the opening, and the rock over it 1 to 5 m in.",
        "The boats are not modelled.",
        uncertainty=0.01,
        known="A first run had been seen when the rule was corrected: the ivy's edge was at most 1.26 m up and the "
        "rock 1.87 m.",
    ),
    # ------------------------------------------------------------ the village
    "shack-castle-view-v1": policy(
        "dh32-single-clear-window-castle",
        "e6ee945ad3dcf372d73d1f9d74d7e16206a827f2247dc00356b27faea40bf37c",
        "The castle from the Shrieking Shack's one clear window",
        [
            least("clear_windows", 1),
            most("clear_windows", 1),
            least("boarded_openings", 1),
            least("castle_in_view", 100 / 3, 5),
        ],
        "One window and no more has glass, and the register's third of the places over the upper castle is in clear "
        "view from it. The "
        "third is taken of the places the castle would show from there with nothing else in the way, since it always "
        "hides its own "
        "far side: our convention.",
        {
            "clear_windows": "Windows with glass",
            "boarded_openings": "Openings boarded up",
            "castle_in_view": "The upper castle in clear view",
            "castle_if_trees_allow": "The same, if every tree's round could be seen through",
        },
        "Nine places on the window's glass, and the castle's highest stone in every 10 m square, where it stands 15 m "
        "or more above "
        "the platform.",
        "Only the castle's place is tested, not its lights." + TREES,
        {"clear_windows": "windows", "boarded_openings": "openings", "castle_in_view": "%", "castle_if_trees_allow": "%"},
        known="A first run had been seen when the rule was corrected: 17% of the castle's places were in clear view, "
        "its own far side counted against it.",
    ),
    "rosmerta-outlook-v1": policy(
        "hbp27-rosmerta-see-high-street",
        "c8d6ef1d1d7bf2ede5f05a36da97ee1fbfa01c400c9fc56c607960c422bc62bc",
        "The street from above the Three Broomsticks",
        [
            least_m("street_in_view", 10.0, uncertainty=1.0),
            least_m("walk_to_side_street", 40.0, uncertainty=2.0),
            most_m("walk_to_side_street", 120.0, uncertainty=2.0),
        ],
        "The register's 40 to 120 m to the Hog's Head's side street, about a minute. From an upper window in the "
        "inn's front, "
        "people are in clear view along at least 10 m of the street without a break, up to the inn: our convention.",
        {
            "street_in_view": "Street in view without a break, one way from the inn",
            "walk_to_side_street": "Along the street to the side street's corner",
            "upper_windows": "Upper windows in the inn's front",
        },
        "Someone 1.75 m tall every metre along the High Street's middle, seen from the chest up.",
        "Which window is her bedroom's is not modelled.",
        {"upper_windows": "windows"},
    ),
    "hogs-head-morning-sun-v1": policy(
        "new-hogshead-morning-sun-entry",
        "cfd3964377848dbdc408c7e504bb60a260be3ca1c1b36259e017008c9e25c136",
        "Morning sun through the Hog's Head's open door",
        [least("minutes", 1)],
        "5 October 1995, the register's early October; from sunrise to noon by the clock. At least a minute, our "
        "convention, so "
        "that a grazing line does not count.",
        {
            "minutes": "Minutes of direct sun through the doorway",
            "first": "The first of them, by the clock (hours)",
            "door_faces": "The way the door faces",
        },
        "The front door standing open; lines from the middle of its threshold and of the doorway to the sun, past the "
        "village, "
        "the ground to 30 km and the trees.",
        "The bar is not modelled." + TREES,
        {"minutes": "minutes", "first": "hours", "door_faces": "degrees"},
    ),
    "hogs-head-upstairs-v1": policy(
        "ootp37-hogs-head-inn-least",
        "481cce3d8e797878ce0f6b9709189e06ea6fb587b93acefc97eced5de95445f7",
        "The Hog's Head's upper windows and the side its door is on",
        [least("upper_windows", 1), least_m("door_to_the_left", 0.5, uncertainty=0.25)],
        "A room over the bar shows as a window a storey up. The door is on the walker's left if it stands to the left "
        "of the line "
        "the lane is walked on.",
        {
            "upper_windows": "Windows a storey or more up",
            "door_to_the_left": "The front door left of the walker's line",
            "lane": "Length of the lane from the High Street",
        },
        "The way from the High Street down the lane to the inn, over its last 20 m.",
        NO_ROOMS.strip(),
        {"upper_windows": "windows"},
    ),
    "hogs-head-side-door-v1": policy(
        "redo2a-hogshead-side-street-entry",
        "e47dd10a9bb0e0b589328c9c6596cbabd1671bedaed7e7fbc99d4be47ac7750d",
        "Into the Hog's Head from its side street",
        [
            least_m("door_width", 0.75),
            least_m("door_height", 2.0),
            most_m("highest_step", 0.22),
            most_m("off_the_street", 15.0, uncertainty=2.0),
        ],
        "A door at least 0.75 m wide and 2 m high, with no step above 0.22 m on the way in: our conventions, from "
        "ordinary doors and "
        "stairs. The way keeps to the mapped streets but for at most 15 m, as this page's other street routes must.",
        {
            "door_width": "The front door's width",
            "door_height": "Its height",
            "highest_step": "Highest step on the way in",
            "off_the_street": "Longest stretch of the way off the mapped streets",
        },
        "The walk off the High Street up to the inn's front door, and what is trodden on over its last 3 m.",
        "The door is taken as opening.",
        uncertainty=0.01,
        known="Listing the parts had shown the inn's doors to be about 0.9 to 1 m wide and 2 m high.",
    ),
    "dervish-poster-window-v1": policy(
        "redo2a-dervish-poster-window",
        "442c707a3b3733d21049e7793917f2d3f5fa82596ff4816b5ed3c357fbe353d7",
        "Room for a large poster in Dervish and Banges' window",
        [least("windows", 1)],
        "A large poster is A2, 420 by 594 mm, either way up: our convention. It must fit on glass with nothing in "
        "front of it.",
        {
            "windows": "Windows a poster fits",
            "clear_width": "Clear glass in the best, across",
            "clear_height": "...and up",
        },
        "The shop's windows, tested every 2 cm.",
        "What stands behind the glass is not modelled.",
        {"windows": "windows"},
        uncertainty=0.02,
        known="Listing the parts had shown the shop's ground-floor windows to be about 2.3 by 2 m.",
    ),
    "dervish-mountain-way-v1": policy(
        "gof27-way-village-centre-mountain",
        "6b44f4a08f3e29e15f4902b6b505ac2b7377c3cb93d1c355af99fa6b829ebd0b",
        "Past Dervish and Banges on the way out to the mountain",
        [
            most_m("from_front", 10.0, uncertainty=1.0),
            least_m("way_before", 5.0, uncertainty=1.0),
            least_m("way_after", 5.0, uncertainty=1.0),
        ],
        "The way runs within 10 m of the shop's front and goes on past it: our convention. The mountain lane is taken "
        "as the road "
        "that leaves the village nearest the bearing of the cave on the mountain, since the scene does not name it.",
        {
            "from_front": "The way from the shop's front",
            "way_before": "The way before it",
            "way_after": "The way after it",
            "leaves_off_bearing": "The road out, off the cave's bearing from the inn",
        },
        "The street way from the Three Broomsticks, the village's middle, to where that road is 250 m from the High "
        "Street.",
        "The scene does not say which road is the mountain lane.",
        {"leaves_off_bearing": "degrees"},
    ),
    # ------------------------------------------------------------ the station and the ways in
    "station-exits-v1": policy(
        "new-station-separated-exits",
        "2e91039b741e01bbf2b7022b2c0b6e6bdf2da38b3a43fd67eb774030fb03f0bc",
        "The station's two ways out",
        [
            most("lake_way_from_end", 25, 2),
            most_m("lake_way_short", 5.0, uncertainty=2.0),
            ruled(
                most_m("beyond_path", 88.0, uncertainty=0.0, pass_only=True),
                "A blind reviewer had left a walk round a barrier for him to judge.",
            ),
            least("platform_doors", 1),
            most_m("road_way_short", 5.0, uncertainty=2.0),
        ],
        "The first-years' way starts within the last quarter of the platform, and by its path and then over open "
        "ground comes to the lake's bank: our conventions. The ruling of 29 December accepts the 88 m walk round the "
        "hedge that shuts the path's end off from the water; a longer one would leave the row open. The others can "
        "go through the building to a door on the carriage road, from which a way over open ground reaches the road "
        "to the gates. No separation is asked, as the register says.",
        {
            "lake_way_from_end": "Where the lake way leaves the platform, from its end",
            "lake_way_short": "How far short of the bank the way stops",
            "path_end_from_water": "The path's own end from the water",
            "beyond_path": "Open ground to walk from there to the bank",
            "platform_doors": "The building's doors onto the platform",
            "road_way_short": "How far short of the road the way from its road door stops",
            "road_way": "That way's length",
            "exits_apart": "The two ways' starts apart",
        },
        "The platform, the build's own first-years' path, the station's doors and the mapped roads.",
        "The building's inside is not modelled.",
        {"lake_way_from_end": "%", "platform_doors": "doors"},
        known="A first run had been seen when the rule was corrected: the path's own end lay 32 m from the water."
        " The owner ruled on it on 29 December 2026, after seeing: the path's end lay 32 m from the water behind a "
        "hedge, and the walk round was 88 m.",
    ),
    "front-coach-v1": policy(
        "redo-train-front-prefects-carriage",
        "7907651a09cc26a624c92cc77538a81a7ab8c925fc9cdb544de52cf5a8664f4e",
        "A passenger coach at the locomotive's end of the train",
        [least("coaches", 2), most("front_coach_from_end", 50, 2)],
        "One passenger coach's middle lies in the half of the standing carriages nearer the locomotive. The register "
        "asks for its "
        "place only, with no label.",
        {
            "coaches": "Passenger coaches",
            "front_coach_from_end": "The front coach's middle, from the locomotive's end of the carriages",
            "vans_ahead": "Guards' vans between it and the locomotive",
        },
        "The nine coaches and two vans, in order along the track.",
        "Which carriage is the prefects' is not marked; the locomotive stands detached.",
        {"coaches": "coaches", "front_coach_from_end": "%", "vans_ahead": "vans"},
    ),
    "grounds-entrances-v1": policy(
        "redo2c2-grounds-access-entrances",
        "a0884cc1a232cc1ff0822fef36961df301cfed50ab6c6ece5ea8cccd9d1d4557",
        "Ways into the school grounds",
        [
            least("entrances", 2),
            ruled(
                most_m("beyond_path", 88.0, uncertainty=0.0, pass_only=True),
                "A blind reviewer had left a walk round a barrier for him to judge.",
            ),
        ],
        "'Entrances' is more than one. Each must be a separate crossing into the grounds that an arrival can follow "
        "without a break, by path and then over open ground, and by water: our convention. The ruling of 29 December "
        "accepts the 88 m walk round the hedge that shuts the first-years' path off from the water; a longer one "
        "would leave the row open.",
        {
            "entrances": "Entrances with an unbroken way in",
            "gates_way": "Walk from outside the gates to the main steps",
            "lake_way": "Walk from the platform to the lake's bank",
            "beyond_path": "Of that, open ground to walk from the path's end",
            "harbour_water": "Shallowest water from there to the harbour's mouth",
        },
        "The winged-boar gates, by road; and the first-years' way, from the station down to the lake and over the "
        "water to the "
        "harbour in the cliff.",
        "The gates stand shut and the boats are not modelled. Guards and charms are left out.",
        {"entrances": "entrances"},
        known="A first run had been seen when the rule was corrected: the gates' way was found and the lake's was "
        "not, for the same 32 m."
        " The owner ruled on it on 29 December 2026, after seeing: both ways were found, the second with the same 88 "
        "m walk round the hedge.",
    ),
    # ------------------------------------------------------------ the trees by species
    "pines-lake-walk-v1": policy(
        "ootp10-pines-walk-lake",
        "74ffeff4110dc843abf985729bef4c28088245527115731556eeaa4e3bb21435",
        "Pines along the first-years' way to the lake",
        [
            ruled(least("both_sides", 70), "A blind reviewer had asked for 75%."),
            least("pines_left", 75, 5),
            ruled(least("pines_right", 72), "A blind reviewer had asked for 75%."),
        ],
        "Trunks within 5 m of the path's edge. The ruling of 29 December accepts the shares measured: trees on both "
        "sides along 70% of the wooded stretch, and pines 80% of them on the left and 72% on the right. A blind "
        "reviewer had asked for 75% of each, give or take 5. The register asks only for trees beside most of the way "
        "with pines among them; a result between that and the ruling leaves the row open.",
        {
            "both_sides": "Wooded stretch with trees on both sides",
            "either_side": "...with trees on either side",
            "pines_left": "Pines among those on the left",
            "pines_right": "...and on the right",
            "wooded_stretch": "The wooded stretch",
        },
        "The build's own path from the platform to the lake; a place has a tree beside it if a trunk stands within 10 "
        "m along the path.",
        "Species are those the page draws close up.",
        {"both_sides": "%", "either_side": "%", "pines_left": "%", "pines_right": "%"},
        known=READ_BEFORE
        + " The owner ruled on it on 29 December 2026, after seeing: trees stood on both sides for 70% of the wooded "
        "stretch, and 80% and 72% of them were pines.",
    ),
    "yew-pair-v1": policy(
        "ootp21-mature-yews-stand-together",
        "dbf0dcbf1e0f9b7ce6ffd9aee025730dcc2d54457ea4ed8453e31375d3cac7ee",
        "Two old yews together in the Forest",
        [ruled(most_m("closest_old_pair", 5.65, uncertainty=0.0), "A blind reviewer had asked for 5 m.")],
        "600 to 900 m into the Forest from its edge by the hut, the register's ten minutes. The ruling of 29 "
        "December accepts the closest two old yews, 5.6 m apart; the limit is that figure to its last digit. A blind "
        "reviewer had asked for 5 m, and set 0.6 m at chest height as an old yew's trunk. If the closest two stand "
        "farther apart, up to 10 m, the row stays open.",
        {
            "pairs": "Pairs of old yews at most 5 m apart, the reviewer's figure",
            "pairs_any_girth": "Pairs at most 5 m apart, of any girth",
            "pairs_within_10_m": "Pairs at most 10 m apart, of any girth",
            "yews": "Yews there",
            "closest_old_pair": "The closest two that are thick enough, apart",
            "thickest": "The thickest yew's trunk",
        },
        "Every tree the page stands in that part of the Forest.",
        "How gnarled they look is not judged. Species are those the page draws close up.",
        {"pairs": "pairs", "pairs_any_girth": "pairs", "pairs_within_10_m": "pairs", "yews": "trees"},
        known=READ_BEFORE
        + " The owner ruled on it on 29 December 2026, after seeing: no two old yews stood within 5 m of each other, "
        "and the closest two stood 5.6 m apart.",
    ),
    "lake-edge-beech-v1": policy(
        "ootp28-shade-giving-beech-grows",
        "d51d6c0f02a8cca5e9cff46471206aa8f59c33abef5f98e9dafd9114e521bda1",
        "A shady beech on the lake's edge",
        [least("beeches", 1)],
        "The register's: its trunk within 5 m of the water, grass within 5 m of it, and a crown at least 3 m in radius.",
        {
            "beeches": "Beeches that qualify",
            "widest_crown": "Widest crown radius among them",
            "beeches_within_10_m": "Beeches within 10 m of the water",
        },
        "Every tree the page stands along the lake's shore.",
        "Species are those the page draws close up.",
        {"beeches": "trees", "beeches_within_10_m": "trees"},
    ),
    "grawp-place-v1": policy(
        "ootp30-grawps-place-lies-far",
        "4902f1cdd209bcd4520af67b746236c0b7849c13d9cd266ea93f9f9cea8134b8",
        "Grawp's place: far, dry, bare, and by a tall pine",
        [
            least_m("from_hut", 1000.0, uncertainty=2.0),
            least_m("wet_ground", 40.0, uncertainty=2.0),
            least_m("bare_width", 5.0),
            least_m("from_path", 0.0, uncertainty=2.0),
            ruled(least_m("tallest_beside", 18.65, uncertainty=0.0), "A blind reviewer had asked for 20 m."),
        ],
        "The register's: at least 1 km from the hut, no wet ground within 40 m, a bare patch, a pine by it. The "
        "patch is ground free of trunks inside the recorded clearing, whose edge fades into the wood, at least 5 m "
        "across, room for a giant to lie down, and the path is clear of the clearing: our conventions. The ruling of "
        "29 December accepts the 18.7 m pine within 3 m of such a patch as towering; the limit is that figure to its "
        "last digit. A blind reviewer had asked for 20 m. If only shorter or farther pines stand within 30 m, the "
        "row stays open.",
        {
            "from_hut": "Straight from the hut to the clearing",
            "wet_ground": "Nearest wet ground to it",
            "trees_inside": "Trees inside the clearing's outline",
            "bare_width": "Widest circle in it free of trunks",
            "from_path": "Nearest it comes to the Forest path",
            "tallest_beside": "Tallest pine within 3 m of the bare ground",
            "tall_pines": "Pines there of 20 m or more, the reviewer's figure",
            "pines_near": "Pines within 30 m of its edge",
            "tallest_near": "The tallest of those",
        },
        "The recorded outline of Grawp's clearing and the trees the page stands about it.",
        "The Thestrals' clearing is not marked, so how far beyond it this lies is not tested. Species are those the "
        "page draws close up.",
        {"trees_inside": "trees", "tall_pines": "trees", "pines_near": "trees"},
        known="A first run had been seen when the rule was corrected: 18 trees stood inside the clearing's outline "
        "and no pine of 20 m within 3 m of it."
        " The owner ruled on it on 29 December 2026, after seeing: the tallest pine beside the bare ground was 18.7 "
        "m.",
    ),
    "clearing-beech-v1": policy(
        "ps13-climbable-leafy-beech-overlook",
        "a0131ca1f3aefd9e8d9add342d004538ae0effd49f096c1fe3fa20cb46a8c867",
        "A tall beech over a Forest clearing",
        [least("beeches", 1)],
        "The register's: at least 15 m tall, its crown reaching over the clearing's edge.",
        {
            "beeches": "Beeches that qualify",
            "tallest": "The tallest of them",
            "beeches_near": "Beeches of any height that reach over an edge",
        },
        "The recorded outlines of the Forest's two named clearings, and the trees about them.",
        "Whether a branch would bear someone is not judged. Species are those the page draws close up.",
        {"beeches": "trees", "beeches_near": "trees"},
    ),
    "tall-oaks-v1": policy(
        "ps15-large-oak-trees-grow",
        "742a13432aefc14b932baddc13973ec1305de476ed69df86d5c6079a0e3cfb74",
        "Tall oaks in the Forest",
        [least("oaks", 2)],
        'The register\'s height, at least 10 m. "Oaks" is more than one.',
        {"oaks": "Oaks at least 10 m tall", "tallest": "The tallest"},
        "The trees the page stands in the Forest within 900 m of its edge by the hut.",
        "Species are those the page draws close up.",
        {"oaks": "trees"},
    ),
    "lawn-oak-v1": policy(
        "new-flying-lesson-oak",
        "12b8d25f50f930e952a3434c5214f13af497e98d0251199a22a06af0bcc440e1",
        "An oak beside the flying lawn",
        [least("oaks", 1)],
        "Its trunk within 5 m of the lawn's edge, its crown at least 4 m across: our conventions. If the nearest "
        "stands 5 to 10 m "
        "off, the row stays unsettled.",
        {
            "oaks": "Oaks that qualify",
            "widest_crown": "Widest of their crowns, across",
            "oaks_within_10_m": "Oaks within 10 m of the lawn",
        },
        "The large level lawn on the castle's side away from the Forest that the flying-lesson measurement uses, and "
        "the trees about it.",
        "Species are those the page draws close up.",
        {"oaks": "trees", "oaks_within_10_m": "trees"},
    ),
    "oak-cover-v1": policy(
        "redo2b-crouch-tall-oak-cover",
        "d87e1b6c8abeced6bdcfd7014fc7d239b7756bf2cb2cc69cfd3993a160c22b28",
        "An oak a man can hide behind at the Forest's edge",
        [least("oaks", 1)],
        "At least 10 m tall, within 10 m of the Forest's edge, its trunk at least 0.6 m thick at chest height so that "
        "a man's "
        "shoulders are covered: our conventions. If the thickest there is 0.45 to 0.6 m, enough only for a man "
        "standing side-on, "
        "the row stays unsettled.",
        {
            "oaks": "Oaks that qualify",
            "thickest": "The thickest trunk of a tall oak there",
            "thickest_at_ground": "The thickest of them at the ground",
            "drawn_from_afar": "The plain trunk the page draws for them from farther off, at most",
            "tall_oaks": "Oaks at least 10 m tall there",
        },
        "The Forest's edge within 150 m of the walk round it from the hut.",
        "The trunk measured is the detailed one the page draws close up. From farther off it draws the same trees with a plain, "
        "thicker trunk. The place of the meeting is not marked.",
        {"oaks": "trees", "tall_oaks": "trees"},
        known=READ_BEFORE
        + " The owner ruled on it on 29 December 2026, after seeing: the thickest trunk was 0.41 m. He let the failure "
        "stand. The figures here are the reviewer's and ours, not his.",
    ),
}
