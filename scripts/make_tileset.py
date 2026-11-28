"""Generates the mapox tileset: one 12px sprite per observation symbol.

    python scripts/make_tileset.py            # writes both asset copies
    python scripts/make_tileset.py --preview  # also writes an 8x zoomed sheet

The sheet is drawn from code rather than kept as a hand-edited image so every
sprite shares one palette and one floor, and so adding a symbol is a diff you
can review. Stdlib only: the PNG is encoded by hand, no Pillow needed.

Layout matches the renderers' addressing: 12px tiles on a 13px stride with a
1px border, so tile (col, row) starts at (col * 13 + 1, row * 13 + 1). The
slot each sprite lands in is fixed by `SHEET` below, and the tables in
`crates/mapox-core/src/render/mod.rs` and `python/mapox/renderer.py` point
into it; moving a sprite means updating both.

Every tile is fully opaque. A cell shows exactly one tile, so agents, chests
and pickups carry their own patch of floor instead of relying on a layer
underneath.
"""

import argparse
import random
import struct
import zlib
from pathlib import Path

TILE = 12
PAD = 1
COLS = 12

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = [
    ROOT / "crates/mapox-core/assets/mapox_tileset.png",
    ROOT / "python/mapox/assets/mapox_tileset.png",
]

Color = tuple[int, int, int]
Sprite = list[list[Color]]


def hex_color(value: str) -> Color:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def scale(color: Color, factor: float) -> Color:
    return tuple(max(0, min(255, round(c * factor))) for c in color)  # type: ignore[return-value]


def mix(a: Color, b: Color, t: float) -> Color:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))  # type: ignore[return-value]


# --- palette ---------------------------------------------------------------

OUTLINE = hex_color("10121a")

FLOOR = hex_color("1c1f27")
FLOOR_DOT = hex_color("2a2e39")

MASK = hex_color("0b0c10")
MASK_HATCH = hex_color("171920")

UI = hex_color("2c3349")
UI_DOT = hex_color("3d4661")

STONE = hex_color("5c6374")
STONE_LIGHT = hex_color("8089a0")
STONE_DARK = hex_color("444a58")
MORTAR = hex_color("2a2d38")

DIRT = hex_color("6e4a2c")
DIRT_DARK = hex_color("54371f")
DIRT_LIGHT = hex_color("87603a")
PEBBLE = hex_color("a8875e")
IRON = hex_color("6d7480")
IRON_DARK = hex_color("3e434d")
IRON_GLINT = hex_color("d3dae6")
RUST = hex_color("c4622d")

WATER = hex_color("1f3f86")
WATER_MID = hex_color("2f5cb8")
WATER_CREST = hex_color("86b4ff")

WOOD = hex_color("7a4b26")
WOOD_DARK = hex_color("4a2c14")
WOOD_LIGHT = hex_color("a06a38")
IRON = hex_color("8a93a4")
IRON_LIGHT = hex_color("c8cfdb")
GOLD = hex_color("ffc933")
GOLD_LIGHT = hex_color("fff09a")
GOLD_DARK = hex_color("c7891a")
SPARKLE = hex_color("ffffff")

SKIN = hex_color("eab38a")
SKIN_SHADE = hex_color("b97c56")
EYE = OUTLINE
BOOT = hex_color("3b2b20")

GRASS_DIM = hex_color("2d4a33")
GRASS_DIM_LIGHT = hex_color("3b6343")
GRASS = hex_color("3f9a4a")
GRASS_LIGHT = hex_color("6fd26a")

UI_DIGIT = hex_color("e8ecf4")
UI_DIGIT_SHADOW = hex_color("161a26")

PAC = hex_color("ffd43b")
PAC_EDGE = hex_color("c99a1e")
PELLET = hex_color("ffd9b3")
POWER = hex_color("ffb08a")
POWER_LIGHT = hex_color("fff1e6")

# Ghost bodies, in the order of the AGENT_GHOST_* symbols they draw.
GHOST_COLORS = {
    "pinky": "ffa3d8",
    "blinky": "e5383f",
    "inky": "3fd6e8",
    "clyde": "ffb347",
}
GHOST_FRIGHTENED = hex_color("2f4bd8")
GHOST_FRIGHTENED_FACE = hex_color("ffd9c7")
GHOST_EYE = hex_color("f2f2ee")
GHOST_PUPIL = hex_color("2121c4")

LEAF = hex_color("3f9a4a")
LEAF_LIGHT = hex_color("6fd26a")
LEAF_DARK = hex_color("25602e")
LEAF_EDGE = hex_color("14301a")

THORN_CANE = hex_color("6b3a2e")
THORN = hex_color("e8d9b0")

BERRY = hex_color("d6336c")
BERRY_DARK = hex_color("8a1c44")
BERRY_LIGHT = hex_color("ff9ec0")
BERRY_EDGE = hex_color("4a0d24")

COOKED = hex_color("9a5a2e")
COOKED_DARK = hex_color("5e3018")
COOKED_LIGHT = hex_color("d89a5e")
COOKED_EDGE = hex_color("2e160a")
STEAM = hex_color("c8cfdb")

HEART = hex_color("e5383f")
HEART_DARK = hex_color("8f1d22")
HEART_LIGHT = hex_color("ff8a8f")

FLAME_DEEP = hex_color("e85d04")
FLAME = hex_color("ff9f1c")
FLAME_CORE = hex_color("ffd166")
EMBER = hex_color("c2410c")
ASH = hex_color("4b4f58")
ASH_LIGHT = hex_color("6b707b")
CHAR = hex_color("2b2420")

MEAT = hex_color("c8763c")
MEAT_DARK = hex_color("8c4a20")
MEAT_LIGHT = hex_color("f0a769")
BONE = hex_color("f2efe6")

STRAW = hex_color("c9b458")
STRAW_LIGHT = hex_color("ece08e")
LEATHER = hex_color("8a5a32")

PORTAL_EDGE = hex_color("2a0f4a")
PORTAL_DARK = hex_color("5b2a9e")
PORTAL = hex_color("9d4edd")
PORTAL_LIGHT = hex_color("c58cff")
PORTAL_CORE = hex_color("3a1670")
PORTAL_SPARK = hex_color("eedcff")

TEAM_RED = hex_color("e5383f")
TEAM_BLUE = hex_color("3a78ff")
TEAM_NEUTRAL = hex_color("d6dbe4")


# --- drawing helpers -------------------------------------------------------


def blank(color: Color) -> Sprite:
    return [[color] * TILE for _ in range(TILE)]


def floor() -> Sprite:
    """The walkable ground every open-cell sprite stands on.

    One brighter texel in the corner of each cell puts a faint dot lattice
    across open ground, which makes distances countable at a glance.
    """
    sprite = blank(FLOOR)
    sprite[0][0] = FLOOR_DOT
    return sprite


def stamp(sprite: Sprite, art: list[str], palette: dict[str, Color], dx=0, dy=0):
    """Paints ASCII `art` onto `sprite`; '.' leaves the pixel alone."""
    for y, line in enumerate(art):
        for x, char in enumerate(line):
            if char != ".":
                sprite[y + dy][x + dx] = palette[char]
    return sprite


def check(art: list[str], name: str) -> list[str]:
    assert len(art) == TILE and all(len(row) == TILE for row in art), name
    return art


# --- terrain ---------------------------------------------------------------


def ui() -> Sprite:
    sprite = blank(UI)
    for y in range(TILE):
        for x in range(TILE):
            if x % 4 == 1 and y % 4 == 1:
                sprite[y][x] = UI_DOT
    return sprite


def mask() -> Sprite:
    """Out of sight: a dim diagonal hatch, darker than any floor."""
    sprite = blank(MASK)
    for y in range(TILE):
        for x in range(TILE):
            if (x + y) % 4 == 0:
                sprite[y][x] = MASK_HATCH
    return sprite


def wall() -> Sprite:
    """Dressed stone in running bond. Seamless, so walls read as one mass.

    Two courses of 6px per tile keep the bond alternating across tile seams.
    """
    sprite = blank(STONE)
    rng = random.Random(3)
    for y in range(TILE):
        course, yy = divmod(y, 6)
        for x in range(TILE):
            xx = (x + course * 6) % TILE
            if yy == 5 or xx == 0:
                color = MORTAR
            elif yy == 0 or xx == 1:
                color = STONE_LIGHT
            elif yy == 4 or xx == TILE - 1:
                color = STONE_DARK
            else:
                color = STONE_DARK if rng.random() < 0.08 else STONE
            sprite[y][x] = color
    return sprite


DIRT_CLODS = check(
    [
        "..l......k..",
        ".kk...ll....",
        "......kk..l.",
        "..pl........",
        "..kk...k....",
        "l.......pl..",
        "k...ll..kk..",
        "....kkk....l",
        ".l.........k",
        ".k...pl..l..",
        ".....kk..kk.",
        "..k.........",
    ],
    "dirt",
)


def dirt() -> Sprite:
    """Diggable earth: warm, crumbly and structureless, unlike cut stone.

    Clods are lit from above, each a light crumb over its own shadow, and the
    ones on the edges wrap so a bank of dirt shows no seams.
    """
    return stamp(
        blank(DIRT), DIRT_CLODS, {"k": DIRT_DARK, "l": DIRT_LIGHT, "p": PEBBLE}
    )


# Grey-blue lumps of ore, rust-stained with a bright glint, set into the
# earth: cool and metallic against the warm dirt, so a seam reads at a glance.
IRON_SEAM = check(
    [
        "............",
        ".OO.....OOO.",
        "OLsO...OLsSO",
        "OsrSO..OsrSO",
        ".OSO....OOO.",
        "............",
        "...OOO......",
        "..OLssO..OO.",
        "..OsrsSO.OLO",
        "...OrSSO.OrO",
        "....OOO...O.",
        "............",
    ],
    "iron seam",
)

IRON_PALETTE = {"O": IRON_DARK, "L": IRON_GLINT, "s": IRON, "S": IRON_DARK, "r": RUST}


def iron_ore() -> Sprite:
    """Diggable earth with iron in it."""
    return stamp(dirt(), IRON_SEAM, {**IRON_PALETTE, "O": DIRT_DARK})


def water() -> Sprite:
    """Deep water with wave crests that wrap across tile edges."""
    sprite = blank(WATER)
    for y in range(TILE):
        for x in range(TILE):
            if (x + 2 * y) % 12 in (0, 1) and y % 3 == 0:
                sprite[y][x] = WATER_MID
    for ox, oy in [(1, 3), (7, 9)]:
        for x, y, color in [
            (0, 1, WATER_MID),
            (1, 0, WATER_CREST),
            (2, 0, WATER_CREST),
            (3, 1, WATER_MID),
        ]:
            sprite[(oy + y) % TILE][(ox + x) % TILE] = color
    return sprite


def decor(art: list[str], palette: dict[str, Color]) -> Sprite:
    return stamp(floor(), art, palette)


DECOR_GRASS = check(
    [
        "............",
        "............",
        "............",
        "............",
        "......l.....",
        "...g..l.g...",
        "...g.lg.g...",
        "....gg.gg...",
        ".....ggg....",
        "............",
        "............",
        "............",
    ],
    "decor grass",
)

DECOR_PEBBLES = check(
    [
        "............",
        "............",
        "............",
        "........l...",
        ".......ls...",
        "............",
        "...l........",
        "..lss.......",
        "...s....l...",
        "........s...",
        "............",
        "............",
    ],
    "decor pebbles",
)

DECOR_CRACKS = check(
    [
        "............",
        "............",
        "..c.........",
        "...c........",
        "...cc.......",
        ".....c......",
        ".....c.cc...",
        "......c.....",
        ".........c..",
        "............",
        "............",
        "............",
    ],
    "decor cracks",
)

DECOR_MOSS = check(
    [
        "............",
        "............",
        "............",
        ".......g....",
        "......gmg...",
        "..g....g....",
        ".gmg........",
        "..g.....g...",
        "........m...",
        "............",
        "............",
        "............",
    ],
    "decor moss",
)

GRASS_TILE = check(
    [
        "............",
        "..l......l..",
        "..g..l...g..",
        ".g.g.g..g.g.",
        ".g.g.g..g.g.",
        "....g.......",
        "......l.....",
        ".l....g..l..",
        ".g...g.g.g..",
        "g.g..g.g.g.g",
        "g.g.........",
        "............",
    ],
    "grass",
)


# --- items -----------------------------------------------------------------

CHEST_LOCKED = check(
    [
        "............",
        "............",
        "...OOOOOO...",
        "..OlllWWwO..",
        ".OIlWWWWwIO.",
        ".OIWWWWWwIO.",
        ".OOOOLLOOOO.",
        ".OIwwLkwwIO.",
        ".OIWWLLWwIO.",
        ".OIWWWWWwIO.",
        ".OOOOOOOOOO.",
        "............",
    ],
    "chest locked",
)

CHEST_OPEN = check(
    [
        "............",
        "..OOOOOOOO..",
        ".OwwwwwwwwO.",
        ".OwgG*GGgwO.",
        ".OgGhGGGGgO.",
        ".OGGGGh*GGO.",
        ".OOOOLLOOOO.",
        ".OIwwLLwwIO.",
        ".OIWWWWWwIO.",
        ".OIWWWWWwIO.",
        ".OOOOOOOOOO.",
        "............",
    ],
    "chest open",
)

CHEST_PALETTE = {
    "O": OUTLINE,
    "W": WOOD,
    "w": WOOD_DARK,
    "l": WOOD_LIGHT,
    "I": IRON,
    "L": IRON_LIGHT,
    "k": OUTLINE,
    "G": GOLD,
    "g": GOLD_DARK,
    "h": GOLD_LIGHT,
    "*": SPARKLE,
}

APPLE = check(
    [
        "............",
        ".......lL...",
        "......sll...",
        "...OOOsOO...",
        "..ORRRsRRO..",
        ".ORwRRRRRrO.",
        ".ORwRRRRRrO.",
        ".ORRRRRRrrO.",
        ".OrRRRRrrrO.",
        "..OrrRrrrO..",
        "...OOOOOO...",
        "............",
    ],
    "apple",
)

APPLE_PALETTE = {
    "O": hex_color("3a0d12"),
    "R": hex_color("ff4d4d"),
    "r": hex_color("b3202b"),
    "w": hex_color("ffd6d6"),
    "l": GRASS,
    "L": GRASS_LIGHT,
    "s": hex_color("6b4423"),
}

BOLT = check(
    [
        "............",
        "............",
        "............",
        ".....O......",
        "....OYO.....",
        "...OYWYO....",
        "....OYO.....",
        ".....O......",
        "............",
        "............",
        "............",
        "............",
    ],
    "bolt",
)

BANNER = check(
    [
        "..O.........",
        ".OPOOOOOOO..",
        ".OPCCCCCCCO.",
        ".OPCCCCCCO..",
        ".OPcccccO...",
        ".OPCCCCCCO..",
        ".OPOOOOOOO..",
        ".OPO........",
        ".OPO........",
        ".OPO........",
        "OSSSO.......",
        "OOOOO.......",
    ],
    "banner",
)


def banner(team: Color) -> Sprite:
    return stamp(
        floor(),
        BANNER,
        {"O": OUTLINE, "P": IRON_LIGHT, "S": IRON, "C": team, "c": scale(team, 0.7)},
    )


# --- agents ----------------------------------------------------------------

# A blank token rather than a character: no hair, skin or clothes, nothing
# that suggests a role, just enough face and limbs to read as someone.
AGENT = check(
    [
        "............",
        "....OOOO....",
        "...OhhWWO...",
        "..OhWWWWwO..",
        "..OWEWWEwO..",
        "..OWEWWEwO..",
        ".OOWWWWWwOO.",
        ".OWOWWWWOwO.",
        ".OWOWWWWOwO.",
        ".OOOWWWwOOO.",
        "...OwOOwO...",
        "...OOOOOO...",
    ],
    "agent",
)

AGENT_PALETTE = {
    "O": OUTLINE,
    "W": hex_color("d3d7e0"),
    "w": hex_color("9ea4b2"),
    "h": hex_color("f4f6fa"),
    "E": EYE,
}

# Scouts are rabbits: quick, and all ears.
RABBIT = check(
    [
        "..OO....OO..",
        ".OWPO..OPWO.",
        ".OWPO..OPWO.",
        "..OWPOOPWO..",
        "..OWWWWWWO..",
        ".OWEWWWWEWO.",
        ".OWWWPPWWWO.",
        "..OwWWWWwO..",
        "..OOwWWwOO..",
        ".OWWOCCOWWO.",
        ".OWwWCCWwWO.",
        "..OOOOOOOO..",
    ],
    "rabbit",
)

RABBIT_PALETTE = {
    "O": OUTLINE,
    "W": hex_color("ece7df"),
    "w": hex_color("b3aca3"),
    "P": hex_color("f29ab0"),
    "C": hex_color("fffaf2"),
    "E": EYE,
}

# Harvesters are turtles: slow and armoured, mid-plod with the head craned
# up on an S of neck. Drawn as a bare silhouette, with gaps rather than an
# outline separating neck, shell and legs.
TURTLE = check(
    [
        "............",
        ".SSS........",
        "SESES.......",
        "SSSSS.......",
        "...SS.......",
        ".SSS..h.....",
        ".....hhGg...",
        "..SSGGGgGg..",
        ".SRRRRRRRRS.",
        ".S......SSS.",
        "..SS.SS.....",
        ".SS...SS.S..",
    ],
    "turtle",
)

TURTLE_PALETTE = {
    "G": hex_color("4f9a3a"),
    "g": hex_color("2f6424"),
    "h": hex_color("8ccf5e"),
    "R": hex_color("d8b860"),
    "S": hex_color("a6c77a"),
    "E": EYE,
}


def facing_pip(sprite: Sprite, direction: int, color: Color) -> Sprite:
    """Marks the side an agent faces: 0 up, 1 right, 2 down, 3 left, in screen
    space (the renderers draw env +y upward)."""
    wide = [(4, 0), (5, 0), (6, 0), (7, 0), (5, 1), (6, 1)]
    for along, depth in wide:
        x, y = {
            0: (along, depth),
            1: (TILE - 1 - depth, along),
            2: (along, TILE - 1 - depth),
            3: (depth, along),
        }[direction]
        sprite[y][x] = color
    return sprite


KNIGHT = check(
    [
        "............",
        "............",
        "....OOOO....",
        "...OLMMmO...",
        "...OMkkmO...",
        "..OOMMMmOO..",
        ".OMTTTTTTmO.",
        ".OMTTWWTtmO.",
        "..OTTWWTtO..",
        "..OttttttO..",
        "..OKKOOKKO..",
        "............",
    ],
    "knight",
)

ARCHER = check(
    [
        "............",
        "............",
        "....OO......",
        "...OTTO.....",
        "..OTSSTO.b..",
        "..OSESEO..b.",
        ".OTTTTTTOsb.",
        ".OTTTttTOsb.",
        ".OTTTttTOsb.",
        "..OttttO.b..",
        ".OKKOOKKO...",
        "............",
    ],
    "archer",
)


def soldier(art: list[str], team: Color, direction: int, wounded: bool) -> Sprite:
    palette = {
        "O": OUTLINE,
        "M": IRON_LIGHT,
        "m": IRON,
        "L": SPARKLE,
        "k": OUTLINE,
        "T": team,
        "t": scale(team, 0.65),
        "W": hex_color("f2f2ee"),
        "S": SKIN,
        "E": EYE,
        "K": BOOT,
        "b": hex_color("a0703c"),
        "s": hex_color("d8d2c4"),
    }
    if wounded:
        palette = {k: scale(v, 0.6) for k, v in palette.items()}
    sprite = stamp(floor(), art, palette)
    return facing_pip(sprite, direction, GOLD_LIGHT)


# --- ui --------------------------------------------------------------------

# 5x7 glyphs for the UI_DIGITS symbols, digit d at index d.
DIGIT_GLYPHS = [
    [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
]


def digit(value: int) -> Sprite:
    """A digit on the plain UI ground, drop-shadowed so a run of them reads
    as one number across the band."""
    sprite = blank(UI)
    glyph = DIGIT_GLYPHS[value]
    stamp(sprite, glyph, {"#": UI_DIGIT_SHADOW}, dx=4, dy=3)
    stamp(sprite, glyph, {"#": UI_DIGIT}, dx=3, dy=2)
    return sprite


# --- pac-man ---------------------------------------------------------------


def pacman(direction: int) -> Sprite:
    """Pac-Man mouth-first in `direction`: 0 up, 1 right, 2 down, 3 left, in
    screen space like `facing_pip`."""
    sprite = floor()
    cx = cy = (TILE - 1) / 2
    fx, fy = [(0, -1), (1, 0), (0, 1), (-1, 0)][direction]
    for y in range(TILE):
        for x in range(TILE):
            dx, dy = x - cx, y - cy
            distance = (dx * dx + dy * dy) ** 0.5
            if distance > 5.3:
                continue
            along = dx * fx + dy * fy
            across = abs(dx * fy - dy * fx)
            if along > 0 and across < along * 0.85:
                continue  # the mouth: a ~80 degree wedge toward the heading
            sprite[y][x] = PAC if distance < 4.3 else PAC_EDGE
    # the eye sits above the mouth, or beside it when facing up or down
    px, py = (0, -1) if fx else (-1, 0)
    sprite[round(cy + fy * 0.8 + py * 2.8)][round(cx + fx * 0.8 + px * 2.8)] = OUTLINE
    return sprite


def pellet() -> Sprite:
    sprite = floor()
    for x, y in [(5, 5), (6, 5), (5, 6), (6, 6)]:
        sprite[y][x] = PELLET
    return sprite


def power_pellet() -> Sprite:
    sprite = floor()
    c = (TILE - 1) / 2
    for y in range(TILE):
        for x in range(TILE):
            if (x - c) ** 2 + (y - c) ** 2 <= 3.2**2:
                sprite[y][x] = POWER
    sprite[4][4] = sprite[4][5] = sprite[5][4] = POWER_LIGHT
    return sprite


GHOST = check(
    [
        "....OOOO....",
        "..OGGGGGGO..",
        ".OGGGGGGGGO.",
        ".OGWWGGWWGO.",
        "OGGWPGGWPGGO",
        "OGGWWGGWWGGO",
        "OGGGGGGGGGGO",
        "OGGGGGGGGGGO",
        "OGGGGGGGGGGO",
        "OGGGGGGGGGGO",
        "OGOGGOOGGOGO",
        "OO.OO..OO.OO",
    ],
    "ghost",
)

GHOST_SCARED = check(
    [
        "....OOOO....",
        "..OGGGGGGO..",
        ".OGGGGGGGGO.",
        ".OGGGGGGGGO.",
        "OGGGFFGFFGGO",
        "OGGGFFGFFGGO",
        "OGGGGGGGGGGO",
        "OGFGFGGFGFGO",
        "OGGFGFFGFGGO",
        "OGGGGGGGGGGO",
        "OGOGGOOGGOGO",
        "OO.OO..OO.OO",
    ],
    "frightened ghost",
)

GHOST_EYES = check(
    [
        "............",
        "............",
        "............",
        "..WW....WW..",
        ".WWWW..WWWW.",
        ".WWPP..WWPP.",
        ".WWPP..WWPP.",
        "..WW....WW..",
        "............",
        "............",
        "............",
        "............",
    ],
    "ghost eyes",
)


def ghost(body: Color) -> Sprite:
    return stamp(
        floor(),
        GHOST,
        {"O": OUTLINE, "G": body, "W": GHOST_EYE, "P": GHOST_PUPIL},
    )


# --- survival --------------------------------------------------------------

HEART_ICON = check(
    [
        "............",
        "............",
        "..OOO..OOO..",
        ".OhRROORRrO.",
        ".OhRRRRRRrO.",
        ".ORRRRRRRrO.",
        "..ORRRRRrO..",
        "...ORRRrO...",
        "....ORrO....",
        ".....OO.....",
        "............",
        "............",
    ],
    "heart",
)

DRUMSTICK = check(
    [
        "............",
        "............",
        "....OOOO....",
        "...OMMmmO...",
        "..OMhMMmmO..",
        "..OMMMMmmO..",
        "..OmMMmmmO..",
        "...OmmmmO...",
        "....OOBO....",
        ".....OBO....",
        "....OBBBO...",
        "....OOOOO...",
    ],
    "drumstick",
)

FIRE = check(
    [
        "............",
        "......y.....",
        ".....yY.....",
        "....yYY..y..",
        "...yYWY.yY..",
        "...YWWWYYY..",
        "..yYWWWWWYy.",
        "..YYWWWWWYY.",
        "...rYYYYYr..",
        ".TTtrrrrrtTT",
        "..tTTttTTt..",
        "............",
    ],
    "fire",
)

# The same fire once its fuel is gone: a heap of ash on charred logs, a last
# ember or two still glowing.
FIRE_OUT = check(
    [
        "............",
        "............",
        "............",
        "............",
        "............",
        "............",
        "......a.....",
        "....aAAa....",
        "...aAeAAa...",
        ".CCcAAAeAcCC",
        "..cCCccCCc..",
        "............",
    ],
    "fire out",
)

STICK = check(
    [
        "............",
        "..........w.",
        ".........lw.",
        "........lw..",
        ".......lw...",
        "......lw.w..",
        ".....lwlw...",
        "....lw......",
        "...lw.......",
        "..lw........",
        ".lw.........",
        "............",
    ],
    "stick",
)

ROCK = check(
    [
        "............",
        "............",
        "............",
        "....OOOO....",
        "...OLLssO...",
        "..OLLsssSO..",
        ".OLssssssSO.",
        ".OsssssssSO.",
        ".OSssssSSSO.",
        "..OOSSSSOO..",
        "....OOOO....",
        "............",
    ],
    "rock",
)

# The rock again, but iron grey and streaked with rust.
IRON_ORE_ITEM = check(
    [
        "............",
        "............",
        "............",
        "....OOOO....",
        "...OLLssO...",
        "..OLrssrSO..",
        ".OLssrrssSO.",
        ".OsrsssrsSO.",
        ".OSssrSSSSO.",
        "..OOSSSSOO..",
        "....OOOO....",
        "............",
    ],
    "iron ore",
)

LOG = check(
    [
        "............",
        "............",
        "............",
        ".OOOOOOOOOO.",
        "OlllllllOeeO",
        "OwwwwwwwOekO",
        "OwwwwwwwOkeO",
        "OdddddddOeeO",
        ".OOOOOOOOOO.",
        "............",
        "............",
        "............",
    ],
    "log",
)

# Taller and denser than the lush grass tile, with seed heads, so it reads as
# a plant to harvest rather than ground.
TALL_GRASS = check(
    [
        ".s.......s..",
        ".S...s...S..",
        ".L.s.S.L.L.s",
        "LG.S.L.G.G.S",
        "GG.L.G.GLG.L",
        "Gg.GLG.gGg.G",
        "gGLgGg.GgGLg",
        "gGGgGgLgGgGg",
        "ggGggGGgggGg",
        "gggggggggggg",
        ".g.g.gg.g.g.",
        "............",
    ],
    "tall grass",
)

# Tall grass cut down to stubble, the cut ends pale.
CUT_GRASS = check(
    [
        "............",
        "............",
        "............",
        "............",
        "............",
        "............",
        ".s.s..s.s.s.",
        ".G.L.sG.L.G.",
        "gGLgGg.GgGLg",
        "ggGggGGgggGg",
        ".g.g.gg.g.g.",
        "............",
    ],
    "cut grass",
)

GRASS_BUNDLE = check(
    [
        "............",
        "..s..s..s...",
        "..S.sS.sS...",
        "...SSSsSS...",
        "....SSSS....",
        "....OkkO....",
        "....SSSS....",
        "...SSsSSS...",
        "..SSs.SSsS..",
        "..S...S..S..",
        "............",
        "............",
    ],
    "grass bundle",
)

STONE_AXE = check(
    [
        "............",
        ".....OOOO...",
        "....OLLssO..",
        "...OLsssSSO.",
        "...OsswSSSO.",
        "....OOwlOO..",
        ".....wl.....",
        "....wl......",
        "...wl.......",
        "..wl........",
        ".wl.........",
        "............",
    ],
    "stone axe",
)

# Upright where the axe leans, so the two tools read apart: an arched stone
# head whose tips curl down, on a straight haft.
STONE_PICKAXE = check(
    [
        "............",
        "...OOOOOO...",
        "..OLLsssSO..",
        ".OLsOwlOSSO.",
        ".OsO.wl.OSO.",
        "..O..wl..O..",
        ".....wl.....",
        ".....wl.....",
        ".....wl.....",
        ".....wl.....",
        ".....wl.....",
        "............",
    ],
    "stone pickaxe",
)

TREE = check(
    [
        "....OOOO....",
        "..OOLLLGOO..",
        ".OLLLGGGGGO.",
        ".OLGGGGGgGO.",
        "OLGGGgGGGGgO",
        "OGGGGGGGgGgO",
        ".OGgGGGGGgO.",
        "..OOgGGgOO..",
        "....OTTO....",
        "....OTtO....",
        "...OTTTtO...",
        "....OOOO....",
    ],
    "tree",
)

# The tree with three apples in its crown; picked bare it draws as TREE.
APPLE_TREE = check(
    [
        "....OOOO....",
        "..OOLLLGOO..",
        ".OLLLGGwRGO.",
        ".OLGGGGRrGO.",
        "OLwRGgGGGGgO",
        "OGRrGGGwRGgO",
        ".OGgGGGRrgO.",
        "..OOgGGgOO..",
        "....OTTO....",
        "....OTtO....",
        "...OTTTtO...",
        "....OOOO....",
    ],
    "apple tree",
)

# A spiky tangle of bare canes and pale thorns, ragged where the berry bush
# is round, so the one that hurts reads apart from the one that feeds.
THORN_BUSH = check(
    [
        "............",
        "..t.....t...",
        "...b..t.b...",
        ".t.bb.b.bb.t",
        "..bGb.bGb.b.",
        ".bGgbbGgbGb.",
        "t.bGgGbgGbbt",
        ".bbgGbGgbGb.",
        "..bGbgbbGbb.",
        ".tbbGbbGbbt.",
        "..bbbbbbbb..",
        "............",
    ],
    "thorn bush",
)

# A ripe bush carries berries on R and h; picked bare, those are leaf.
BUSH = check(
    [
        "............",
        "............",
        "....OOOO....",
        "..OOGGLGOO..",
        ".OGLGRhGGGO.",
        ".OGGGRRGLGO.",
        "OGRhGGGGRhGO",
        "OGRRGgGGRRGO",
        "OGGGGGRhGGgO",
        ".OgGGGRRGgO.",
        "..OOgggggO..",
        "............",
    ],
    "bush",
)

BERRIES = check(
    [
        "............",
        "............",
        "......gG....",
        "...OOOgOOO..",
        "..OhRRORhRO.",
        "..ORRrORRrO.",
        "..OOrOOOrOO.",
        "....OhRRO...",
        "....ORRrO...",
        "....OrrrO...",
        ".....OOO....",
        "............",
    ],
    "berries",
)

CAMPFIRE_KIT = check(
    [
        "............",
        "............",
        "............",
        "..lT....Tl..",
        "...lT..Tl...",
        "....lTTl....",
        "....TttT....",
        "...Tt..tT...",
        ".LsSLsSLsSs.",
        ".SOSSOSSOSS.",
        "............",
        "............",
    ],
    "campfire kit",
)

# A squat stone furnace. Lit and cold share the art: the palette either fills
# the mouth with flame or leaves it charred over a bed of ash.
FURNACE = check(
    [
        "............",
        "....OOOO....",
        "..OOLLsSOO..",
        ".OLLssssssO.",
        ".OLssssssSO.",
        ".OssOOOOsSO.",
        ".OsOyYYyOSO.",
        ".OsOYWWYOSO.",
        ".OsOYWWYOSO.",
        ".OSOrrrrOSO.",
        ".OOOOOOOOOO.",
        "............",
    ],
    "furnace",
)

# The furnace before it is built: a short stack of cut stone.
FURNACE_KIT = check(
    [
        "............",
        "............",
        "............",
        "....OOOOO...",
        "....OLLsO...",
        "....OssSO...",
        "..OOOOOOOOO.",
        "..OLLsOLLsO.",
        "..OssSOssSO.",
        "..OOOOOOOOO.",
        "............",
        "............",
    ],
    "furnace kit",
)

# An ingot seen from above its front edge: a bright top face over a dark side.
IRON_BAR = check(
    [
        "............",
        "............",
        "............",
        "...OOOOOO...",
        "..OLLLLLLO..",
        "..OLssssSO..",
        ".OOOOOOOOOO.",
        ".OssssssSSO.",
        ".OsSSSSSSSO.",
        ".OOOOOOOOOO.",
        "............",
        "............",
    ],
    "iron bar",
)

# A swirl of light around a dark core.
PORTAL_ART = check(
    [
        "............",
        "...OOOOOO...",
        "..OpPPPPpO..",
        ".OpPLLLLPpO.",
        ".OPLcccWLPO.",
        ".OPLcWccLPO.",
        ".OPLccWcLPO.",
        ".OPLcccWLPO.",
        ".OpPLLLLPpO.",
        "..OpPPPPpO..",
        "...OOOOOO...",
        "............",
    ],
    "portal",
)

TREE_PALETTE = {
    "O": LEAF_EDGE,
    "L": LEAF_LIGHT,
    "G": LEAF,
    "g": LEAF_DARK,
    "T": WOOD,
    "t": WOOD_DARK,
}


def bush(ripe: bool) -> Sprite:
    berry, shine = (BERRY, BERRY_LIGHT) if ripe else (LEAF, LEAF)
    palette = {
        "O": LEAF_EDGE,
        "L": LEAF_LIGHT,
        "G": LEAF,
        "g": LEAF_DARK,
        "R": berry,
        "h": shine,
    }
    return stamp(floor(), BUSH, palette)


def berries(cooked: bool) -> Sprite:
    """Raw berries are bright; cooked ones roasted brown and steaming."""
    if cooked:
        palette = {
            "O": COOKED_EDGE,
            "R": COOKED,
            "r": COOKED_DARK,
            "h": COOKED_LIGHT,
            "g": STEAM,
            "G": STEAM,
        }
    else:
        palette = {
            "O": BERRY_EDGE,
            "R": BERRY,
            "r": BERRY_DARK,
            "h": BERRY_LIGHT,
            "g": GRASS,
            "G": GRASS_LIGHT,
        }
    return stamp(floor(), BERRIES, palette)


GRASS_PALETTE = {"g": LEAF_DARK, "G": LEAF, "L": GRASS_LIGHT}

STONE_PALETTE = {"O": OUTLINE, "L": STONE_LIGHT, "s": STONE, "S": STONE_DARK}


# --- sheet -----------------------------------------------------------------


# --- mutiny ----------------------------------------------------------------

# The crew's colors, in the order of the CREW_COLORS symbols they draw.
CREW_COLORS = [
    "e5383f",  # red
    "f08a24",  # orange
    "f2d13c",  # yellow
    "3fae4a",  # green
    "3fd6e8",  # cyan
    "3a78ff",  # blue
    "9d4edd",  # purple
    "ff8ccf",  # pink
    "e8ecf4",  # white
    "8a5a32",  # brown
]

WHITE = hex_color("ffffff")


def rotate(art: list[str]) -> list[str]:
    """`art` turned a quarter turn clockwise: what stood up lies on its side."""
    return ["".join(art[TILE - 1 - x][y] for x in range(TILE)) for y in range(TILE)]


def crew_palette(color: Color) -> dict[str, Color]:
    return {
        "O": OUTLINE,
        "W": color,
        "w": scale(color, 0.7),
        "h": mix(color, WHITE, 0.5),
        "E": EYE,
    }


def crew(color: Color) -> Sprite:
    """The blank agent token in a crew member's color, which is all that
    tells one from another."""
    return stamp(floor(), AGENT, crew_palette(color))


def corpse(color: Color) -> Sprite:
    """A crew member on its side, its color gone dull."""
    return stamp(floor(), rotate(AGENT), crew_palette(mix(color, FLOOR, 0.4)))


# A console with one big button. `R` is the ring round the button and `B` the
# button itself, which is all that changes between idle, lit and pressed.
CHORE_BUTTON = check(
    [
        "............",
        "..OOOOOOOO..",
        ".OLSSSSSSsO.",
        ".OSRRRRRRsO.",
        ".OSRhBBBRsO.",
        ".OSRBBBBRsO.",
        ".OSRBBBbRsO.",
        ".OSRBbbbRsO.",
        ".OSRRRRRRsO.",
        ".OSsssssssO.",
        "..OOOOOOOO..",
        "............",
    ],
    "chore button",
)


def chore_button(button: Color, ring: Color) -> Sprite:
    return stamp(
        floor(),
        CHORE_BUTTON,
        {
            "O": OUTLINE,
            "L": IRON_LIGHT,
            "S": IRON,
            "s": STONE_DARK,
            "R": ring,
            "B": button,
            "b": scale(button, 0.7),
            "h": mix(button, WHITE, 0.5),
        },
    )


# The meeting button: a red dome on a hazard-striped plinth.
MEETING_BUTTON = check(
    [
        "............",
        "..OOOOOOOO..",
        ".OYKYKYKYKO.",
        ".OKOOOOOOYO.",
        ".OYOhRRROKO.",
        ".OKORRRROYO.",
        ".OYORRRrOKO.",
        ".OKORrrrOYO.",
        ".OYOOOOOOKO.",
        ".OKYKYKYKYO.",
        "..OOOOOOOO..",
        "............",
    ],
    "meeting button",
)


def meeting_button(live: bool) -> Sprite:
    """Bright when the viewer can call a vote with it, dull when not."""
    dim = 1.0 if live else 0.4
    return stamp(
        floor(),
        MEETING_BUTTON,
        {
            "O": OUTLINE,
            "Y": scale(GOLD, dim),
            "K": CHAR,
            "R": scale(HEART, dim),
            "r": scale(HEART_DARK, dim),
            "h": scale(HEART_LIGHT, dim),
        },
    )


# A locker with a slatted door, for a traitor to hide in. `V` is the slat at
# eye height, dark whether or not anyone is behind it.
LOCKER = check(
    [
        "............",
        "..OOOOOOOO..",
        "..OLSSSSsO..",
        "..OSOOOOsO..",
        "..OSSSSSsO..",
        "..OSVOOVsO..",
        "..OSSSSSsO..",
        "..OSOOOOsO..",
        "..OSSSSSsO..",
        "..OSSSSLsO..",
        "..OSSSSSsO..",
        "..OOOOOOOO..",
    ],
    "locker",
)


def locker() -> Sprite:
    return stamp(
        floor(),
        LOCKER,
        {
            "O": OUTLINE,
            "L": IRON_LIGHT,
            "S": IRON,
            "s": STONE_DARK,
            "V": OUTLINE,
        },
    )


# A key on the vote room's board, in the color of the crew member it votes
# to kick.
VOTE_KEY = check(
    [
        "............",
        ".OOOOOOOOOO.",
        ".OhhCCCCCCO.",
        ".OhCCCCCCCO.",
        ".OCCCCCCCCO.",
        ".OCCCCCCCCO.",
        ".OCCCCCCCcO.",
        ".OCCCCCCccO.",
        ".OCcccccccO.",
        ".OOOOOOOOOO.",
        "............",
        "............",
    ],
    "vote key",
)

# The same key in grey, marked with chevrons: skip.
SKIP_KEY = check(
    [
        "............",
        ".OOOOOOOOOO.",
        ".OCCCCCCCCO.",
        ".OCWCCWCCCO.",
        ".OCCWCCWCCO.",
        ".OCCCWCCWCO.",
        ".OCCWCCWCCO.",
        ".OCWCCWCCcO.",
        ".OCCCCCCccO.",
        ".OOOOOOOOOO.",
        "............",
        "............",
    ],
    "skip key",
)


def vote_key(art: list[str], color: Color) -> Sprite:
    return stamp(
        blank(UI),
        art,
        {
            "O": UI_DIGIT_SHADOW,
            "C": color,
            "c": scale(color, 0.7),
            "h": mix(color, WHITE, 0.5),
            "W": UI_DIGIT,
        },
    )


# Band labels. A shield is a role: green and ticked for the loyal, red and
# scowling for a traitor.
ROLE_CREW = check(
    [
        "............",
        "..OOOOOOOO..",
        ".OCCCCCCCCO.",
        ".OCCCCCCWCO.",
        ".OCCCCCWWCO.",
        ".OCWCCWWCCO.",
        ".OCWWWWCCCO.",
        "..OCWWCCCO..",
        "..OCCCCCCO..",
        "...OCCCCO...",
        "....OOOO....",
        "............",
    ],
    "role crew",
)

ROLE_TRAITOR = check(
    [
        "............",
        "..OOOOOOOO..",
        ".OCCCCCCCCO.",
        ".OWWCCCCWWO.",
        ".OCWWCCWWCO.",
        ".OCCWCCWCCO.",
        ".OCCCCCCCCO.",
        "..OCCCCCCO..",
        "..OCCCCCCO..",
        "...OCCCCO...",
        "....OOOO....",
        "............",
    ],
    "role traitor",
)

# In front of a count of the dead: bone for the loyal, red for traitors.
SKULL = check(
    [
        "............",
        "...OOOOOO...",
        "..OCCCCCCO..",
        ".OCCCCCCCCO.",
        ".OCOOCCOOCO.",
        ".OCOOCCOOCO.",
        ".OCCCOOCCCO.",
        "..OCCCCCCO..",
        "..OCOCCOCO..",
        "..OCOCCOCO..",
        "...OOOOOO...",
        "............",
    ],
    "skull",
)

# A lit button, in front of the presses the crew still owe.
CHORES_ICON = check(
    [
        "............",
        "............",
        "..OOOOOOOO..",
        "..OhCCCCCO..",
        "..OCCCCCCO..",
        "..OCCCCCCO..",
        "..OCCCCCcO..",
        "..OCCCCccO..",
        "..OccccccO..",
        "..OOOOOOOO..",
        "............",
        "............",
    ],
    "chores icon",
)

# A burst, in front of a traitor's attack cooldown.
ATTACK_ICON = check(
    [
        "............",
        ".....OO.....",
        ".O..OCCO..O.",
        ".OOOOCCOOOO.",
        "..OCCCCCCO..",
        ".OOCCWWCCOO.",
        ".OOCCWWCCOO.",
        "..OCCCCCCO..",
        ".OOOOCCOOOO.",
        ".O..OCCO..O.",
        ".....OO.....",
        "............",
    ],
    "attack icon",
)

# A ballot going into a box, in front of the steps a vote has left.
VOTE_ICON = check(
    [
        "............",
        "....OOOO....",
        "....OWWO....",
        "....OWWO....",
        ".OOOOWWOOOO.",
        ".OCCOOOOCCO.",
        ".OCCCCCCCCO.",
        ".OCCCCCCCCO.",
        ".OCCCCCCCCO.",
        ".OCCCCCCccO.",
        ".OOOOOOOOOO.",
        "............",
    ],
    "vote icon",
)

# A megaphone, on the vote room's board behind the count of whoever called
# the vote.
CALLER_ICON = check(
    [
        "............",
        "......OOO...",
        "....OOCCO...",
        ".OOOCCCCO.W.",
        ".OCCCCCCO...",
        ".OCCCCCCO.WW",
        ".OCCCCCCO...",
        ".OOOCCCCO.W.",
        "..OcOOCCO...",
        "..OcO.OOO...",
        "..OOO.......",
        "............",
    ],
    "caller icon",
)


# The way to a crew member's next chore. The other six arrows are these two
# turned by quarters.
ARROW_UP = check(
    [
        "............",
        ".....OO.....",
        "....OCCO....",
        "...OCCCCO...",
        "..OCCCCCCO..",
        ".OCCCCCCCCO.",
        ".OOOOCCOOOO.",
        "....OCCO....",
        "....OCCO....",
        "....OCCO....",
        "....OOOO....",
        "............",
    ],
    "arrow up",
)
ARROW_UP_RIGHT = check(
    [
        "............",
        "...OOOOOOOO.",
        "...OCCCCCCO.",
        "....OCCCCCO.",
        ".....OCCCCO.",
        "....OCCCCCO.",
        "...OCCCOCCO.",
        "..OCCCO.OCO.",
        ".OCCCO...OO.",
        ".OCCO.......",
        ".OOO........",
        "............",
    ],
    "arrow up right",
)


def arrows() -> list[Sprite]:
    """The eight arrows, clockwise from up as `UI_ARROWS` lists them."""
    sprites = []
    straight, diagonal = ARROW_UP, ARROW_UP_RIGHT
    for _ in range(4):
        sprites += [label(straight, GOLD), label(diagonal, GOLD)]
        straight, diagonal = rotate(straight), rotate(diagonal)
    return sprites


def label(art: list[str], color: Color = UI_DIGIT) -> Sprite:
    return stamp(
        blank(UI),
        art,
        {
            "O": UI_DIGIT_SHADOW,
            "C": color,
            "c": scale(color, 0.7),
            "h": mix(color, WHITE, 0.5),
            "W": UI_DIGIT,
        },
    )


CHORE_IDLE = hex_color("4b5568")
CHORE_PRESSED = hex_color("6fd26a")


def mutiny_rows() -> list[list[Sprite]]:
    colors = [hex_color(color) for color in CREW_COLORS]
    return [
        [*(crew(color) for color in colors), locker()],
        [*(corpse(color) for color in colors), vote_key(SKIP_KEY, STONE)],
        [
            *(vote_key(VOTE_KEY, color) for color in colors),
            meeting_button(live=True),
            meeting_button(live=False),
        ],
        [
            chore_button(CHORE_IDLE, OUTLINE),
            chore_button(GOLD, GOLD_DARK),
            chore_button(CHORE_PRESSED, LEAF_DARK),
            label(ROLE_CREW, GRASS),
            label(ROLE_TRAITOR, HEART),
            label(SKULL, BONE),
            label(SKULL, HEART),
            label(CHORES_ICON, GOLD),
            label(ATTACK_ICON, HEART),
            label(VOTE_ICON, TEAM_BLUE),
            label(CALLER_ICON, GOLD),
        ],
        arrows(),
    ]


def build_sheet() -> list[list[Sprite]]:
    terrain = [
        ui(),
        mask(),
        floor(),
        wall(),
        dirt(),
        water(),
        floor(),
        floor(),
        decor(DECOR_GRASS, {"g": GRASS_DIM, "l": GRASS_DIM_LIGHT}),
        decor(DECOR_PEBBLES, {"l": hex_color("4a5060"), "s": hex_color("323641")}),
        decor(DECOR_CRACKS, {"c": hex_color("0f1116")}),
        decor(DECOR_MOSS, {"g": GRASS_DIM, "m": GRASS_DIM_LIGHT}),
    ]
    items = [
        stamp(floor(), CHEST_LOCKED, CHEST_PALETTE),
        stamp(floor(), CHEST_OPEN, CHEST_PALETTE),
        stamp(floor(), APPLE, APPLE_PALETTE),
        stamp(
            floor(),
            BOLT,
            {"O": OUTLINE, "Y": GOLD, "W": SPARKLE},
        ),
        banner(TEAM_NEUTRAL),
        banner(TEAM_RED),
        banner(TEAM_BLUE),
        stamp(floor(), AGENT, AGENT_PALETTE),
        stamp(floor(), RABBIT, RABBIT_PALETTE),
        stamp(floor(), TURTLE, TURTLE_PALETTE),
        # Lush grass is terrain, but row 0 is full.
        decor(GRASS_TILE, {"g": GRASS, "l": GRASS_LIGHT}),
        # A survival item, but the survival rows are full.
        stamp(floor(), IRON_ORE_ITEM, {**IRON_PALETTE, "O": OUTLINE}),
    ]

    def team_row(team: Color) -> list[Sprite]:
        knights = [
            soldier(KNIGHT, team, direction, wounded)
            for direction in range(4)
            for wounded in (True, False)
        ]
        archers = [soldier(ARCHER, team, direction, False) for direction in range(4)]
        return knights + archers

    # The digits leave two slots free, which the survival stat labels fill.
    digits = [
        *(digit(value) for value in range(10)),
        stamp(
            blank(UI),
            HEART_ICON,
            {"O": OUTLINE, "R": HEART, "r": HEART_DARK, "h": HEART_LIGHT},
        ),
        stamp(
            blank(UI),
            DRUMSTICK,
            {"O": OUTLINE, "M": MEAT, "m": MEAT_DARK, "h": MEAT_LIGHT, "B": BONE},
        ),
    ]
    pacman_row = [
        pellet(),
        power_pellet(),
        *(pacman(direction) for direction in range(4)),
        *(ghost(hex_color(c)) for c in GHOST_COLORS.values()),
        stamp(
            floor(),
            GHOST_SCARED,
            {"O": OUTLINE, "G": GHOST_FRIGHTENED, "F": GHOST_FRIGHTENED_FACE},
        ),
        stamp(floor(), GHOST_EYES, {"W": GHOST_EYE, "P": GHOST_PUPIL}),
    ]

    survival_row = [
        stamp(
            floor(),
            FIRE,
            {
                "y": FLAME_DEEP,
                "Y": FLAME,
                "W": FLAME_CORE,
                "r": EMBER,
                "T": WOOD,
                "t": WOOD_DARK,
            },
        ),
        *(
            facing_pip(stamp(floor(), AGENT, AGENT_PALETTE), direction, GOLD_LIGHT)
            for direction in range(4)
        ),
        stamp(floor(), ROCK, STONE_PALETTE),
        stamp(floor(), STICK, {"l": WOOD_LIGHT, "w": WOOD}),
        stamp(
            floor(),
            LOG,
            {
                "O": OUTLINE,
                "l": WOOD_LIGHT,
                "w": WOOD,
                "d": WOOD_DARK,
                "e": hex_color("d8b07a"),
                "k": WOOD,
            },
        ),
        stamp(
            floor(),
            GRASS_BUNDLE,
            {"s": STRAW_LIGHT, "S": STRAW, "O": OUTLINE, "k": LEATHER},
        ),
        stamp(floor(), STONE_AXE, {**STONE_PALETTE, "w": WOOD, "l": WOOD_LIGHT}),
        stamp(
            floor(),
            FIRE_OUT,
            {"a": ASH_LIGHT, "A": ASH, "e": EMBER, "C": CHAR, "c": WOOD_DARK},
        ),
        stamp(floor(), TREE, TREE_PALETTE),
    ]
    plants_row = [
        bush(ripe=True),
        bush(ripe=False),
        berries(cooked=False),
        berries(cooked=True),
        stamp(
            floor(),
            CAMPFIRE_KIT,
            {
                "T": WOOD,
                "t": WOOD_DARK,
                "l": WOOD_LIGHT,
                **{k: v for k, v in STONE_PALETTE.items() if k != "s"},
                "s": STONE,
            },
        ),
        stamp(floor(), TALL_GRASS, {**GRASS_PALETTE, "s": STRAW_LIGHT, "S": STRAW}),
        stamp(floor(), CUT_GRASS, {**GRASS_PALETTE, "s": STRAW_LIGHT}),
        stamp(
            floor(),
            PORTAL_ART,
            {
                "O": PORTAL_EDGE,
                "p": PORTAL_DARK,
                "P": PORTAL,
                "L": PORTAL_LIGHT,
                "c": PORTAL_CORE,
                "W": PORTAL_SPARK,
            },
        ),
        stamp(
            floor(),
            APPLE_TREE,
            {
                **TREE_PALETTE,
                "R": APPLE_PALETTE["R"],
                "r": APPLE_PALETTE["r"],
                "w": APPLE_PALETTE["w"],
            },
        ),
        stamp(
            floor(),
            THORN_BUSH,
            {"b": THORN_CANE, "t": THORN, "G": LEAF_DARK, "g": LEAF_EDGE},
        ),
        stamp(floor(), STONE_PICKAXE, {**STONE_PALETTE, "w": WOOD, "l": WOOD_LIGHT}),
        iron_ore(),
    ]
    # Survival's third row, after mutiny's so no earlier slot moves.
    smelting_row = [
        stamp(
            floor(),
            FURNACE,
            {
                **STONE_PALETTE,
                "y": FLAME_DEEP,
                "Y": FLAME,
                "W": FLAME_CORE,
                "r": EMBER,
            },
        ),
        stamp(
            floor(),
            FURNACE,
            {**STONE_PALETTE, "y": CHAR, "Y": CHAR, "W": CHAR, "r": ASH},
        ),
        stamp(floor(), FURNACE_KIT, STONE_PALETTE),
        stamp(floor(), IRON_BAR, {**IRON_PALETTE, "O": OUTLINE}),
    ]

    return [
        terrain,
        items,
        team_row(TEAM_RED),
        team_row(TEAM_BLUE),
        digits,
        pacman_row,
        survival_row,
        plants_row,
        *mutiny_rows(),
        smelting_row,
    ]


def rasterize(rows: list[list[Sprite]], zoom: int = 1) -> tuple[int, int, bytes]:
    stride = TILE + PAD
    width = (COLS * stride + PAD) * zoom
    height = (len(rows) * stride + PAD) * zoom
    # Transparent border and separators; the renderers never sample them.
    pixels = bytearray(width * height * 4)
    for row_index, row in enumerate(rows):
        assert len(row) <= COLS, f"row {row_index} overflows {COLS} columns"
        for col_index, sprite in enumerate(row):
            ox = col_index * stride + PAD
            oy = row_index * stride + PAD
            for y in range(TILE):
                for x in range(TILE):
                    r, g, b = sprite[y][x]
                    for zy in range(zoom):
                        for zx in range(zoom):
                            px = (ox + x) * zoom + zx
                            py = (oy + y) * zoom + zy
                            i = (py * width + px) * 4
                            pixels[i : i + 4] = bytes((r, g, b, 255))
    return width, height, bytes(pixels)


def encode_png(width: int, height: int, rgba: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(
        b"\x00" + rgba[y * width * 4 : (y + 1) * width * 4] for y in range(height)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--preview", type=Path, nargs="?", const=Path("tileset_preview.png")
    )
    args = parser.parse_args()

    sheet = build_sheet()
    png = encode_png(*rasterize(sheet))
    for path in OUTPUTS:
        path.write_bytes(png)
        print(f"wrote {path.relative_to(ROOT)} ({len(png)} bytes)")
    if args.preview:
        args.preview.write_bytes(encode_png(*rasterize(sheet, zoom=8)))
        print(f"wrote {args.preview}")


if __name__ == "__main__":
    main()
