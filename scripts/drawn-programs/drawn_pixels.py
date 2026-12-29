#!/usr/bin/env python3
"""Draw fragment functions whose pixels work by quads, with the texels, the depths and the counts a model gives.

A fragment function keeps four words a pixel. Beside arithmetic, branches, switches and loops, some of which
some pixels of a quad leave first, it samples textures at the level the quad's own places give, with a bias
or a sampler's clamp; samples and reads them at a level, a gradient or a place of the pixel's own; takes
derivatives; leaves pixels by `discard_fragment` and goes on with the rest; counts in a buffer; reads what
the target holds; and writes one to three targets and now and then a depth. A pass draws three rectangles of
whole pixels over one another, each a draw, so that many quads are covered in part.

What holds in every function, so that each word has one answer: what needs the whole quad stands where all of
its pixels come; a level the quad gives is a whole one; a texture is filtered by the nearest texel, a quarter
of a texel or more from where two meet; a derivative is of a sum of one number a column and one a row,
so it is the same by either rule; and a buffer is counted in before any pixel is left. A loop runs three times
at most, by a bound in its text.

The conformance cases `pixels-drawn-by-lot` run the fixtures `shader_programs/drawn_pixels*` by the rows this
script writes into `fixture-draws.jsonl`.

Usage:
  drawn_pixels.py SEED COUNT [--rows|--texels]   print a module of COUNT functions, their rows, or what each
                                                 leaves
  drawn_pixels.py --fixtures                     rewrite the committed fixtures and rows
  drawn_pixels.py --check                        fail where one is not so written
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampled_textures import addressed, mix  # noqa: E402
from simd_flow import NAMES, Block, Branch, Lot, Set, condition, drawn, number  # noqa: E402
from stage_links import main  # noqa: E402
from walked_structures import WRAP  # noqa: E402

COUNT, SIDE = 13, 16
NAME = "drawn_pixels"
CASES = {"pixels-drawn-by-lot": NAME, "pixels-drawn-by-lot-without-optimization": f"{NAME}_o0"}
# The textures of the rows: type, layers, format and the type a function takes; all of 8 by 8 and four levels.
TEXTURES = [("2d", 1, "r32_uint", "uint"), ("2d_array", 2, "r32_float", "float"), ("2d", 1, "rgba16_float", "half")]
WIDE, LEVELS = 8, 4
MODES = ["repeat", "clamp_to_edge", "mirrored_repeat"]


def texel(at, level, layer, x, y, channel=0):
    return 1 + (x * 73 + y * 179 + layer * 419 + level * 547 + channel * 911 + at * 101 + x * y * 31) % 2039


class Quad:
    """The four pixels of a quad: the words of each, which of them are covered, and what they count."""

    def __init__(self, x, y, tag, covered, held, counts):
        self.x, self.y, self.tag = x, y, tag
        self.covered, self.counts = covered, counts
        self.words = {}
        for lane in range(4):
            px, py = x + (lane & 1), y + (lane >> 1)
            words = {"a": px * 0x9E3779B9 & WRAP, "b": py * 7 + tag, "c": (px ^ py) + 3, "d": tag, "lane": lane}
            words |= {"x": px, "y": py, "tag": tag}
            if held:
                words["a"] ^= held.get((px, py), [0])[0]
            self.words[lane] = words


class Taken:
    """A word takes a texel by a sample at a level or a gradient of the pixel's own, or by a read."""

    def __init__(self, lot):
        self.at = lot.randrange(len(TEXTURES))
        self.kind, layers, _, self.ty = TEXTURES[self.at]
        self.into, self.how = lot.choice(NAMES), lot.choice(["level", "gradient", "read"])
        (self.u, self.of_u), (self.v, self.of_v), (self.w, self.of_w) = (number(lot) for _ in range(3))
        self.runs, self.level = lot.random() < 0.5, lot.randrange(LEVELS)
        self.layers, self.mode = layers, lot.choice(MODES)

    def lines(self):
        layer = f", {self.w} >> 8 & 1u" if self.layers > 1 else ""
        level = f"({self.w} >> 4) % {LEVELS}u" if self.runs else f"{self.level}u"
        size = f"({WIDE}u >> {level})" if not self.runs else f"({WIDE}u >> ({level}))"
        if self.how == "read":
            got = f"t{self.at}.read(uint2({self.u}, {self.v}) % {size}{layer}, {level})"
        else:
            place = f"(float2(int2(uint2({self.u}, {self.v}) & 15u) - 4) + 0.5f) / float({size})"
            by = f"level(float({level}))"
            if self.how == "gradient":
                step = f"float(1u << {level})" if not self.runs else f"float(1u << ({level}))"
                by = f"gradient2d(float2({step} / {WIDE}.0f, 0.0f), float2(0.0f, {step} / {WIDE}.0f))"
            sampler = f"sampler(filter::nearest, mip_filter::nearest, address::{self.mode})"
            got = f"t{self.at}.sample({sampler}, {place}{layer}, {by})"
        return [f"{self.into} = {self.into} * 5u + uint({got}.x);"]

    def run(self, groups, active):
        for group, lanes in zip(groups, active):
            for lane in lanes:
                words = group.words[lane]
                u, v, w = self.of_u(words), self.of_v(words), self.of_w(words)
                level = (w >> 4) % LEVELS if self.runs else self.level
                side, layer = WIDE >> level, (w >> 8 & 1) * (self.layers > 1)
                if self.how == "read":
                    x, y = u % side, v % side
                else:
                    x, y = (addressed(self.mode, (one & 15) - 4, side) for one in (u, v))
                words[self.into] = (words[self.into] * 5 + texel(self.at, level, layer, x, y)) & WRAP


class Implied:
    """A word takes a texel of the level the quad's places give, or that level's number."""

    def __init__(self, lot):
        self.at = lot.randrange(len(TEXTURES))
        self.kind, layers, _, self.ty = TEXTURES[self.at]
        self.into, self.power, self.bias = lot.choice(NAMES), lot.randrange(3), lot.choice([None, None, 0, 1])
        self.moves, self.turned = [lot.randrange(8), lot.randrange(8)], lot.random() < 0.3
        self.layers, self.mode = layers, lot.choice(MODES)
        self.clamp = sorted(lot.randrange(LEVELS) for _ in range(2)) if lot.random() < 0.3 else None
        if self.clamp:
            self.clamp[1] = max(self.clamp[1], self.power)
        self.asked = self.bias is None and lot.random() < 0.3

    def lines(self):
        step = 1 << self.power
        axes = "at.yx" if self.turned else "at.xy"
        moved = f"uint2({self.moves[0]}u, {self.moves[1]}u)"
        place = f"(float2({axes} * {step}u + {moved} * {step}u) + {step / 2}f) / {WIDE}.0f"
        clamp = f", lod_clamp({self.clamp[0]}.0f, {self.clamp[1]}.0f)" if self.clamp else ""
        sampler = f"sampler(filter::nearest, mip_filter::nearest, address::{self.mode}{clamp})"
        if self.asked:
            got = f"round(t{self.at}.calculate_clamped_lod({sampler}, {place}))"
        else:
            layer = ", at.x & 1u" if self.layers > 1 else ""
            by = f", bias({self.bias}.0f)" if self.bias is not None else ""
            got = f"t{self.at}.sample({sampler}, {place}{layer}{by}).x"
        return [f"{self.into} = {self.into} * 5u + uint({got});"]

    def run(self, groups, active):
        low, high = self.clamp or (0, LEVELS - 1)
        level = min(max(self.power + (self.bias or 0), low), high)
        for group in groups:
            for words in group.words.values():
                got = level
                if not self.asked:
                    places = (words["y"], words["x"]) if self.turned else (words["x"], words["y"])
                    halves = [((one + by) * 2 + 1 << self.power) >> 1 + level for one, by in zip(places, self.moves)]
                    x, y = (addressed(self.mode, one, WIDE >> level) for one in halves)
                    got = texel(self.at, level, (words["x"] & 1) * (self.layers > 1), x, y)
                words[self.into] = (words[self.into] * 5 + got) & WRAP


class Slope:
    """A word takes a derivative."""

    def __init__(self, lot):
        self.into, self.by = lot.choice(NAMES), lot.choice(["dfdx", "dfdy", "fwidth"])
        self.of = [lot.randrange(1, 1 << 12) for _ in range(2)]

    def lines(self):
        parts = " + ".join(f"float(mix(at.{one} + {of}u) & 255u)" for one, of in zip("xy", self.of))
        return [f"{self.into} = {self.into} * 5u + uint(int({self.by}({parts})));"]

    def run(self, groups, active):
        for group in groups:
            x, y = ((mix(at + 1 + of) & 255) - (mix(at + of) & 255) for at, of in zip((group.x, group.y), self.of))
            got = {"dfdx": x, "dfdy": y, "fwidth": abs(x) + abs(y)}[self.by]
            for words in group.words.values():
                words[self.into] = (words[self.into] * 5 + got) & WRAP


class Left:
    """Some pixels are left."""

    def __init__(self, lot):
        self.text, self.test = condition(lot)

    def lines(self):
        return [f"if ({self.text}) {{ discard_fragment(); }}"]

    def run(self, groups, active):
        for group, lanes in zip(groups, active):
            group.covered = group.covered - {lane for lane in lanes if self.test(group.words[lane])}


class Counted:
    """Each pixel adds a number to its own place of the buffer."""

    def __init__(self, lot):
        self.text, self.value = number(lot)

    def lines(self):
        place = f"&counts[at.y * {SIDE}u + at.x]"
        return [f"atomic_fetch_add_explicit({place}, {self.text}, memory_order_relaxed);"]

    def run(self, groups, active):
        for group, lanes in zip(groups, active):
            for lane in lanes & group.covered:
                words = group.words[lane]
                place = words["y"] * SIDE + words["x"]
                group.counts[place] = (group.counts[place] + self.value(words)) & WRAP


class Even(Branch):
    """A branch the pixels of a quad take together, which may hold what needs them all."""

    def __init__(self, lot, deep):
        self.by, self.bit = lot.randrange(1, 32), lot.randrange(3)
        self.text = f"((at.x >> 1) * {self.by}u + (at.y >> 1) + tag >> {self.bit}u & 1u) != 0"
        self.test = lambda words: ((words["x"] >> 1) * self.by + (words["y"] >> 1) + words["tag"]) >> self.bit & 1 != 0
        self.yes = together(lot, deep + 1, lot.randrange(1, 4))
        self.no = together(lot, deep + 1, lot.randrange(1, 4) if lot.random() < 0.6 else 0)

    def run(self, groups, active):
        for take, block in ((True, self.yes), (False, self.no)):
            some = [k for k, group in enumerate(groups) if self.test(group.words[0]) == take]
            block.run([groups[k] for k in some], [active[k] for k in some])


def together(lot, deep, count):
    """Statements where all pixels of a quad come."""
    out = Block()
    for _ in range(count):
        ways = [Implied] * 4 + [Slope] * 2 + [Left] + [None] * 4
        ways += [Counted] * (not lot.gone) + [Even] * (deep < 2)
        way = lot.choice(ways)
        if way is None:
            out += drawn(lot, 1, 1)
        else:
            lot.gone |= way is Left
            out.append(way(lot, deep) if way is Even else way(lot))
    return out


class Function:
    """A drawn fragment function, its row, and the model of what its pass leaves."""

    def __init__(self, lot, at):
        self.name, self.at, lot.gone = f"pixel_{at}", at, False
        self.places = sorted(lot.sample(range(4), lot.randrange(1, 4)))
        self.clears = [[lot.randrange(1000) for _ in range(4)] for _ in self.places]
        self.turned = [lot.randrange(4) for _ in self.places]
        self.held = lot.random() < 0.3
        self.depth = lot.choice(["less", "greater_equal"]) if lot.random() < 0.4 else None
        self.draws = []
        for tag in range(3):
            x, y = (sorted(lot.sample(range(SIDE + 1), 2)) for _ in range(2))
            if x[1] - x[0] < 5 or y[1] - y[0] < 5:
                x, y = [lot.randrange(4), SIDE - lot.randrange(4)], [lot.randrange(4), SIDE - lot.randrange(4)]
            self.draws.append((x[0], y[0], x[1], y[1], tag * 5 + lot.randrange(5)))
        self.body = together(lot, 0, lot.randrange(8, 14))
        # A function that counts nowhere counts its pixels, for Metal's validation takes no binding unused.
        self.body.insert(0, Counted(lot))

    def text(self):
        arguments = ["Sent sent [[stage_in]]", "device atomic_uint *counts [[buffer(1)]]"]
        body = "\n".join(self.body.lines())
        for k, (kind, _, _, ty) in enumerate(TEXTURES):
            if re.search(rf"\bt{k}\.", body):
                arguments.append(f"texture{kind}<{ty}> t{k} [[texture({k})]]")
        if self.held:
            arguments.append(f"uint4 was [[color({self.places[0]})]]")
        members = [f"    uint4 c{at} [[color({at})]];" for at in self.places]
        members += ["    float depth [[depth(any)]];"] * bool(self.depth)
        held = " ^ was.x" * self.held
        start = [
            "    uint2 at = uint2(sent.position.xy);",
            "    uint tag = sent.tag, lane = (at.y & 1u) * 2u + (at.x & 1u);",
            f"    uint a = at.x * 0x9e3779b9u{held}, b = at.y * 7u + tag, c = (at.x ^ at.y) + 3u, d = tag;",
        ]
        out = []
        for place, turned in zip(self.places, self.turned):
            out.append(", ".join(NAMES[(k + turned) & 3] for k in range(4)))
        ends = [f"uint4({one})" for one in out] + ["float(d & 4095u) / 4096.0f"] * bool(self.depth)
        text = "\n".join(
            [
                f"struct {self.name}_told {{",
                *members,
                "};",
                "",
                f"fragment {self.name}_told {self.name}({(',' + chr(10) + '    ').join(arguments)}) {{",
                *start,
                body,
                f"    return {{{', '.join(ends)}}};",
                "}",
            ]
        )
        names = {name: f"k{at}" for at, name in enumerate(dict.fromkeys(re.findall(r"\bk\d+\b", text)))}
        self.used = [k for k in range(len(TEXTURES)) if re.search(rf"\bt{k}\.", body)]
        return re.sub(r"\bk\d+\b", lambda found: names[found[0]], text)

    def left(self):
        """What the pass leaves: each target's texels, the depths and the counts."""
        colours = [{} for _ in self.places]
        for texels, clear in zip(colours, self.clears):
            texels.update({(x, y): clear for y in range(SIDE) for x in range(SIDE)})
        depths, counts = {(x, y): 0.5 for y in range(SIDE) for x in range(SIDE)}, [0] * (SIDE * SIDE)
        for x0, y0, x1, y1, tag in self.draws:
            quads = []
            for y in range(y0 & ~1, y1, 2):
                for x in range(x0 & ~1, x1, 2):
                    lanes = {k for k in range(4) if x0 <= x + (k & 1) < x1 and y0 <= y + (k >> 1) < y1}
                    quads.append(Quad(x, y, tag, lanes, colours[0] if self.held else None, counts))
            self.body.run(quads, [set(range(4)) for _ in quads])
            for quad in quads:
                for lane in quad.covered:
                    words = quad.words[lane]
                    place = (words["x"], words["y"])
                    if self.depth:
                        depth = (words["d"] & 4095) / 4096
                        if (depth < depths[place]) != (self.depth == "less"):
                            continue
                        depths[place] = depth
                    for texels, turned in zip(colours, self.turned):
                        texels[place] = [words[NAMES[(k + turned) & 3]] for k in range(4)]
        return colours, depths if self.depth else None, counts

    def row(self, case, fixture):
        self.text()
        textures = []
        for k in self.used:
            kind, layers, form, _ = TEXTURES[k]
            channels, held = 4 if form.startswith("rgba") else 1, []
            for level in range(LEVELS):
                side = WIDE >> level
                for layer in range(layers):
                    held += [
                        texel(k, level, layer, x, y, c)
                        for y in range(side)
                        for x in range(side)
                        for c in range(channels)
                    ]
            texture = {"binding": k, "texture_type": kind.replace("2d", "d2"), "mip_levels": LEVELS, "format": form}
            size = [WIDE, WIDE, layers]
            numbers = {"uint": "u32", "float": "f32", "half": "f16"}[TEXTURES[k][3]]
            textures.append({**texture, "dimensions": size, numbers: held})
        fragment = {"entry": self.name}
        zeros = [{"times": SIDE * SIDE, "of": [0]}]
        counts = {"binding": 1, "name": "counts", "u32": zeros, "answer": True}
        draws = []
        for at, rect in enumerate(self.draws):
            buffers = [counts if at == 0 else {"binding": 1, "same": "counts"}]
            draw = {
                "vertex": {"entry": "sends", "buffers": [{"binding": 0, "u32": [*rect]}]},
                "fragment": {**fragment, "buffers": buffers, **({"textures": textures} if textures else {})},
                "vertex_count": 6,
            }
            if self.depth:
                draw["state"] = {"depth_compare": self.depth, "depth_write": True}
            draws.append(draw)
        row = {"case": case, "fixture": f"shader_programs/{fixture}", "row": f"pixels {self.at}", "size": [SIDE, SIDE]}
        targets = [
            {"index": at, "format": "rgba32_uint", "clear": clear} for at, clear in zip(self.places, self.clears)
        ]
        row["render_targets"] = targets
        if self.depth:
            row["depth"] = {"format": "depth32_float", "clear": 0.5}
        return {**row, "draws": draws}


def functions(seed, count):
    lot = Lot(seed)
    lot.leaves = [Set, Set, Taken]
    return [Function(lot, at) for at in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: fragment functions whose pixels work by quads, drawn by lot by
// scripts/drawn-programs/drawn_pixels.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Sent {
    float4 position [[position]];
    uint tag [[flat]];
};

// A rectangle of whole pixels, from (in[0], in[1]) to (in[2], in[3]), of a target of 16 by 16.
vertex Sent sends(uint v [[vertex_id]], constant uint *in [[buffer(0)]]) {
    uint2 corner = uint2(uint3(0u, 1u, 1u)[v % 3] ^ (v / 3), uint3(0u, 0u, 1u)[v % 3] ^ (v / 3));
    uint2 at = uint2(in[corner.x * 2u], in[corner.y * 2u + 1u]);
    return {float4(float(at.x) / 8.0f - 1.0f, 1.0f - float(at.y) / 8.0f, 0.5f, 1.0f), in[4]};
}

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}
"""


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(one.text() for one in functions(seed, count)) + "\n"
    loops = re.findall(r"\bfor \(uint k\d+ = 0; k\d+ < [23](?: && \(.*\))?; k\d+\+\+\) \{", text)
    assert len(loops) == len(re.findall(r"\b(?:for|while|goto|do)\b", re.sub(r"//.*", "", text))), "a loop unbounded"
    return text


def rows(seed, count, case, fixture):
    return [one.row(case, fixture) for one in functions(seed, count)]


def texels(seed, count):
    """Each function's targets, its depths and its counts."""
    out = []
    for one in functions(seed, count):
        colours, depths, counts = one.left()
        flat = [[word for y in range(SIDE) for x in range(SIDE) for word in held[x, y]] for held in colours]
        out.append([f"pixels {one.at}", flat, list(depths.values()) if depths else None, counts])
    return out


if __name__ == "__main__":
    main(sys.modules[__name__], __doc__)
