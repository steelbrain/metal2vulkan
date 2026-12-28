#!/usr/bin/env python3
"""Draw compute kernels that sample, gather, compare and read textures, with the words a model gives.

A kernel takes one to three textures of the table `TEXTURES`, some of them as an array it picks from, two
samplers of the encoder's and samplers of its own text, of any addressing mode on each axis, border colour,
coordinate space, level filter, level clamp and comparison. Each of its steps works out a place from the
thread's number and the words of a buffer, up to a texture's width outside the texture, takes a texel's
channels there by one of the functions of its type, with an offset or a level or neither, and writes a
word that hashes them.

What holds in every kernel, so that each word has one answer: filters are nearest, and a place lies a
quarter of a texel or more from where two texels meet, a level as far from where two levels do; a place
that is read, and a slice or a face, lies in the texture; a step reads the channels its format has alone;
and every value is a whole number a `half` holds, or a depth of 12 bits. No kernel has a loop.

The conformance cases `textures-sampled-by-lot` run the fixtures `shader_programs/sampled_textures*`.

Usage:
  sampled_textures.py SEED COUNT [--words|--rows]   print a module of COUNT kernels, the words of each, or
                                                    the textures it takes
  sampled_textures.py --fixtures                    rewrite the committed fixtures
  sampled_textures.py --check                       fail where a fixture is not so written
"""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walked_structures import FIXTURES, GIVEN, WRAP  # noqa: E402

SEED, COUNT, THREADS, WORDS = 1, 15, 32, 8


class Texture:
    """A texture of the table: its type and its texels, whose values `texel` works out."""

    def __init__(self, at, kind, taken, channels, size, levels=1, slices=1):
        self.at, self.kind, self.taken, self.channels = at, kind, taken, channels
        self.size, self.levels, self.slices = size, levels, slices
        self.depth, self.cube = kind.startswith("depth"), "cube" in kind
        self.array, self.flat = kind.endswith("_array"), "2d" in kind
        self.whole = taken[0] not in ("float", "half")

    def extent(self, level):
        return [max(1, side >> level) for side in self.size]

    def texel(self, level, layer, place, channel):
        """The value of a channel, as the kernels' words hold it."""
        x, y, z = [*place, 0, 0][:3]
        value = x * 73 + y * 179 + z * 283 + layer * 419 + level * 547 + channel * 911 + self.at * 101 + x * y * 31
        value = 1 + value % (251 if self.at == 13 else 2039)
        return -value if self.taken[0] in ("int", "short") and value & 1 else value


FLOAT, UINT, USHORT, INT = ("float", "half"), ("uint",), ("ushort",), ("int",)
# The suite's case makes the same textures: type, channel types, channels, size, levels and slices.
TEXTURES = [
    Texture(0, "2d", FLOAT, 4, (8, 8), 4),
    Texture(1, "2d", ("float",), 1, (7, 5), 3),
    Texture(2, "2d", USHORT, 4, (16, 4), 3),
    Texture(3, "2d_array", FLOAT, 2, (6, 6), 2, 3),
    Texture(4, "2d_array", INT, 4, (4, 8), 2, 4),
    Texture(5, "3d", FLOAT, 4, (4, 6, 5), 2),
    Texture(6, "cube", FLOAT, 4, (8, 8), 3),
    Texture(7, "cube_array", UINT, 1, (4, 4), 2, 2),
    Texture(8, "1d", ("float",), 1, (9,)),
    Texture(9, "1d_array", FLOAT, 4, (8,), 1, 3),
    Texture(10, "depth2d", ("float",), 1, (8, 6), 3),
    Texture(11, "depth2d_array", ("float",), 1, (4, 4), 1, 3),
    Texture(12, "depthcube", ("float",), 1, (8, 8), 2),
    Texture(13, "2d", USHORT, 4, (5, 3)),
]
AXES = "xyz"
MODES = ["clamp_to_edge", "repeat", "mirrored_repeat", "clamp_to_zero", "clamp_to_border"]
BORDERS = {"transparent_black": (0, 0, 0, 0), "opaque_black": (0, 0, 0, 1), "opaque_white": (1, 1, 1, 1)}
COMPARES = {
    "less": lambda a, b: a < b,
    "less_equal": lambda a, b: a <= b,
    "greater": lambda a, b: a > b,
    "greater_equal": lambda a, b: a >= b,
    "equal": lambda a, b: a == b,
    "not_equal": lambda a, b: a != b,
    "always": lambda a, b: True,
    "never": lambda a, b: False,
}


def mix(x):
    x = ((x ^ x >> 15) * 0x2C1B3CED) & WRAP
    x = ((x ^ x >> 12) * 0x297A2D39) & WRAP
    return x ^ x >> 15


def addressed(mode, place, side):
    """The texel an axis reads at `place`, or None outside the texture."""
    if mode == "repeat":
        return place % side
    if mode == "mirrored_repeat":
        turn = place % (2 * side)
        return turn if turn < side else 2 * side - 1 - turn
    if mode == "clamp_to_edge":
        return min(max(place, 0), side - 1)
    return place if 0 <= place < side else None


class Sampler:
    """A sampler: the encoder's, or one a kernel's text writes."""

    def __init__(self, name, modes, text=None, border=None, reads=(False, None, False, None)):
        self.name, self.modes, self.text, self.border = name, modes, text, border
        self.pixel, self.clamp, self.mips, self.compare = reads

    @staticmethod
    def drawn(lot, name, texture):
        """One for `texture`: a border has a colour only where the texture's numbers are floating."""
        pixel = not (texture.cube or texture.depth) and lot.random() < 0.25
        # A place outside on an axis with a border and on one with a zero has no one colour.
        modes = MODES[:4] if texture.whole or texture.depth or lot.random() < 0.5 else [*MODES[:3], MODES[4]]
        if pixel:
            modes = ["clamp_to_edge", "clamp_to_zero"]
        if texture.depth:
            modes = [mode for mode in modes if mode != "clamp_to_zero"]
        axes = [lot.choice(modes) for _ in range(3)]
        parts = ["filter::nearest"]
        if lot.random() < 0.3:
            axes, parts = [axes[0]] * 3, ["mag_filter::nearest", "min_filter::nearest"]
            parts.append(f"address::{axes[0]}")
        else:
            parts += [f"{axis}_address::{mode}" for axis, mode in zip("str", axes)]
        border = lot.choice(list(BORDERS))
        if "clamp_to_border" in axes:
            parts.append(f"border_color::{border}")
        mips, clamp = not pixel and texture.levels > 1 and lot.random() < 0.7, None
        if mips:
            parts.append("mip_filter::nearest")
            if lot.random() < 0.4:
                least = lot.randrange(0, texture.levels)
                clamp = (least, lot.randrange(least, texture.levels + 1))
                parts.append(f"lod_clamp({clamp[0]}.0f, {clamp[1]}.0f)")
        if pixel:
            parts.append("coord::pixel")
        compare = lot.choice(list(COMPARES)) if texture.depth else None
        if compare:
            parts.append(f"compare_func::{compare}")
        lot.shuffle(parts)
        text = f"constexpr sampler {name}({', '.join(parts)});"
        return Sampler(name, axes, text, border, (pixel, clamp, mips, compare))


class Kernel:
    """A drawn kernel: its text, and the model of each of its steps."""

    def __init__(self, lot, name):
        self.lot, self.name, self.steps, self.lines = lot, name, [], []
        # The suite's own samplers state no third axis, which clamps.
        repeats = ["repeat", "repeat", "clamp_to_edge"]
        self.given = [Sampler("repeats", repeats), Sampler("clamps", ["clamp_to_edge"] * 3)]
        self.scoped, self.own, self.functions = [], [], []
        self.taken, self.bound = [], set()
        for _ in range(lot.randrange(1, 4)):
            texture = lot.choice(TEXTURES)
            alike = [one for one in TEXTURES if one.kind == texture.kind and set(one.taken) & set(texture.taken)]
            number = lot.choice(texture.taken)
            alike = [one for one in alike if number in one.taken]
            listed = lot.sample(alike, 2) if len(alike) > 1 and lot.random() < 0.6 else [texture]
            self.taken.append((listed, number))
        for at in range(WORDS):
            self.step(at)

    def step(self, at):
        lot, count = self.lot, len(self.taken)
        # Each texture has a step, for Metal's validation takes no binding a kernel does not use.
        slot = at if at < count else lot.randrange(count)
        listed, number = self.taken[slot]
        name = f"t{slot}"
        if len(listed) > 1:
            by = lot.randrange(8)
            name, texture = f"{name}[in[{by}] & 1u]", listed[GIVEN[by] & 1]
        else:
            texture = listed[0]
        self.lines.append("{")
        a, b = lot.randrange(1, 1 << 16), lot.randrange(8)
        self.lines.append(f"uint h = mix(i * {a}u + in[{b}]);")
        seed = lambda i: mix((i * a + GIVEN[b]) & WRAP)  # noqa: E731
        functions = [self.sample, self.sample, self.sample, self.read]
        if texture.flat or texture.cube:
            functions.append(self.gather)
        if texture.depth:
            functions += [self.compare, self.compare, self.gather_compare]
        model = lot.choice(functions)(name, texture, number)
        self.lines += [f"out[i * {WORDS}u + {at}u] = word;", "}"]
        self.steps.append(lambda i: model(seed(i)))

    def size(self, name, texture, level, runs):
        """The text of a level's size: asked of the texture, or written."""
        axes = AXES[: len(texture.size)]
        ty = "float" + (str(len(axes)) if len(axes) > 1 else "")
        if self.lot.random() < 0.5 or runs:
            asked = ["width", "height", "depth"][: len(axes)]
            by = f"{level}" if texture.size[1:] else ""
            return f"{ty}({', '.join(f'{name}.get_{one}({by})' for one in asked)})"
        return f"{ty}({', '.join(f'{side}.0f' for side in texture.extent(level))})"

    def level(self, sampler, texture):
        """The level a sample names: its text and the text of the one it reads, with both their models."""
        lot, most = self.lot, texture.levels - 1
        if not sampler.mips:
            named = lot.choice([None, 0]) if most == 0 or sampler.pixel else lot.choice([None, 0, 1])
            return (None if named is None else f"{named}.0f"), "0u", lambda h: 0
        low, high = sampler.clamp or (0, most)
        high = min(high, most)

        def reads(level):
            return min(max(level, low), high)

        if lot.random() < 0.5:
            level = lot.randrange(0, texture.levels)
            near = lot.choice(["", "", " + 0.25f", " - 0.25f"])
            return f"{level}.0f{near}", f"{reads(level)}u", lambda h: reads(level)
        text = f"(h >> 27) % {texture.levels}u"
        return f"float({text})", f"clamp({text}, {low}u, {high}u)", lambda h: reads((h >> 27) % texture.levels)

    def sampler(self, texture):
        if not texture.depth and self.lot.random() < 0.25:
            sampler = self.lot.choice(self.given)
            self.bound.add(self.given.index(sampler))
            return sampler
        name = f"own{len(self.scoped) + len(self.own)}"
        sampler = Sampler.drawn(self.lot, name, texture)
        if self.lot.random() < 0.3:
            self.scoped.append(sampler.text.replace(name, f"{self.name}_{name}", 1))
            sampler.name = f"{self.name}_{name}"
        else:
            self.own.append(sampler.text)
        return sampler

    def layer(self, texture):
        if not texture.array:
            return "", lambda h: 0
        if self.lot.random() < 0.4:
            layer = self.lot.randrange(texture.slices)
            return f", {layer}u", lambda h: layer
        return f", (h >> 24) % {texture.slices}u", lambda h: (h >> 24) % texture.slices

    def place(self, name, texture, sampler, level, reads, offset, corner=False):
        """The coordinate argument of a sample: its text, and the model of the texel it names, an axis at a
        time, before addressing. A gather's place is where four texels meet."""
        runs = not level[:-1].isdigit()
        size = self.size(name, texture, level if runs else int(level[:-1]), runs)
        axes = AXES[: len(texture.size)]
        half = "1.0f" if corner else "0.5f"
        self.lines.append(f"{self.wide('float', axes)} size = {size};")
        span = self.span(texture, corner, offset)
        rest = f"{half}, {span})"
        parts = [f"axis(mix(h + {k}u), size{self.dot(axes, k)}, {rest}" for k in range(len(axes))]
        value = f"{self.wide('float', axes)}({', '.join(parts)})" if len(parts) > 1 else parts[0]
        if texture.cube:
            text = f"toward((h >> 21) % 6u, ({value}) / size)"
        else:
            text = value if sampler.pixel else f"{value} / size"

        def model(h):
            extent = texture.extent(reads(h))
            return [self.named(mix((h + k) & WRAP), side, span) for k, side in enumerate(extent)]

        return text, model

    @staticmethod
    def span(texture, corner, offset):
        """How far a place goes: a whole texture past each side; inside the texture where an offset moves it
        on; inside a cube's face, by a texel for its corners."""
        return (2 if corner else 1) if texture.cube else 1 if offset else 0

    @staticmethod
    def named(h, side, span):
        if span == 0:
            return h % (3 * side) - side
        return h % (side if span == 1 else side - 1)

    @staticmethod
    def wide(ty, axes):
        return ty + (str(len(axes)) if len(axes) > 1 else "")

    @staticmethod
    def dot(axes, k):
        return f".{axes[k]}" if len(axes) > 1 else ""

    def offset(self, texture, sampler):
        """A sample's texel offset, a texture's side at most. Metal drops it on an axis that repeats or
        mirrors at a level of two to seven texels under a side that is no power of two, where another
        device adds it, so no such axis has one."""
        if texture.cube or len(texture.size) == 1 or self.lot.random() < 0.6:
            return "", [0, 0, 0]
        sides = [min(side, 8) for side in texture.extent(texture.levels - 1)]
        by = [self.lot.randrange(-side, side) for side in sides]
        axes = zip(by, sampler.modes, texture.size)
        by = [0 if mode in ("repeat", "mirrored_repeat") and side & side - 1 else one for one, mode, side in axes]
        return f", int{len(by)}({', '.join(map(str, by))})", [*by, 0][:3]

    def texel(self, sampler, texture, level, layer, place, channel):
        extent = texture.extent(level)
        at = [addressed(mode, one, side) for mode, one, side in zip(sampler.modes, place, extent)]
        if None not in at:
            return texture.texel(level, layer, at, channel)
        return BORDERS[sampler.border][channel] if "clamp_to_border" in sampler.modes else 0

    def slice(self, texture, h, layer):
        return layer(h) * 6 + (h >> 21) % 6 if texture.cube else layer(h)

    def finish(self, value, texture, number, count):
        """The word of a value of `count` channels."""
        scaled = " * 4096.0f" if texture.depth else ""
        ty = "uint" if number != "int" else "int"
        dots = [""] if count == 1 and texture.depth else [f".{one}" for one in "xyzw"[:count]]
        cast = f"uint({ty}(" if ty == "int" else "uint(("
        parts = [f"{cast}{value}{dot}{scaled}))" for dot in dots]
        text = parts[0]
        for part in parts[1:]:
            text = f"({text}) * 31u + {part}"
        self.lines.append(f"uint word = {text};")

    @staticmethod
    def word(values):
        word = 0
        for value in values:
            word = (word * 31 + value) & WRAP
        return word

    def sample(self, name, texture, number):
        sampler = self.sampler(texture)
        named, level, reads = self.level(sampler, texture)
        named = None if len(texture.size) == 1 else named
        offset, by = self.offset(texture, sampler)
        layer, slices = self.layer(texture)
        text, places = self.place(name, texture, sampler, level, reads, offset)
        at = f", level({named})" if named is not None else ""
        self.lines.append(f"auto got = {name}.sample({sampler.name}, {text}{layer}{at}{offset});")
        self.finish("got", texture, number, texture.channels)

        def model(h):
            place = [one + off for one, off in zip(places(h), by)]
            layer = self.slice(texture, h, slices)
            return self.word(self.texel(sampler, texture, reads(h), layer, place, c) for c in range(texture.channels))

        return model

    def corners(self, name, texture, call, more=""):
        """A gather's text up to its component, and the model of its four texels, which are the first level's
        whatever the sampler's clamp says."""
        sampler = self.sampler(texture)
        offset, by = self.offset(texture, sampler)
        layer, slices = self.layer(texture)
        text, places = self.place(name, texture, sampler, "0u", lambda h: 0, offset, True)
        offset = offset or self.none(texture)
        self.lines.append(f"auto got = {name}.{call}({sampler.name}, {text}{layer}{more}{offset}COMPONENT);")

        def model(h, channel):
            x, y = [one + off for one, off in zip(places(h), by)]
            layer = self.slice(texture, h, slices)
            four = [(x, y + 1), (x + 1, y + 1), (x + 1, y), (x, y)]
            return [self.texel(sampler, texture, 0, layer, place, channel) for place in four]

        return sampler, model

    @staticmethod
    def none(texture):
        return "" if texture.cube else ", int2(0)"

    def gather(self, name, texture, number):
        _, model = self.corners(name, texture, "gather")
        channel = self.lot.randrange(texture.channels)
        component = "" if texture.depth else f", component::{'xyzw'[channel]}"
        self.lines[-1] = self.lines[-1].replace("COMPONENT", component)
        self.finish("got", texture, number, 4)
        return lambda h: self.word(model(h, channel))

    def reference(self, texture):
        """A depth to compare with: near the texture's own, or one of them."""
        by = self.lot.randrange(1, 2039)
        self.lines.append(f"float beside = float(1u + (h >> 5) % {by}u) / 4096.0f;")
        return lambda h: 1 + (h >> 5) % by

    def compare(self, name, texture, number):
        sampler = self.sampler(texture)
        named, level, reads = self.level(sampler, texture)
        reference = self.reference(texture)
        offset, by = self.offset(texture, sampler)
        layer, slices = self.layer(texture)
        text, places = self.place(name, texture, sampler, level, reads, offset)
        at = f", level({named})" if named is not None else ""
        call = f"{name}.sample_compare({sampler.name}, {text}{layer}, beside{at}{offset})"
        self.lines.append(f"uint word = uint({call});")

        def model(h):
            place = [one + off for one, off in zip(places(h), by)]
            texel = self.texel(sampler, texture, reads(h), self.slice(texture, h, slices), place, 0)
            return int(COMPARES[sampler.compare](reference(h), texel))

        return model

    def gather_compare(self, name, texture, number):
        reference = self.reference(texture)
        sampler, model = self.corners(name, texture, "gather_compare", ", beside")
        self.lines[-1] = self.lines[-1].replace("COMPONENT", "")
        self.lines.append("uint word = uint(dot(got, float4(1.0f, 2.0f, 4.0f, 8.0f)));")

        def joined(h):
            held = [COMPARES[sampler.compare](reference(h), texel) for texel in model(h, 0)]
            return sum(1 << k for k, one in enumerate(held) if one)

        return joined

    def read(self, name, texture, number):
        lot, axes = self.lot, AXES[: len(texture.size)]
        ty = lot.choice(["uint", "ushort"])
        layer, slices = self.layer(texture)
        level, runs = lot.randrange(texture.levels), texture.levels > 1 and lot.random() < 0.4
        text = f"(h >> 27) % {texture.levels}u" if runs else f"{level}u"
        reads = (lambda h: (h >> 27) % texture.levels) if runs else (lambda h: level)
        size = self.size(name, texture, text if runs else level, runs)
        self.lines.append(f"{self.wide('uint', axes)} size = {self.wide('uint', axes)}({size});")
        parts = [f"mix(h + {k}u) % size{self.dot(axes, k)}" for k in range(len(axes))]
        place = f"{self.wide(ty, axes)}({', '.join(parts)})"
        if ty == "ushort":
            layer, text = f", ushort({layer[2:]})" if layer else "", f"ushort({text})"
        face = f", {ty}((h >> 21) % 6u)" if texture.cube else ""
        at = f", {text}" if texture.levels > 1 or (len(axes) > 1 and lot.random() < 0.5) else ""
        self.lines.append(f"auto got = {name}.read({place}{face}{layer}{at});")
        self.finish("got", texture, number, texture.channels)

        def model(h):
            place = [mix((h + k) & WRAP) % side for k, side in enumerate(texture.extent(reads(h)))]
            layer = self.slice(texture, h, slices)
            return self.word(texture.texel(reads(h), layer, place, c) for c in range(texture.channels))

        return model

    def text(self):
        head, slot = ["device uint *out [[buffer(0)]]", "constant uint *in [[buffer(1)]]"], 0
        for at, (listed, number) in enumerate(self.taken):
            kind = listed[0].kind if listed[0].depth else f"texture{listed[0].kind}"
            ty = f"{kind}<{number}, access::sample>"
            ty = f"array<{ty}, 2>" if len(listed) > 1 else ty
            head.append(f"{ty} t{at} [[texture({slot})]]")
            slot += len(listed)
        head += [f"sampler {self.given[at].name} [[sampler({at})]]" for at in sorted(self.bound)]
        head.append("uint i [[thread_position_in_grid]]")
        lines = [*("    " + line for line in self.own), *("    " + line for line in self.lines)]
        return "\n".join(
            [*self.scoped, f"kernel void {self.name}({(',' + chr(10) + '    ').join(head)}) {{", *lines, "}"]
        )

    def textures(self):
        return [one.at for listed, _ in self.taken for one in listed]

    def words(self):
        return [step(i) & WRAP for i in range(THREADS) for step in self.steps]


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, f"sampled_{k}") for k in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: kernels that sample, gather, compare and read textures, drawn by lot by
// scripts/drawn-programs/sampled_textures.py. Every place lies a quarter of a texel or more from
// where two texels meet. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}

// A place on an axis of `size` texels, `half_` or a quarter less or more past a texel's start: from a
// whole size before the texture to one behind it, or inside it where `inside` says so.
static float axis(uint h, float size, float half_, uint inside) {
    uint side = uint(size);
    int texel = inside == 0 ? int(h % (3 * side)) - int(side) : int(h % (side + 1 - inside));
    return float(texel) + half_ + 0.25f * float(int((h >> 16) % 3) - 1);
}

// The direction of place `at` of a cube's face.
static float3 toward(uint face, float2 at) {
    float2 s = at * 2.0f - 1.0f;
    switch (face) {
        case 0: return float3(1, -s.y, -s.x);
        case 1: return float3(-1, -s.y, s.x);
        case 2: return float3(s.x, 1, s.y);
        case 3: return float3(s.x, -1, -s.y);
        case 4: return float3(s.x, -s.y, 1);
        default: return float3(-s.x, -s.y, -1);
    }
}
"""


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"
    assert not re.search(r"\b(while|for|do|goto)\b", re.sub(r"//.*", "", text)), "a loop"
    return text


def fixtures():
    source = "// metal-source: shader_programs/sampled_textures"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    return {
        "sampled_textures.metal": module(SEED, COUNT),
        "sampled_textures_o0.metal": "\n".join(unoptimized),
    }


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for name, text in fixtures().items():
            (FIXTURES / name).write_text(text)
    elif args == ["--check"]:
        stale = [n for n, text in fixtures().items() if (FIXTURES / n).read_text() != text]
        if stale:
            sys.exit(f"not as written: {', '.join(stale)}")
    elif len(args) >= 2:
        drawn = kernels(int(args[0]), int(args[1]))
        if "--words" in args:
            for kernel in drawn:
                print(kernel.name, *kernel.words())
        elif "--rows" in args:
            for kernel in drawn:
                print(kernel.name, *kernel.textures(), "samplers", *sorted(kernel.bound))
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
