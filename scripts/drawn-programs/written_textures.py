#!/usr/bin/env python3
"""Draw compute kernels that write, read back and count in textures, with the words a model gives.

A pipeline pair takes one to four textures of the table `TEXTURES`: every type a kernel writes, texture
buffers and levels among them, in formats of floating, fixed and whole numbers. The first kernel's threads
write texels of their own, read them again behind a fence, read the ones their group's other threads wrote
behind a barrier, and join numbers in them by the texture atomics. The textures stand in slots, in arrays of
two, or in an argument buffer, and some writes in functions of their own. The second kernel reads every texel
of every level and hashes them, a word a thread.

What holds in every kernel, so that each word has one answer: texel `p` of a level belongs to thread
`p % 64`, and one group's threads reach the texels of that group alone, a barrier between any two threads'
turns at one; atomics of one turn are of one kind, which no order changes, and their results are not read;
every number written is one the format holds exactly. The second kernel's loops have their bounds in the text.

The conformance cases `textures-written-by-lot` run the fixtures `shader_programs/written_textures*`.

Usage:
  written_textures.py SEED COUNT [--words|--rows]   print a module of COUNT pairs, the words of each, or
                                                    the textures it takes
  written_textures.py --fixtures                    rewrite the committed fixtures
  written_textures.py --check                       fail where a fixture is not so written
"""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walked_structures import FIXTURES, GIVEN, WRAP  # noqa: E402

SEED, COUNT, THREADS, GROUP, WORDS, MOST = 1, 24, 64, 16, 8, 4


class Numbers:
    """What a format's channels hold: the types a kernel names, and each channel's least and greatest
    number, which stands for itself or, where `unit` says so, for its part of the greatest."""

    def __init__(self, taken, ranges, unit=False):
        self.taken, self.ranges, self.unit = taken, ranges, unit

    def held(self, m, channel):
        low, high = self.ranges[channel]
        return m if high - low == WRAP else low + m % (high - low + 1)

    def written(self, ty, m, channel):
        """The text of the number a word `m` gives."""
        low, high = self.ranges[channel]
        if ty in ("uint", "ushort"):
            return f"{ty}({m})" if high == WRAP else f"{ty}({m} % {high + 1}u)"
        whole = f"int({m} % {high - low + 1}u) - {-low}" if low else f"{m} % {high + 1}u"
        if ty in ("int", "short"):
            return f"{ty}({whole})"
        part = f"float({whole}) / {high}.0f" if self.unit else f"float({whole})"
        return f"half({part})" if ty == "half" else part

    def read(self, ty, value, channel):
        """The text of a channel's word."""
        low, high = self.ranges[channel]
        if ty in ("uint", "ushort"):
            return f"uint({value})"
        if self.unit:
            value = f"round(float({value}) * {high}.0f)"
        return f"uint(int({value}))"


def whole(low, high, channels, taken):
    return Numbers(taken, [(low, high)] * channels)


FLOATS, UINTS, INTS = ("float", "half"), ("uint", "ushort"), ("int", "short")
FORMATS = {
    "R32Uint": whole(0, WRAP, 1, ("uint",)),
    "R32Sint": whole(-40000, 40000, 1, ("int",)),
    "R32Float": whole(-2047, 2047, 1, FLOATS),
    "RGBA32Sint": whole(-90000, 90000, 4, ("int",)),
    "RGBA32Float": whole(-70000, 70000, 4, ("float",)),
    "RG32Uint": whole(0, WRAP, 2, ("uint",)),
    "RGBA16Float": whole(-2047, 2047, 4, FLOATS),
    "R16Float": whole(-2047, 2047, 1, FLOATS),
    "RGBA16Uint": whole(0, 65535, 4, UINTS),
    "R16Sint": whole(-32768, 32767, 1, INTS),
    "RG16Unorm": Numbers(("float",), [(0, 65535)] * 2, True),
    "RGBA8Unorm": Numbers(FLOATS, [(0, 255)] * 4, True),
    "BGRA8Unorm": Numbers(FLOATS, [(0, 255)] * 4, True),
    "RGBA8Snorm": Numbers(FLOATS, [(-127, 127)] * 4, True),
    "RGBA8Uint": whole(0, 255, 4, UINTS),
    "R8Uint": whole(0, 255, 1, UINTS),
    "RGB10A2Unorm": Numbers(("float",), [(0, 1023)] * 3 + [(0, 3)], True),
    "RGB10A2Uint": Numbers(UINTS, [(0, 1023)] * 3 + [(0, 3)]),
    "RG11B10Float": Numbers(FLOATS, [(0, 127), (0, 127), (0, 63)]),
}
# The formats a kernel reads and writes through one texture.
BOTH = {"R32Uint", "R32Sint", "R32Float", "RGBA32Sint", "RGBA32Float", "RGBA16Float", "R16Float", "RGBA16Uint"}
BOTH |= {"R16Sint", "RGBA8Unorm", "RGBA8Uint", "R8Uint"}


class Texture:
    def __init__(self, at, kind, form, size, levels=1, slices=1):
        self.at, self.kind, self.form, self.numbers = at, kind, form, FORMATS[form]
        self.size, self.levels, self.slices = (*size, 1, 1)[:3], levels, slices
        self.axes, self.cube = len(size), "cube" in kind
        self.array, self.both = kind.endswith("_array"), form in BOTH
        self.counts = form in ("R32Uint", "R32Sint") and not self.cube
        self.channels = len(self.numbers.ranges)
        self.layers = slices * (6 if self.cube else 1)

    def extent(self, level):
        """The sides of a level as texels are numbered: width, height, and depth or layers."""
        x, y, z = [max(1, side >> level) for side in self.size]
        return x, y, z * self.layers

    def count(self, level):
        x, y, z = self.extent(level)
        return x * y * z


# The suite's case makes the same textures: type, format, size, levels and slices.
TEXTURES = [
    Texture(at, *one)
    for at, one in enumerate(
        [
            ("2d", "R32Uint", (16, 8), 3),
            ("2d", "RGBA8Unorm", (16, 12), 2),
            ("2d", "RGBA16Float", (9, 8)),
            ("2d_array", "RGBA32Sint", (8, 8), 2, 3),
            ("2d_array", "R8Uint", (8, 4), 1, 4),
            ("3d", "RGBA16Uint", (8, 6, 5), 2),
            ("3d", "R32Sint", (8, 8, 4), 2),
            ("1d", "R32Float", (128,)),
            ("1d_array", "RGBA8Snorm", (64,), 1, 3),
            ("_buffer", "R32Uint", (256,)),
            ("_buffer", "RGBA16Float", (128,)),
            ("cube", "RGBA8Uint", (8, 8), 2),
            ("cube_array", "R16Float", (4, 4), 1, 2),
            ("2d", "RG11B10Float", (12, 10)),
            ("2d", "RGB10A2Unorm", (12, 10), 2),
            ("2d", "BGRA8Unorm", (10, 9)),
            ("2d", "RG16Unorm", (8, 9)),
            ("2d_array", "R32Uint", (8, 8), 1, 3),
            ("2d", "RG32Uint", (8, 8)),
            ("2d", "R16Sint", (16, 8), 2),
            ("2d", "RGBA32Float", (8, 8)),
            ("2d", "RGB10A2Uint", (12, 8)),
            ("1d_array", "R32Uint", (32,), 1, 4),
        ]
    )
]
ATOMICS = {
    "add": lambda x, y: (x + y) & WRAP,
    "sub": lambda x, y: (x - y) & WRAP,
    "and": lambda x, y: x & y,
    "or": lambda x, y: x | y,
    "xor": lambda x, y: x ^ y,
    "min": min,
    "max": max,
}


def mix(x):
    x = ((x ^ x >> 15) * 0x2C1B3CED) & WRAP
    x = ((x ^ x >> 12) * 0x297A2D39) & WRAP
    return x ^ x >> 15


class Slot:
    """An argument of the kernels: one texture, or two in an array by turns of a word."""

    def __init__(self, name, listed, ty, both, held):
        self.name, self.listed, self.ty, self.both, self.held = name, listed, ty, both, held
        self.first = listed[0]
        # What the threads did since the group's last barrier, and a thread since its last fence.
        self.wrote = self.fenced = self.shown = self.read = False
        self.joined = None

    def declared(self, access):
        ty = f"texture{self.first.kind}<{self.ty}, access::{access}>"
        return f"array<{ty}, 2> {self.name}" if len(self.listed) > 1 else f"{ty} {self.name}"


class Pair:
    """A drawn pair of kernels: their text, and the model of their words."""

    def __init__(self, lot, name):
        self.lot, self.name, self.lines, self.functions, self.models = lot, name, [], [], []
        self.slots, left = [], list(TEXTURES)
        for at in range(lot.randrange(1, MOST + 1)):
            texture = lot.choice(left)
            ty = lot.choice(texture.numbers.taken)
            alike = [one for one in left if one is not texture and one.kind == texture.kind and one.both == texture.both]
            alike = [one for one in alike if ty in one.numbers.taken]
            listed = [texture] + ([lot.choice(alike)] if alike and lot.random() < 0.35 else [])
            left = [one for one in left if one not in listed]
            held = not texture.cube and lot.random() < 0.35
            both = texture.both and lot.random() < 0.8
            self.slots.append(Slot(f"t{at}", listed, ty, both, held))
        self.texels = {one.at: {} for slot in self.slots for one in slot.listed}
        self.out = [0] * (THREADS * (WORDS + MOST))
        self.seeds, self.word = [], 0
        for slot in self.slots:
            self.write(slot)
        for _ in range(lot.randrange(2, 6) if not any(one.both for one in self.slots) else 0):
            self.write(lot.choice(self.slots))
        while self.word < WORDS and any(one.both for one in self.slots):
            slot = lot.choice(self.slots)
            ways = [self.write, self.write]
            if slot.both:
                ways += [self.own, self.beside, self.beside]
                if all(one.counts for one in slot.listed):
                    ways += [self.join, self.join]
            lot.choice(ways)(slot)
        self.last()

    def picked(self, slot):
        """An array's element by a word of the run, or the one texture."""
        if len(slot.listed) == 1:
            return slot.name, slot.first
        by = self.lot.randrange(8)
        return f"{slot.name}[in[{by}] & 1u]", slot.listed[GIVEN[by] & 1]

    def turn(self, slot, barrier, fence=False):
        """What must stand before the next step."""
        if barrier or (fence and (not slot.both or self.lot.random() < 0.4)):
            more = " | mem_flags::mem_device" if self.lot.random() < 0.2 else ""
            self.lines.append(f"threadgroup_barrier(mem_flags::mem_texture{more});")
            for one in self.slots:
                one.wrote = one.fenced = one.shown = one.read = False
                one.joined = None
        elif fence:
            for k in range(len(slot.listed)):
                self.lines.append(f"{slot.name}{f'[{k}]' if len(slot.listed) > 1 else ''}.fence();")
            slot.fenced = False

    def place(self, slot, thread, seed=None):
        """The text that finds a texel of `thread`'s, and its model: level and number, or None."""
        lot = self.lot
        name, texture = self.picked(slot)
        a, b = seed or (lot.randrange(1, 1 << 16), lot.randrange(8))
        self.seeds.append((slot, (a, b)))
        runs = texture.levels > 1 and lot.random() < 0.5
        level = lot.randrange(texture.levels)
        self.lines += ["{", f"uint owner = {thread}, h = mix(owner * {a}u + in[{b}]);"]
        if runs:
            self.lines.append(f"uint lod = (h >> 27) % {texture.levels}u;")
            sides = [f"max({side}u >> lod, 1u)" if side > 1 else "1u" for side in texture.size]
            if texture.layers > 1:
                sides[2] = f"{texture.layers}u"
        else:
            sides = [f"{side}u" for side in texture.extent(level)]
        self.lines.append(f"uint3 size = uint3({', '.join(sides)});")
        self.lines.append("uint many = size.x * size.y * size.z;")
        self.lines.append(f"uint p = owner + {THREADS}u * (h % max(1u, many / {THREADS}u));")
        self.lines.append("uint3 at = uint3(p % size.x, p / size.x % size.y, p / (size.x * size.y));")

        def model(owner):
            h = mix((owner * a + GIVEN[b]) & WRAP)
            lod = (h >> 27) % texture.levels if runs else level
            many = texture.count(lod)
            p = owner + THREADS * (h % max(1, many // THREADS))
            return h, (lod, p) if p < many else None

        return name, texture, "lod" if runs else f"{level}u", model

    def coordinate(self, texture, level):
        """A texel's place as the functions of its type take it."""
        lot = self.lot
        ty = lot.choice(["uint", "ushort"])
        cast = lambda text: text if ty == "uint" else f"ushort({text})"  # noqa: E731
        if texture.kind == "_buffer":
            return "at.x"
        axes = ["x", "xy", "xyz"][texture.axes - 1]
        parts = [f"{ty}{len(axes) if len(axes) > 1 else ''}(at.{axes})"]
        if texture.cube:
            parts.append(cast("at.z % 6u"))
            parts += [cast("at.z / 6u")] * texture.array
        elif texture.array:
            parts.append(cast("at.z"))
        if texture.levels > 1 or (texture.axes > 1 and lot.random() < 0.3):
            parts.append(cast(level))
        return ", ".join(parts)

    def write(self, slot):
        self.turn(slot, slot.shown or slot.joined, slot.fenced or (slot.wrote and not slot.both))
        name, texture, level, place = self.place(slot, "i")
        ty, numbers = slot.ty, texture.numbers
        k = self.lot.randrange(1, 1 << 12)
        parts = [numbers.written(ty, f"mix(h + {k + c}u)", c) for c in range(texture.channels)]
        value = f"{ty}4({', '.join(parts + ['0'] * (4 - len(parts)))})"
        call = f"write({value}, {self.coordinate(texture, level)});"
        if self.lot.random() < 0.3:
            access = "read_write" if slot.both else "write"
            function = f"{self.name}_f{len(self.functions)}"
            kept = "[[gnu::noinline]] " * (self.lot.random() < 0.5)
            head = f"{kept}static void {function}(texture{texture.kind}<{ty}, access::{access}> t, uint3 at, uint h, uint lod)"
            self.functions.append(f"{head} {{\n    t.{call}\n}}")
            call = f"{function}({name}, at, h, {level});"
        else:
            call = f"{name}.{call}"
        self.lines += [f"if (p < many) {{ {call} }}", "}"]
        for i in range(THREADS):
            h, at = place(i)
            if at:
                values = [numbers.held(mix((h + k + c) & WRAP), c) for c in range(texture.channels)]
                self.texels[texture.at][at] = values
        slot.wrote = slot.fenced = True

    def again(self, slot):
        """The seed of a step that wrote in the slot, most of the time."""
        seeds = [seed for one, seed in self.seeds if one is slot]
        return self.lot.choice(seeds) if seeds and self.lot.random() < 0.8 else None

    def shows(self, slot, thread, owner):
        name, texture, level, place = self.place(slot, thread, self.again(slot))
        self.lines += ["uint word = h;", "if (p < many) {"]
        self.lines.append(f"    auto got = {name}.read({self.coordinate(texture, level)});")
        self.lines.append(f"    word = {self.hashed(texture, slot.ty, 'got', '0u')};")
        self.lines += ["}", f"out[i * {WORDS}u + {self.word}u] = word;", "}"]
        for i in range(THREADS):
            h, at = place(owner(i))
            self.out[i * WORDS + self.word] = self.mixed(texture, at, 0) if at else h
        self.word += 1

    @staticmethod
    def hashed(texture, ty, got, start):
        text = start
        for c in range(texture.channels):
            text = f"({text}) * 31u + {texture.numbers.read(ty, f'{got}.{'xyzw'[c]}', c)}"
        return text.replace("(0u) * 31u + ", "")

    def mixed(self, texture, at, word):
        for value in self.texels[texture.at].get(at) or [0] * texture.channels:
            word = (word * 31 + value) & WRAP
        return word

    def own(self, slot):
        self.turn(slot, slot.joined, slot.fenced)
        self.shows(slot, "i", lambda i: i)
        slot.read = True

    def beside(self, slot):
        self.turn(slot, slot.wrote or slot.joined)
        k = self.lot.randrange(1, GROUP)
        self.shows(slot, f"group * {GROUP}u + (lane + {k}u) % {GROUP}u", lambda i: i // GROUP * GROUP + (i + k) % GROUP)
        slot.shown = True

    def join(self, slot):
        """Every thread of a group joins a number into one of a few of its texels."""
        kinds = [one for one in ATOMICS if slot.joined in (None, one)]
        kind = self.lot.choice(list(ATOMICS)) if self.lot.random() < 0.5 else self.lot.choice(kinds)
        self.turn(slot, slot.wrote or slot.shown or slot.read or slot.joined not in (None, kind))
        few = self.lot.choice([1, 2, 5])
        name, texture, level, place = self.place(slot, f"group * {GROUP}u + lane % {few}u")
        k, signed = self.lot.randrange(1, 1 << 12), slot.ty == "int"
        self.lines.append(f"uint more = mix(i + {k}u) >> 16;")
        value = "int4(int(more) - 32768)" if signed else "uint4(more)"
        where = re.sub(r", (?:ushort\()?(?:lod|\d+u)\)?$", "", self.coordinate(texture, level)) if texture.levels > 1 else ""
        where = where or self.plain(texture)
        self.lines += [f"if (p < many{self.lowest(level)}) {{ {name}.atomic_fetch_{kind}({where}, {value}); }}", "}"]
        for i in range(THREADS):
            _, at = place(i // GROUP * GROUP + i % GROUP % few)
            if at and at[0] == 0:
                more = mix(i + k) >> 16
                held = self.texels[texture.at].setdefault(at, [0])
                got = ATOMICS[kind](held[0], more - 32768 if signed else more)
                held[0] = (got + (1 << 31)) % (1 << 32) - (1 << 31) if signed else got
        slot.joined = kind

    @staticmethod
    def lowest(level):
        """The atomics take no level: they reach the first alone."""
        return " && lod == 0" if level == "lod" else "" if level == "0u" else " && false"

    @staticmethod
    def plain(texture):
        if texture.kind == "_buffer":
            return "at.x"
        axes = ["x", "xy", "xyz"][texture.axes - 1]
        return f"at.{axes}" + (", at.z" if texture.array else "")

    def last(self):
        """The second kernel, which reads all there is."""
        self.tail = []
        for at, slot in enumerate(self.slots):
            self.tail.append(f"uint hash{at} = in[{at}];")
            hashes = [GIVEN[at]] * THREADS
            for k, texture in enumerate(slot.listed):
                name = slot.name if len(slot.listed) == 1 else f"{slot.name}[{k}]"
                for level in range(texture.levels):
                    x, y, _ = texture.extent(level)
                    many = texture.count(level)
                    self.tail.append(f"for (uint p = i; p < {many}u; p += {THREADS}u) {{")
                    self.tail.append(f"    uint3 at = uint3(p % {x}u, p / {x}u % {y}u, p / {x * y}u);")
                    self.tail.append(f"    auto got = {name}.read({self.coordinate(texture, f'{level}u')});")
                    self.tail.append(f"    hash{at} = {self.hashed(texture, slot.ty, 'got', f'hash{at}')};")
                    self.tail.append("}")
                    for p in range(many):
                        hashes[p % THREADS] = self.mixed(texture, (level, p), hashes[p % THREADS])
            self.tail.append(f"out[{THREADS * (WORDS + at)}u + i] = hash{at};")
            self.out[THREADS * (WORDS + at) : THREADS * (WORDS + at + 1)] = hashes

    def kernel(self, name, access, lines, thread):
        held = [slot for slot in self.slots if slot.held]
        head = ["device uint *out [[buffer(0)]]", "constant uint *in [[buffer(1)]]"]
        text, at = [], 0
        if held:
            members = "".join(f"    {slot.declared(access(slot))};\n" for slot in held)
            text.append(f"struct {name}_held {{\n{members}}};")
            head.append(f"constant {name}_held &held [[buffer(2)]]")
        for slot in self.slots:
            if not slot.held:
                head.append(f"{slot.declared(access(slot))} [[texture({at})]]")
                at += len(slot.listed)
        body, named = "\n".join("    " + line for line in lines), "|".join(slot.name for slot in held)
        if held:
            body = re.sub(rf"\b({named})\b(?=[\[.,])", r"held.\1", body)
        text.append(f"kernel void {name}({(',' + chr(10) + '    ').join([*head, *thread])}) {{\n{body}\n}}")
        return text

    def text(self):
        places = ["uint i [[thread_position_in_grid]]"]
        within = ["uint lane [[thread_position_in_threadgroup]]", "uint group [[threadgroup_position_in_grid]]"]
        used = "\n".join(self.lines)
        within = [one for one in within if re.search(rf"\b{one.split()[1]}\b", used)]
        # A kernel that shows nothing writes its thread's number, for Metal's validation takes no binding unused.
        lines = self.lines + ([] if self.word else ["out[i] = i;"])
        first = self.kernel(self.name, lambda slot: "read_write" if slot.both else "write", lines, places + within)
        second = self.kernel(f"{self.name}_seen", lambda slot: "read", self.tail, places)
        return "\n\n".join([*self.functions, *first, *second])

    def words(self):
        if not self.word:
            self.out[:THREADS] = range(THREADS)
        return self.out

    def row(self):
        """The textures of the slots and of the argument buffer."""
        names = [[one.at for slot in self.slots if slot.held == held for one in slot.listed] for held in (False, True)]
        return " ".join(["slots", *map(str, names[0]), "held", *map(str, names[1])])


def pairs(seed, count):
    lot = random.Random(seed)
    return [Pair(lot, f"written_{k}") for k in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: kernels that write, read back and count in textures, drawn by lot by
// scripts/drawn-programs/written_textures.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}
"""


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(pair.text() for pair in pairs(seed, count)) + "\n"
    loops = re.findall(r"\bfor \(uint p = i; p < \d+u; p \+= 64u\) \{", text)
    assert len(loops) == len(re.findall(r"\b(?:for|while|goto|do)\b", re.sub(r"//.*", "", text))), "a loop unbounded"
    return text


def fixtures():
    source = "// metal-source: shader_programs/written_textures"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    return {
        "written_textures.metal": module(SEED, COUNT),
        "written_textures_o0.metal": "\n".join(unoptimized),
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
        if "--words" in args:
            for pair in pairs(int(args[0]), int(args[1])):
                print(pair.name, *pair.words())
        elif "--rows" in args:
            for pair in pairs(int(args[0]), int(args[1])):
                print(pair.name, pair.row())
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
