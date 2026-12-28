#!/usr/bin/env python3
"""Draw compute kernels that read their way through argument buffers, with the words a model gives.

A kernel draws two to four structures. Their members are numbers of any width, vectors, packed or not,
textures, samplers, structures by value, pointers in either address space to a later structure or to
numbers, a pointer to the next of a list, and arrays of any of these. Each structure's elements lie in
buffers of their own, which the kernel reaches from the one or two it is bound, by addresses alone.

Each of its steps walks from a bound buffer to a number, a texture or a sampler: by members, by indices the
run picks, behind and ahead of what a pointer names, along a list, through a reference, a copy of a whole
structure, a function, a choice between two pointers or a small array of them. It writes a word that hashes
what it found, through a bound pointer or one a structure holds.

What holds in every kernel, so that each word has one answer: an index lies inside its array, and a pointer
moved lies inside its buffer; a list ends after three elements, and a walk along it takes at most as many
steps, which its text bounds; a number is one its type holds, a floating one whole; a texel lies in its
texture, or a texel's middle outside it for a sampler that repeats or clamps.

The conformance cases `argument-graphs-drawn-by-lot` run the fixtures `shader_programs/argument_graphs*` over
the buffers of `crates/metal2vulkan-conformance/argument-graphs.tsv`: a line a buffer, of its kernel, the index
and the offset it is bound at or `-`, and its words of eight bytes. A word is a texture (`t` and its place in
the table of `textures_by_lot`), a sampler (`s`), the address of a byte of a buffer listed before (`@`), or
its number.

Usage:
  argument_graphs.py SEED COUNT [--words|--rows]   print a module of COUNT kernels, the words of each, or the
                                                   lines of their buffers
  argument_graphs.py --fixtures                    rewrite the committed fixtures and buffers
  argument_graphs.py --check                       fail where one is not so written
"""

import random
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampled_textures import TEXTURES, addressed, mix  # noqa: E402
from walked_structures import FIXTURES, GIVEN, ROOT, WRAP, up  # noqa: E402

ROWS = ROOT / "crates/metal2vulkan-conformance/argument-graphs.tsv"
SEED, COUNT, THREADS, WORDS = 1, 17, 32, 8
NUMBERS = {
    "bool": ("?", 1),
    "char": ("b", 1),
    "uchar": ("B", 1),
    "short": ("h", 2),
    "ushort": ("H", 2),
    "half": ("e", 2),
    "int": ("i", 4),
    "uint": ("I", 4),
    "float": ("f", 4),
    "ulong": ("Q", 8),
}
LANES = "xyzw"
# Where a bound buffer's elements start, and where the numbers of a pointer to numbers do.
AHEAD = 256
POOL = 40


class Number:
    """A scalar or a vector: its text, size and alignment."""

    def __init__(self, scalar, lanes=1, packed=False):
        self.scalar, self.lanes = scalar, lanes
        of = NUMBERS[scalar][1]
        self.text = scalar if lanes == 1 else f"{'packed_' if packed else ''}{scalar}{lanes}"
        self.each, self.align = of, of if packed or lanes == 1 else of * (4 if lanes == 3 else lanes)
        self.size = of * lanes if packed or lanes == 1 else self.align

    @staticmethod
    def drawn(lot):
        scalar = lot.choice(list(NUMBERS))
        lanes = lot.choice([1, 1, 1, 2, 3, 4])
        lanes = 1 if scalar in ("bool", "ulong") else lanes
        return Number(scalar, lanes, lanes > 1 and lot.random() < 0.4)

    def value(self, lot):
        """A number of the type, as the model counts it."""
        scalar = self.scalar
        if scalar == "bool":
            return lot.randrange(2)
        if scalar in ("half", "float"):
            return lot.randrange(1, 2048)
        bits = 8 * NUMBERS[scalar][1]
        if scalar in ("char", "short", "int"):
            return lot.randrange(-(1 << bits - 1), 1 << bits - 1)
        return lot.getrandbits(bits)

    def fill(self, lot, memory, at):
        for lane in range(self.lanes):
            memory.number(at + lane * self.each, self.scalar, self.value(lot))

    def word(self, text):
        """The `uint` of a scalar of the type, and the model's."""
        if self.scalar == "ulong":
            return f"uint({text} ^ {text} >> 32)", lambda v: (v ^ v >> 32) & WRAP
        return f"uint({text})", lambda v: v & WRAP


class Handle:
    """A texture's or a sampler's type."""

    size = align = 8

    def __init__(self, text, held):
        self.text, self.held = text, held

    def fill(self, lot, memory, at):
        memory.word(at, lot.choice(self.held))


def textures():
    """The texture types a structure holds, each with the textures of the table it can name."""
    types = {}
    for one in TEXTURES:
        kind = one.kind if one.depth else f"texture{one.kind}"
        for number in one.taken:
            types.setdefault(f"{kind}<{number}>", []).append(one)
    return types


TYPES = textures()
SAMPLERS = Handle("sampler", ["s0", "s1"])


class Pointer:
    size = align = 8

    def __init__(self, space, to, own=False):
        self.space, self.to, self.own = space, to, own
        self.text = f"{'const device' if space == 'device' else 'constant'} {to.text} *"


class Array:
    def __init__(self, of, count, wrapped=False):
        self.of, self.count, self.wrapped = of, count, wrapped
        self.size, self.align = of.size * count, of.align

    def fill(self, lot, memory, at):
        for k in range(self.count):
            memory.fill(lot, self.of, at + k * self.of.size)


class Structure:
    """A drawn structure and the buffers its elements lie in, a list's end first."""

    def __init__(self, lot, name, later, least):
        self.text, self.members, self.buffers = name, [], []
        kinds = ["number"] * lot.randrange(1, 4) + [lot.choice(["texture", "sampler", "words", "number"])]
        kinds += ["pointer"] * (bool(later) and lot.randrange(1, 3)) + ["words"] * (lot.random() < 0.3)
        kinds += ["inner"] * (bool(later) and lot.random() < 0.3) + ["texture"] * (lot.random() < 0.4)
        kinds += least
        self.listed = lot.random() < 0.35
        kinds += ["next"] * self.listed
        lot.shuffle(kinds)
        offset, self.align = 0, 1
        for at, kind in enumerate(kinds):
            of = self.member(lot, kind, later)
            if kind not in ("next", "out") and lot.random() < 0.3:
                of = Array(of, lot.randrange(2, 5), isinstance(of, Handle) and lot.random() < 0.5)
            offset = up(offset, of.align)
            self.members.append((f"m{at}", of, offset))
            offset, self.align = offset + of.size, max(self.align, of.align)
        self.size = up(offset, self.align)
        self.count = lot.randrange(3, 6)

    def member(self, lot, kind, later):
        space = lot.choice(["device", "constant"])
        if kind == "number":
            return Number.drawn(lot)
        if kind == "texture":
            text = lot.choice(list(TYPES))
            return Handle(text, [f"t{one.at}" for one in TYPES[text]])
        if kind == "sampler":
            return SAMPLERS
        if kind == "words":
            return Pointer(space, Number(lot.choice(["uint", "ushort", "uchar", "int"])))
        if kind == "next":
            return Pointer(space, self, own=True)
        if kind == "out":
            return Out()
        return lot.choice(later) if kind == "inner" else Pointer(space, lot.choice(later))

    def declared(self):
        lines = []
        for name, of, _ in self.members:
            if isinstance(of, Array):
                lines.append(
                    f"array<{of.of.text}, {of.count}> {name};" if of.wrapped else f"{of.of.text} {name}[{of.count}];"
                )
            else:
                lines.append(f"{of.text} {name};")
        return f"struct {self.text} {{\n" + "\n".join(f"    {line}" for line in lines) + "\n};"

    def fill(self, lot, memory, at):
        for _, of, offset in self.members:
            memory.fill(lot, of, at + offset)


class Out:
    """The pointer to the kernel's own output."""

    size = align = 8
    text = "device uint *"

    def fill(self, lot, memory, at):
        memory.word(at, "@0+0")


class Memory:
    """A buffer: its words of eight bytes, a handle or an address each, or numbers."""

    def __init__(self, at, size, of=None, level=0):
        self.at, self.bytes, self.words, self.of, self.level = at, bytearray(up(size, 8)), {}, of, level

    def number(self, at, scalar, value):
        struct.pack_into(f"<{NUMBERS[scalar][0]}", self.bytes, at, value)

    def read(self, at, scalar):
        value = struct.unpack_from(f"<{NUMBERS[scalar][0]}", self.bytes, at)[0]
        return int(value)

    def word(self, at, word):
        self.words[at] = word

    def fill(self, lot, of, at):
        """An element of type `of` at byte `at`."""
        if not isinstance(of, Pointer):
            return of.fill(lot, self, at)
        if isinstance(of.to, Number):
            self.word(at, f"@1+{of.to.size * lot.randrange(1, POOL)}")
        elif of.own and of.to is self.of:
            # An element of the list's buffer before this one, or its end.
            if self.level:
                before = of.to.buffers[self.level - 1]
                self.word(at, before.element(lot, of.to))
        else:
            self.word(at, lot.choice(of.to.buffers).element(lot, of.to))
        return None

    def element(self, lot, of):
        """The address of an element with one ahead of it and one behind."""
        return f"@{self.at}+{AHEAD + of.size * lot.randrange(1, of.count - 1)}"

    def line(self):
        eight = [int.from_bytes(self.bytes[at : at + 8], "little") for at in range(0, len(self.bytes), 8)]
        return " ".join(self.words.get(8 * k) or f"{word:x}" for k, word in enumerate(eight))


class Place:
    """Something a step has reached: its text, its type, its space and where the model finds it."""

    def __init__(self, text, of, space, at):
        self.text, self.of, self.space, self.at = text, of, space, at


class Kernel:
    def __init__(self, lot, name):
        self.lot, self.name, self.lines, self.steps, self.helpers, self.temps = lot, name, [], [], [], 0
        self.structures = []
        for at in reversed(range(lot.randrange(2, 5))):
            least = [] if at else ["pointer"] + ["out"] * (lot.random() < 0.4)
            self.structures.insert(0, Structure(lot, f"{name}_s{at}", self.structures, least))
        # Buffer 0 is the output, 1 the words a kernel reads, which pointers to numbers name too.
        self.buffers = [None, self.given()]
        for of in reversed(self.structures):
            for level in range(3 if of.listed else lot.choice([1, 1, 2])):
                held = Memory(len(self.buffers), AHEAD + of.size * of.count, of, level)
                for k in range(of.count):
                    of.fill(lot, held, AHEAD + of.size * k)
                of.buffers.append(held)
                self.buffers.append(held)
        self.roots = [self.structures[0]] + [lot.choice(self.structures)] * (lot.random() < 0.5)
        self.spaces = [lot.choice(["device", "constant"]) for _ in self.roots]
        self.must = None
        for at in range(WORDS):
            self.step(at)

    def given(self):
        held = Memory(1, AHEAD)
        for k in range(AHEAD // 4):
            held.number(4 * k, "uint", GIVEN[k] if k < 8 else mix(k * 0x9E3779B9 & WRAP))
        return held

    def temp(self):
        self.temps += 1
        return f"v{self.temps}"

    def index(self, count):
        """An index below `count`: its text and the model's."""
        lot, way = self.lot, self.lot.random()
        if way < 0.3:
            one = lot.randrange(count)
            return f"{one}", lambda h: one
        if way < 0.5:
            at = lot.randrange(8)
            return f"in[{at}] % {count}", lambda h: GIVEN[at] % count
        by = lot.randrange(0, 24)
        return f"(h >> {by}) % {count}", lambda h: (h >> by) % count

    def root(self):
        """An element of a bound buffer."""
        k = self.lot.randrange(len(self.roots))
        if self.must is not None:
            k, self.must = self.must, None
        of, held = self.roots[k], self.roots[k].buffers[-1]
        text, at = self.index(of.count)
        return Place(f"b{k}[{text}]", of, self.spaces[k], lambda h: (held.at, AHEAD + of.size * at(h)))

    def named(self, place):
        """The bytes a pointer at `place` names, as the model finds them."""

        def at(h):
            buffer, offset = place.at(h)
            word = self.buffers[buffer].words[offset]
            to, by = word[1:].split("+")
            return int(to), int(by)

        return at

    def behind(self, place):
        """What the pointer at `place` names, or a neighbour of it."""
        lot, of, at = self.lot, place.of, self.named(place)
        by = lot.choice([0, 0, 0, 1, -1])
        if lot.random() < 0.3:
            text, pick = self.index(2)
            return Place(
                f"{place.text}[{text}]", of.to, of.space, lambda h: (at(h)[0], at(h)[1] + of.to.size * pick(h))
            )
        text = f"{place.text}[{by}]" if by or lot.random() < 0.5 else f"(*{place.text})"
        return Place(text, of.to, of.space, lambda h: (at(h)[0], at(h)[1] + of.to.size * by))

    def member(self, place, name, of, offset):
        text = f"{place.text}.{name}"
        return Place(text, of, place.space, lambda h: (place.at(h)[0], place.at(h)[1] + offset))

    def element(self, place):
        text, pick = self.index(place.of.count)
        of, at = place.of.of, place.at
        return Place(f"{place.text}[{text}]", of, place.space, lambda h: (at(h)[0], at(h)[1] + of.size * pick(h)))

    def held(self, place):
        """The structure at `place` as it is, or through a name, a copy, a function, a choice or a walk."""
        lot, of, way, name = self.lot, place.of, self.lot.random(), self.temp()
        space = {"device": "const device", "constant": "constant"}.get(place.space)
        if way < 0.4 or space is None:
            return place
        if way < 0.5:
            self.lines.append(f"{space} {of.text} &{name} = {place.text};")
            return Place(name, of, place.space, place.at)
        if way < 0.6:
            self.lines.append(f"{of.text} {name} = {place.text};")
            return Place(name, of, "thread", place.at)
        if way < 0.75 and of.listed:
            return self.walked(place, space, name)
        other = self.other(place)
        if other is None:
            return place
        by = lot.randrange(24)
        pick = lambda h: place.at(h) if h >> by & 1 else other.at(h)  # noqa: E731
        if way < 0.9:
            self.lines.append(f"{space} {of.text} *{name} = (h >> {by} & 1) ? &{place.text} : &{other.text};")
            return Place(f"(*{name})", of, place.space, pick)
        self.lines.append(f"{space} {of.text} *{name}[2] = {{&{other.text}, &{place.text}}};")
        return Place(f"{name}[h >> {by} & 1][0]", of, place.space, pick)

    def other(self, place):
        """Another element of the type and the space of `place`'s, from wherever a walk finds one."""
        for _ in range(6):
            one = self.root()
            while one.of is not place.of or self.lot.random() < 0.2:
                if isinstance(one.of, Structure):
                    fits = [each for each in one.of.members if self.holds(each[1], place.of)]
                    if not fits:
                        break
                    one = self.member(one, *self.lot.choice(fits))
                elif isinstance(one.of, Array):
                    one = self.element(one)
                else:
                    one = self.behind(one)
            if one.of is place.of and one.space == place.space:
                return one
        return None

    def holds(self, of, wanted):
        """Whether structure `wanted` is type `of` or lies behind it, a list's own pointer apart."""
        if isinstance(of, Array):
            return self.holds(of.of, wanted)
        if isinstance(of, Pointer):
            return not of.own and self.holds(of.to, wanted)
        if isinstance(of, Structure):
            return of is wanted or any(self.holds(one, wanted) for _, one, _ in of.members)
        return False

    def walked(self, place, space, name):
        """The list from `place` on: at most so many elements further, or its end."""
        most, of = self.lot.randrange(1, 4), place.of
        following, pointer, offset = [one for one in of.members if isinstance(one[1], Pointer) and one[1].own][0]
        if pointer.space != place.space:
            return place
        self.lines.append(f"{space} {of.text} *{name} = &{place.text};")
        self.lines.append(f"for (uint k = 0; k < {most} && {name}->{following}; k++) {name} = {name}->{following};")

        def at(h):
            here = place.at(h)
            for _ in range(most):
                word = self.buffers[here[0]].words.get(here[1] + offset)
                if word is None:
                    break
                to, by = word[1:].split("+")
                here = int(to), int(by)
            return here

        return Place(f"(*{name})", of, place.space, at)

    def leaf(self, wanted):
        """Walks to something `wanted` takes, or to None."""
        place = self.held(self.root())
        for _ in range(12):
            of = place.of
            if isinstance(of, Structure):
                fits = [one for one in of.members if self.leads(one[1], wanted, 0)]
                if not fits:
                    return None
                # What lies further is taken three times as often.
                far = [one for one in fits if self.far(one[1])]
                place = self.member(place, *self.lot.choice(fits + 2 * far))
            elif isinstance(of, Array):
                place = self.element(place)
            elif isinstance(of, Pointer):
                place = self.behind(place)
                if isinstance(place.of, Structure):
                    place = self.held(place)
            else:
                return place
        return None

    @staticmethod
    def far(of):
        of = of.of if isinstance(of, Array) else of
        return isinstance(of, (Pointer, Structure))

    def leads(self, of, wanted, deep):
        """Whether something `wanted` takes lies behind type `of`, a list's own pointer apart."""
        if isinstance(of, Array):
            return self.leads(of.of, wanted, deep)
        if isinstance(of, Pointer):
            return not of.own and self.leads(of.to, wanted, deep + 1)
        if isinstance(of, Structure):
            return any(self.leads(one, wanted, deep + 1) for _, one, _ in of.members)
        return wanted(of)

    def step(self, at):
        lot = self.lot
        a, b = lot.randrange(1, 1 << 16), lot.randrange(8)
        self.lines += ["{", f"uint h = mix(i * {a}u + in[{b}]);"]
        ways = [self.number, self.number, self.texel, self.texel, self.sampled]
        found = None
        while found is None:
            # Metal's validation takes no buffer that a kernel does not use.
            self.must = at if at < len(self.roots) else None
            kept, temps = len(self.lines), self.temps
            found = lot.choice(ways)()
            if found is None:
                del self.lines[kept:]
        text, model = found
        self.lines.append(f"uint word = {text};")
        self.lines += [f"{self.into()}[i * {WORDS}u + {at}u] = word ^ h;", "}"]
        self.steps.append(lambda i: self.word(model, mix((i * a + GIVEN[b]) & WRAP)))

    @staticmethod
    def word(model, h):
        return (model(h) ^ h) & WRAP

    def into(self):
        """The output's pointer, the bound one or a structure's."""
        fits = [one for one in self.roots[0].members if isinstance(one[1], Out)]
        if not fits or not self.steps or self.lot.random() < 0.4:
            return "out"
        text, _ = self.index(self.roots[0].count)
        return f"b0[{text}].{fits[0][0]}"

    def number(self):
        place = self.leaf(lambda of: isinstance(of, Number))
        if place is None:
            return None
        of, lane, text = place.of, 0, place.text
        if of.lanes > 1:
            lane = self.lot.randrange(of.lanes)
            text += self.lot.choice([f".{LANES[lane]}", f"[{lane}]"])
        text, word = of.word(text)

        def model(h):
            buffer, offset = place.at(h)
            return word(self.buffers[buffer].read(offset + lane * of.each, of.scalar))

        return self.told(text, place.of), model

    def told(self, text, of):
        """The text, or a call that hands it on."""
        if self.lot.random() < 0.8:
            return text
        name = f"{self.name}_f{len(self.helpers)}"
        self.helpers.append(f"static uint {name}(uint x) {{\n    return x;\n}}")
        return f"{name}({text})"

    def texture(self, place):
        """The table's texture a handle at `place` is."""

        def one(h):
            buffer, offset = place.at(h)
            return TEXTURES[int(self.buffers[buffer].words[offset][1:])]

        return one

    def texel(self):
        place = self.leaf(lambda of: isinstance(of, Handle) and of is not SAMPLERS)
        if place is None:
            return None
        lot, name, one = self.lot, self.temp(), self.texture(place)
        chosen = self.leaf(lambda of: isinstance(of, Handle) and of.text == place.of.text) if lot.random() < 0.4 else None
        if chosen:
            by, first, second = lot.randrange(24), one, self.texture(chosen)
            one = lambda h: second(h) if h >> by & 1 else first(h)  # noqa: E731
            both = lot.choice(["(h >> {0} & 1) ? {1} : {2}", "array<{3}, 2>{{{2}, {1}}}[h >> {0} & 1]"])
            place = Place(both.format(by, chosen.text, place.text, place.of.text), place.of, "thread", None)
        shape = [each for each in TEXTURES if f"t{each.at}" in place.of.held][0]
        sides = ["get_width()", "get_height()", "get_depth()"][: len(shape.size)]
        self.lines.append(f"{place.of.text} {name} = {place.text};")
        if lot.random() < 0.25:
            k = lot.randrange(len(sides))
            return f"{name}.{sides[k]}", lambda h: one(h).size[k]
        parts = [f"mix(h + {k}u) % {name}.{side}" for k, side in enumerate(sides)]
        text = parts[0] if len(parts) == 1 else f"uint{len(parts)}({', '.join(parts)})"
        if shape.cube:
            text += ", (h >> 21) % 6u"
        if shape.array:
            text += f", (h >> 24) % {name}.get_array_size()"
        lane = 0 if shape.depth else lot.randrange(min(each.channels for each in TEXTURES if f"t{each.at}" in place.of.held))
        text = f"{name}.read({text})" + ("" if shape.depth else f".{LANES[lane]}")
        text = f"uint({text} * 4096.0f)" if shape.depth else f"uint({text})"

        def model(h):
            of = one(h)
            at = [mix((h + k) & WRAP) % side for k, side in enumerate(of.size)]
            layer = (h >> 24) % of.slices if of.array else 0
            if of.cube:
                layer = 6 * layer + (h >> 21) % 6
            return of.texel(0, layer, at, lane) & WRAP

        return text, model

    def sampled(self):
        """A texel's middle, a texture's size around it, by a sampler a structure holds."""
        flat = [text for text, held in TYPES.items() if text.startswith("texture2d<") and held[0].taken[0] == "float"]
        place = self.leaf(lambda of: isinstance(of, Handle) and of.text in flat)
        by = place and self.leaf(lambda of: of is SAMPLERS)
        if not by:
            return None
        name, one = self.temp(), self.texture(place)
        self.lines.append(f"{place.of.text} {name} = {place.text};")
        self.lines.append(f"int2 size = int2({name}.get_width(), {name}.get_height());")
        self.lines.append("int2 at = int2(mix(h) % (3 * size.x), mix(h + 1) % (3 * size.y)) - size;")
        text = f"uint({name}.sample({by.text}, (float2(at) + 0.5f) / float2(size), level(0)).x)"

        def model(h):
            of = one(h)
            buffer, offset = by.at(h)
            mode = "repeat" if self.buffers[buffer].words[offset] == "s0" else "clamp_to_edge"
            at = [mix((h + k) & WRAP) % (3 * side) - side for k, side in enumerate(of.size)]
            return of.texel(0, 0, [addressed(mode, x, side) for x, side in zip(at, of.size)], 0)

        return text, model

    def text(self):
        head = ["device uint *out [[buffer(0)]]", "constant uint *in [[buffer(1)]]"]
        for k, (of, space) in enumerate(zip(self.roots, self.spaces)):
            head.append(f"{'const device' if space == 'device' else 'constant'} {of.text} *b{k} [[buffer({k + 2})]]")
        head.append("uint i [[thread_position_in_grid]]")
        body, deep = [], 1
        for line in self.lines:
            deep -= line == "}"
            body.append("    " * deep + line)
            deep += line == "{"
        ahead = [of.declared() for of in reversed(self.structures)] + self.helpers
        head = (",\n    ").join(head)
        return "\n\n".join([*ahead, f"kernel void {self.name}({head}) {{\n" + "\n".join(body) + "\n}"])

    def rows(self):
        lines = [f"{self.name}\t1+0\t{self.buffers[1].line()}"]
        for held in self.buffers[2:]:
            bound = [k for k, of in enumerate(self.roots) if of.buffers[-1] is held]
            at = ",".join(f"{k + 2}+{AHEAD}" for k in bound) or "-"
            lines.append(f"{self.name}\t{at}\t{held.line()}")
        return lines

    def words(self):
        return [step(i) for i in range(THREADS) for step in self.steps]


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, f"walks_{k}") for k in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: kernels that read their way through argument buffers, drawn by lot by
// scripts/drawn-programs/argument_graphs.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint mix(uint x) {
    x = (x ^ x >> 15) * 0x2c1b3cedu;
    x = (x ^ x >> 12) * 0x297a2d39u;
    return x ^ x >> 15;
}
"""


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"
    loops = re.findall(r"\bfor \(uint k = 0; k < [1-3] && ", text)
    assert len(loops) == len(re.findall(r"\b(?:for|while|goto|do)\b", re.sub(r"//.*", "", text))), "a loop unbounded"
    return text


def fixtures():
    source = "// metal-source: shader_programs/argument_graphs"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    rows = [line for one in kernels(SEED, COUNT) for line in one.rows()]
    return {
        FIXTURES / "argument_graphs.metal": module(SEED, COUNT),
        FIXTURES / "argument_graphs_o0.metal": "\n".join(unoptimized),
        ROWS: "\n".join(rows) + "\n",
    }


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for path, text in fixtures().items():
            path.write_text(text)
    elif args == ["--check"]:
        stale = [path.name for path, text in fixtures().items() if path.read_text() != text]
        if stale:
            sys.exit(f"not as written: {', '.join(stale)}")
    elif len(args) >= 2:
        drawn = kernels(int(args[0]), int(args[1]))
        if "--words" in args:
            for kernel in drawn:
                print(kernel.name, *kernel.words())
        elif "--rows" in args:
            print("\n".join(line for kernel in drawn for line in kernel.rows()))
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
