#!/usr/bin/env python3
"""Draw object, mesh and fragment functions over drawn payloads and outputs, with the pixels a model gives.

An object function fills a payload of numbers of every type and width, their packed vectors, matrices,
arrays and structures, an element a thread, and changes some of it behind barriers: a lane, a member
through a copy of it, the whole payload through a copy. The mesh function of each threadgroup it launches
adds what it reads of the payload, at fixed places, at places the run works out and in loops, into four
sums; makes one, two or four quads, whose vertices and primitives carry outputs of drawn types made of
these sums; and sets vertices, indices, primitives and their count by drawn calls, a thread each or all of
them. The fragment function adds what it takes of both into the four words of a pixel. Every seventh
pipeline has no object function.

What holds in every pipeline: an element has one writer between two barriers, a number in the payload is
whole and below 128, one an output carries below 64, and each quad fills two columns of pixels of its own.

The conformance case `mesh-payloads-drawn-by-lot` runs the fixture `shader_programs/mesh_payloads`. It has no
twin built without optimization: Metal's compiler ends there on an object function that calls another.

Usage:
  mesh_payloads.py SEED COUNT [--words]   print a module of COUNT pipelines, or the words of each
  mesh_payloads.py --fixtures             rewrite the committed fixture
  mesh_payloads.py --check                fail where it is not so written
"""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_links import FLOATS, LANES  # noqa: E402
from walked_structures import FIXTURES  # noqa: E402

SEED, COUNT, DOWN = 1, 24, 4
NARROW = ["float", "half", "int", "uint", "short", "ushort"]
NUMBERS = [*NARROW, "char", "uchar", "long", "ulong"]
CORNERS = [0, 1, 2, 2, 1, 3]
FIXTURE = FIXTURES / "mesh_payloads.metal"


def shape(at):
    """How pipeline `at` is drawn: whether it has an object function, the threadgroups of the draw, the ones
    each launches, the threads of each kind and the quads of a mesh. The suite's case works out the same."""
    launched = at % 7 != 6
    groups, meshes = 1 + at % 2 if launched else 1, 1 + at // 2 % 2
    return launched, groups, meshes, [1, 2, 4, 7][at % 4], [1, 2, 4, 5][at // 4 % 4], [1, 2, 4][at % 3]


class Type:
    """A type: its name, its numbers' type, the lanes of a column and the columns of a matrix."""

    def __init__(self, name, number, lanes, columns=0):
        self.name, self.number, self.lanes, self.columns = name, number, lanes, columns
        self.size = lanes * (columns or 1)

    @staticmethod
    def drawn(lot, numbers):
        number, lanes, way = lot.choice(numbers), lot.choice([1, 1, 2, 3, 4]), lot.random()
        if numbers is NUMBERS and way < 0.15:
            lanes = lot.choice([2, 3, 4])
            return Type(f"packed_{number}{lanes}", number, lanes)
        if numbers is NUMBERS and way < 0.25:
            number, columns, lanes = lot.choice(FLOATS), lot.choice([2, 3, 4]), lot.choice([2, 3, 4])
            return Type(f"{number}{columns}x{lanes}", number, lanes, columns)
        return Type(number + (str(lanes) if lanes > 1 else ""), number, lanes)

    def made(self, values):
        """The text of one whose numbers are `values`."""
        cast = [f"{self.number}({value})" for value in values]
        if not self.columns:
            return f"{self.name}({', '.join(cast if self.size > 1 else values)})"
        columns = [cast[at : at + self.lanes] for at in range(0, self.size, self.lanes)]
        return f"{self.name}({', '.join(f'{self.number}{self.lanes}({', '.join(one)})' for one in columns)})"

    def lane(self, lot, text, at):
        """The text of number `at` of the value `text`."""
        dot = lot.choice([f".{LANES[at % self.lanes]}"] * 3 + [f"[by[{at % self.lanes}]]"])
        if self.columns:
            return f"{text}[{at // self.lanes}]{dot}"
        return text if self.lanes == 1 else text + dot

    def word(self, text):
        return f"uint(rint({text}))" if self.number in FLOATS else f"uint({text})"


class Pipeline:
    """A drawn pipeline: its text, and the model of its pixels."""

    def __init__(self, lot, at):
        self.lot, self.at = lot, at
        self.launched, self.groups, self.meshes, self.objects, self.threads, self.quads = shape(at)
        # A payload's members: the path to each and its type, and the elements of an array.
        self.members, self.held, self.parts = [], {}, []
        if self.launched:
            self.parts += [self.payload(), self.object()]
        self.sums = [[[mesh] * 4 for mesh in range(self.meshes)] for _ in range(self.groups)]
        self.outputs()
        self.parts += [self.mesh(), self.fragment()]

    def any(self, threads):
        """A thread of the group, which does what one does alone."""
        return f"if (t == {self.lot.randrange(threads)})"

    def payload(self):
        lot, inner, lines = self.lot, [], ["uint who;"]
        for k in range(lot.randrange(1, 8)):
            if lot.random() < 0.2:
                name, times = f"Inner{self.at}_{k}", lot.choice([0, 2, 3])
                held = range(lot.randrange(1, 4))
                held = [(f"i{j}", Type.drawn(lot, NUMBERS), lot.choice([0, 0, 2, 3])) for j in held]
                inner.append(self.block(f"struct {name}", [self.member(*one) for one in held]) + ";")
                lines.append(f"{name} m{k}{f'[{times}]' if times else ''};")
                for one in range(times or 1):
                    path = f"m{k}{f'[{one}]' if times else ''}"
                    self.members += [(f"{path}.{x}", ty, count) for x, ty, count in held]
            else:
                self.members.append((f"m{k}", Type.drawn(lot, NUMBERS), lot.choice([0, 0, 0, 2, 3, 5, 9, 17])))
                lines.append(self.member(*self.members[-1]))
        lot.shuffle(lines)
        return "\n\n".join([*inner, self.block(f"struct Payload{self.at}", lines) + ";"])

    @staticmethod
    def member(name, ty, count):
        return f"{ty.name} {name}{f'[{count}]' if count else ''};"

    @staticmethod
    def block(head, lines):
        return f"{head} {{\n" + "\n".join(f"    {line}" for line in lines) + "\n}"

    def leaf(self):
        """One value of the payload: where the model holds a number of it, its type, its text and the number."""
        lot = self.lot
        path, ty, count = lot.choice(self.members)
        element, at, place = 0, lot.randrange(ty.size), ""
        if count:
            element = lot.randrange(count)
            place = lot.choice([f"[{element}]", f"[by[{element}]]", f"[(by[1] * {element + count}) % {count}]"])
        return (path, element, at), ty, f"q.{path}{place}", at

    def object(self):
        lot, lines = self.lot, []
        for path, ty, count in self.members:
            parts = [(lot.randrange(1, 12), lot.randrange(3), lot.randrange(3)) for _ in range(ty.size)]
            for element in range(count or 1):
                for at, (first, each, by) in enumerate(parts):
                    numbers = [first + each * group + by * element for group in range(self.groups)]
                    self.held[path, element, at] = numbers
            made, way = ty.made([f"{first} + {each} * g.x + {by} * i" for first, each, by in parts]), lot.random()
            if not count:
                lines.append(f"{self.any(self.objects)} {{ uint i = 0; q.{path} = {made}; }}")
            elif way < 0.4:
                lines.append(f"{self.any(self.objects)} for (uint i = 0; i < {count}; i++) q.{path}[i] = {made};")
            elif way < 0.8:
                lines.append(f"for (uint i = t; i < {count}; i += {self.objects}) q.{path}[i] = {made};")
            else:
                each = [f"{{ uint i = {one}; q.{path}[by[{one}]] = {made}; }}" for one in range(count)]
                lines.append(f"{self.any(self.objects)} {{ {' '.join(each)} }}")
        lines.append(f"{self.any(self.objects)} q.who = g.x + by[0];")  # `by[0]` is 0, and no buffer stands bound unused
        lot.shuffle(lines)
        for _ in range(lot.randrange(0, 5)):
            lines += ["threadgroup_barrier(mem_flags::mem_object_data);", self.change()]
        lines.append(f"{self.any(self.objects)} mg.set_threadgroups_per_grid(uint3({self.meshes}, 1, 1));")
        arguments = [
            f"object_data Payload{self.at} &q [[payload]]",
            "mesh_grid_properties mg",
            f"{lot.choice(['uint', 'ushort'])} t [[thread_index_in_threadgroup]]",
            "uint3 g [[threadgroup_position_in_grid]]",
            "constant uint *by [[buffer(0)]]",
        ]
        lot.shuffle(arguments)
        return self.block(f"[[object]] void launches_{self.at}({', '.join(arguments)})", lines)

    def change(self):
        """One thread's change of a number that every thread has written."""
        lot, one, way = self.lot, self.any(self.objects), self.lot.random()
        (key, ty, text, at), (other, taken, given, by) = self.leaf(), self.leaf()
        copied = text.replace("q.", "held.", 1)
        if way < 0.4:
            more, lane = lot.randrange(1, 4), ty.lane(lot, text, at)
            self.held[key] = [number + more for number in self.held[key]]
            return f"{one} {lane} = {ty.number}({lane} + {ty.number}({more}));"
        if way < 0.7:
            self.held[key] = self.held[other]
            return f"{one} {ty.lane(lot, text, at)} = {ty.number}({taken.word(taken.lane(lot, given, by))});"
        self.held[key] = [5] * self.groups
        if way < 0.85:
            return f"{one} {{ {ty.name} held = {text}; {ty.lane(lot, 'held', at)} = {ty.number}(5); {text} = held; }}"
        return f"{one} {{ Payload{self.at} held = q; {ty.lane(lot, copied, at)} = {ty.number}(5); q = held; }}"

    def outputs(self):
        """What a vertex and a primitive carry."""
        lot = self.lot
        said = ["", "", "[[flat]]", "[[center_perspective]]", "[[center_no_perspective]]", "[[centroid_perspective]]"]

        def drawn(name, count):
            types = [Type.drawn(lot, NARROW) for _ in range(count)]
            flat = {True: lambda: lot.choice(said), False: lambda: "[[flat]]"}
            if name == "p":
                flat = {True: lambda: lot.choice(["", "[[flat]]"]), False: lambda: lot.choice(["", "[[flat]]"])}
            return [(f"{name}{k}", ty, flat[ty.number in FLOATS]()) for k, ty in enumerate(types)]

        self.vertices = drawn("v", lot.randrange(0, 7))
        self.primitives = drawn("p", lot.randrange(1, 5)) if lot.random() < 0.5 else []
        if not self.vertices and not self.primitives:
            self.vertices = drawn("v", 2)
        line = lambda x, ty, said: f"{ty.name} {x} {said}".rstrip() + ";"  # noqa: E731
        lines = ["float4 pos [[position]];", *(line(*one) for one in self.vertices)]
        self.parts.append(self.block(f"struct Vertex{self.at}", lines) + ";")
        if self.primitives:
            lines = [line(*one) for one in self.primitives]
            self.parts.append(self.block(f"struct Primitive{self.at}", lines) + ";")

    def add(self, into, number):
        """Adds to sum `into` what `number` gives of each threadgroup of the object function."""
        for group, meshes in enumerate(self.sums):
            for sums in meshes:
                sums[into] += number(group)

    def sum(self):
        """A step of a mesh function: what it adds of the payload."""
        lot, held = self.lot, self.held
        into, times, way = lot.randrange(4), lot.randrange(1, 4), lot.random()
        (key, ty, text, at), (other, taken, given, by) = self.leaf(), self.leaf()
        lists = [one for one in self.members if one[2]]
        s, read = f"s.{LANES[into]} +=", ty.word(ty.lane(lot, text, at))
        if way < 0.5:
            self.add(into, lambda group: times * held[key][group])
            return f"{s} {times} * {read};"
        if way < 0.65:
            past = lot.randrange(8)
            self.add(into, lambda group: times * held[key][group] * (held[other][group] > past))
            return f"if ({taken.word(taken.lane(lot, given, by))} > {past}) {s} {times} * {read};"
        if way < 0.8 and lists:
            path, ty, count = lot.choice(lists)
            at = lot.randrange(ty.size)
            self.add(into, lambda group: sum(held[path, one, at][group] for one in range(count)))
            return f"for (uint i = 0; i < {count}; i++) {s} {ty.word(ty.lane(lot, f'q.{path}[i]', at))};"
        self.add(into, lambda group: held[key][group])
        if way < 0.9:
            return f"{{ {ty.name} held = {text}; {s} {ty.word(ty.lane(lot, 'held', at))}; }}"
        read = ty.word(ty.lane(lot, text.replace("q.", "held.", 1), at))
        return f"{{ Payload{self.at} held = q; {s} {read}; }}"

    def filled(self, outputs):
        """The text that fills an output structure of quad `z`; the model keeps how in `self.carried`."""
        lines = []
        for name, ty, _ in outputs:
            made = [(self.lot.randrange(4), self.lot.randrange(1, 5), self.lot.randrange(9)) for _ in range(ty.size)]
            values = [f"(s.{LANES[lane]} + z * {each} + {more}) & 63" for lane, each, more in made]
            lines.append(f"o.{name} = {ty.name}({', '.join(values)});")
            for at, how in enumerate(made):
                self.carried[name, at] = how
        self.lot.shuffle(lines)
        return " ".join(lines)

    def mesh(self):
        lot, at, quads = self.lot, self.at, self.quads
        self.carried = {}
        lines = ["uint4 s = 0;"]
        lines += [self.sum() for _ in range(lot.randrange(2, 10) if self.launched else 0)]
        lines.append("s += g.x + by[0];")
        primitive = f"Primitive{at}" if self.primitives else "void"
        most = f"{4 * quads + lot.choice([0, 0, 3])}, {2 * quads + lot.choice([0, 0, 1])}"
        self.taken = f"mesh<Vertex{at}, {primitive}, {most}, topology::triangle> m"
        column = f"(({'q.who' if self.launched else '0'} * {self.meshes} + g.x) * {quads} + z)"
        across = f"-1.0f + 2.0f * float({column} + (v & 1)) / {self.groups * self.meshes * quads}.0f"
        place = f"float4({across}, (v & 2) ? 1.0f : -1.0f, 0.5f, 1.0f)"
        vertex = f"uint v = i & 3, z = i / 4; Vertex{at} o; o.pos = {place}; {self.filled(self.vertices)}"
        sets = [f"for (uint i = t; i < {4 * quads}; i += {self.threads}) {{ {vertex} m.set_vertex(i, o); }}"]
        sets.append(self.indices())
        if self.primitives:
            each = f"uint z = i / 2; Primitive{at} o; {self.filled(self.primitives)} m.set_primitive(i, o);"
            sets.append(f"for (uint i = t; i < {2 * quads}; i += {self.threads}) {{ {each} }}")
        sets.append(f"{self.any(self.threads)} m.set_primitive_count({2 * quads});")
        lot.shuffle(sets)
        payload, helper = f"const object_data Payload{at} &q", []
        if lot.random() < 0.25:
            taken = ", ".join([self.taken, "uint4 s", "uint t", "uint3 g", *[payload] * self.launched])
            helper = [self.block(f"static void sets_{at}({taken})", sets)]
            sets = [f"sets_{at}(m, s, t, g{', q' * self.launched});"]
        arguments = [
            self.taken,
            f"{lot.choice(['uint', 'ushort'])} t [[thread_index_in_threadgroup]]",
            "uint3 g [[threadgroup_position_in_grid]]",
            "constant uint *by [[buffer(0)]]",
            *[f"{payload} [[payload]]"] * self.launched,
        ]
        lot.shuffle(arguments)
        return "\n\n".join([*helper, self.block(f"[[mesh]] void makes_{at}({', '.join(arguments)})", [*lines, *sets])])

    def indices(self):
        """The calls that set each quad's six indices."""
        order, quads = [4 * z + corner for z in range(self.quads) for corner in CORNERS], self.quads
        way = self.lot.randrange(3)
        if way == 0:
            corners = f"const uint order[6] = {{{', '.join(map(str, CORNERS))}}};"
            each = f"{corners} m.set_index(i, uchar(i / 6 * 4 + order[i % 6]));"
            return f"for (uint i = t; i < {6 * quads}; i += {self.threads}) {{ {each} }}"
        if way == 1:
            calls = [f"m.set_index({k}, uchar({vertex}));" for k, vertex in enumerate(order)]
        else:
            calls = []
            for k in range(0, len(order), 4):
                four = order[k : k + 4]
                calls.append(f"m.set_indices({k}, uchar{len(four)}({', '.join(map(str, four))}));")
        return f"{self.any(self.threads)} {{ {' '.join(calls)} }}"

    def fragment(self):
        lot, at = self.lot, self.at
        taken = [(one, "v") for one in self.vertices] + [(one, "p") for one in self.primitives]
        nested, parts = lot.random() < 0.5, []
        if nested:
            lines = [f"Vertex{at} v;", *[f"Primitive{at} p;"] * bool(self.primitives)]
        else:
            taken = [one for one in taken if lot.random() < 0.8] or taken
            lot.shuffle(taken)
            lines = ["float4 pos [[position]];"]
            for (name, ty, said), _ in taken:
                lines.append(f"{ty.name} {name} {said or ('' if ty.number in FLOATS else '[[flat]]')}".rstrip() + ";")
        parts.append(self.block(f"struct Taken{at}", lines) + ";")
        words, self.told = [[] for _ in range(4)], []
        for (name, ty, _), part in taken:
            for lane in range(ty.size):
                into, times = lot.randrange(4), lot.randrange(1, 9)
                text = f"in.{part}.{name}" if nested else f"in.{name}"
                words[into].append(f"{times} * {ty.word(text + (f'.{LANES[lane]}' if ty.size > 1 else ''))}")
                self.told.append((into, times, self.carried[name, lane]))
        self.empty = [not one for one in words]
        told = f"return uint4({', '.join(' + '.join(one) or '9' for one in words)});"
        parts.append(self.block(f"fragment uint4 tells_{at}(Taken{at} in [[stage_in]])", [told]))
        return "\n\n".join(parts)

    def words(self):
        """The words of each pixel, row by row."""
        assert all(number < 128 for numbers in self.held.values() for number in numbers), "a char holds each"
        row = []
        for meshes in self.sums:
            for sums in meshes:
                for quad in range(self.quads):
                    pixel = [9 if empty else 0 for empty in self.empty]
                    for into, times, (lane, each, more) in self.told:
                        pixel[into] += times * ((sums[lane] + quad * each + more) & 63)
                    row += [*pixel, *pixel]
        return row * DOWN


HEAD = """// metal-std: metal4.0
//
// Owned fixture: object, mesh and fragment functions over payloads and outputs drawn by lot, by
// scripts/drawn-programs/mesh_payloads.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""


def pipelines(seed, count):
    lot = random.Random(seed)
    return [Pipeline(lot, at) for at in range(count)]


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(part for one in pipelines(seed, count) for part in one.parts) + "\n"
    code = text.removeprefix(HEAD)
    bounded = re.findall(r"\bfor \(uint i = \w+; i < \d+; i(?:\+\+| \+= [1-9]\d*)\)", code)
    assert len(bounded) == len(re.findall(r"\b(?:for|while|goto)\b", code)), "each loop has a bound in the text"
    return text


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        FIXTURE.write_text(module(SEED, COUNT))
    elif args == ["--check"]:
        if FIXTURE.read_text() != module(SEED, COUNT):
            sys.exit(f"not as written: {FIXTURE.name}")
    elif len(args) >= 2:
        if "--words" in args:
            for one in pipelines(int(args[0]), int(args[1])):
                print(f"makes_{one.at}", *one.words())
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
