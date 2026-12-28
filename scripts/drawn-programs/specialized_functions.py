#!/usr/bin/env python3
"""Draw kernels over function constants, with the values they are specialized with and the words a model
gives for each.

A kernel has four to nine function constants of its own, scalars and vectors of every type, and some
program-scope constants worked out from them: numbers, vectors, comparisons, and a value that stands in
for a constant left without one. It uses them as a loop's count, a switch's or a branch's condition, an
index into a vector, a table or a local array, a shift, an operand, an argument, and in a function it
calls; and it may take a buffer and a texture that a constant declares. Each kernel is made three times,
with values of their own, among them zeros, the ends of a type's range, and none at all.

What holds in every kernel: a constant is read only where the text asks first whether it has a value, or
in a specialization that gives it one; an index is masked to its array; a number is whole and small enough
for its type to hold; so each word has one answer. A loop takes seven steps at most by its own text.

The conformance cases `functions-specialized-by-lot` run the fixture `shader_programs/specialized_lots`
over the lines of `specialized-functions.tsv`.

Usage:
  specialized_functions.py SEED COUNT [--list|--words]   print a module of COUNT kernels, the values they
                                                         are specialized with, or their words
  specialized_functions.py --fixtures                    rewrite the committed fixture and lines
  specialized_functions.py --check                       fail where one is not so written
"""

import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linked_functions import FLOATS, INTEGERS, Number, signed  # noqa: E402
from sampled_textures import TEXTURES  # noqa: E402
from walked_structures import FIXTURES, WRAP  # noqa: E402

SEED, COUNT, SETS, THREADS = 1, 24, 3, 16
NAME = "specialized_lots"
WORDS = 4
GIVEN = [7, 1, 0x10, 3, 0x80000001, 12, 0xFFFF, 5]
EXTRA = [0x01010101 * k ^ 0x9E3779B9 for k in range(1, 9)]
HEAD = """// metal-std: metal4.0
//
// Owned fixture: kernels over function constants, drawn by lot by
// scripts/drawn-programs/specialized_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""
PACKS = {"uint": "I", "int": "i", "ushort": "H", "short": "h", "uchar": "B", "char": "b", "ulong": "Q", "long": "q",
         "float": "f", "half": "e", "bool": "?"}  # fmt: skip


def as_uint(of, value):
    """The text and the value of a lane of type `of` as a `uint`."""
    word = value & (1 << 64) - 1
    return (word ^ word >> 32) & WRAP if of in ("ulong", "long") else word & WRAP


def uint_text(of, text):
    if of in ("ulong", "long"):
        return f"uint(ulong({text}) ^ ulong({text}) >> 32)"
    return f"uint(int({text}))" if of in FLOATS else f"uint({text})"


def number(lot):
    of = lot.choice([*INTEGERS, *FLOATS, "bool", "bool", "uint", "uint", "int", "float"])
    return Number(of, 1 if lot.random() < 0.55 else lot.randrange(2, 5))


def narrow(ty):
    """`ty`, or two lanes of it: Metal's compiler service ends at a constant of three 64-bit numbers."""
    return Number(ty.of, min(ty.lanes, 2)) if ty.of in ("ulong", "long") else ty


class Constant:
    """A function constant: `held` is its value in each specialization, `None` where it has none."""

    def __init__(self, lot, name, index, ty=None):
        self.name, self.index, self.ty = name, index, narrow(ty or number(lot))
        self.held = [self.value(lot) for _ in range(SETS)]
        # What stands in where it has no value.
        self.other = None
        if lot.random() < 0.3:
            self.held[lot.randrange(SETS)] = None
            self.other = self.ty.made(lot.randrange(1 << 32))

    def value(self, lot):
        way = lot.random()
        if way < 0.15:
            return [0] * self.ty.lanes
        if way < 0.3 and self.ty.of in INTEGERS:
            bits = INTEGERS[self.ty.of]
            ends = [signed(1 << abs(bits) - 1, bits), signed((1 << abs(bits)) - 1, bits), signed((1 << abs(bits) - 1) - 1, bits)]
            return [lot.choice(ends) for _ in range(self.ty.lanes)]
        if way < 0.6 and self.ty.of != "bool":
            return [lot.randrange(9) for _ in range(self.ty.lanes)]
        return self.ty.made(lot.randrange(1 << 32))

    def literal(self, value):
        ones = []
        for lane in value:
            if self.ty.of == "bool":
                ones.append("true" if lane else "false")
            elif self.ty.of in FLOATS:
                ones.append(f"{lane}.0{'h' if self.ty.of == 'half' else 'f'}")
            elif self.ty.of in ("ulong", "long"):
                ones.append(f"{self.ty.of}({lane & (1 << 64) - 1}ul)")
            else:
                ones.append(f"{self.ty.of}({lane & WRAP}u)")
        return ones[0] if len(ones) == 1 else f"{self.ty.loose}({', '.join(ones)})"

    def declared(self):
        lines = [f"constant {self.ty.name} {self.name}{'_given' if self.other else ''} [[function_constant({self.index})]];"]
        if self.other:
            given = f"{self.name}_given"
            lines.append(f"constant {self.ty.name} {self.name} = is_function_constant_defined({given}) ? {given} : {self.literal(self.other)};")
        return lines

    def at(self, which):
        held = self.held[which]
        return self.other if held is None else held

    def lane(self, lot):
        """A lane as a `uint`: its text, and its value in a specialization."""
        k = lot.randrange(self.ty.lanes)
        text = f"{self.name}[{k}]" if self.ty.lanes > 1 and lot.random() < 0.3 else self.name + (f".{'xyzw'[k]}" if self.ty.lanes > 1 else "")
        return uint_text(self.ty.of, text), lambda which: as_uint(self.ty.of, self.at(which)[k])


class Expression:
    """A `uint` of lanes of constants and literals."""

    def __init__(self, lot, constants, deep=2):
        self.text, self.value = self.draw(lot, constants, deep)

    def draw(self, lot, constants, deep):
        if deep == 0 or lot.random() < 0.2:
            if lot.random() < 0.25:
                literal = lot.choice([0, 1, 3, 31, 255, 0x80000000, lot.randrange(1 << 32)])
                return f"{literal}u", lambda which: literal
            return lot.choice(constants).lane(lot)
        (a, va), (b, vb) = (self.draw(lot, constants, deep - 1) for _ in range(2))
        way = lot.choice(["+", "-", "*", "^", "&", "|", ">>", "<<", "?", "less", "/"])
        if way == "?":
            c, vc = self.draw(lot, constants, 0)
            return f"(({c} & 1u) != 0 ? {a} : {b})", lambda which: va(which) if vc(which) & 1 else vb(which)
        if way == "less":
            return f"({a} < {b} ? {a} : {b})", lambda which: min(va(which), vb(which))
        if way in ("<<", ">>"):
            shift = lambda which: va(which) >> (vb(which) & 31) if way == ">>" else va(which) << (vb(which) & 31) & WRAP
            return f"({a} {way} ({b} & 31u))", shift
        if way == "/":
            return f"({a} / ({b} | 1u))", lambda which: va(which) // (vb(which) | 1)
        joined = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y, "^": lambda x, y: x ^ y}
        joined |= {"&": lambda x, y: x & y, "|": lambda x, y: x | y}
        return f"({a} {way} {b})", lambda which: joined[way](va(which), vb(which)) & WRAP


class Derived(Constant):
    """A program-scope constant worked out from the others."""

    def __init__(self, lot, name, constants, ty=None):
        self.name, self.ty, self.other = name, ty or number(lot), None
        self.lanes = [Expression(lot, constants) for _ in range(self.ty.lanes)]
        self.split = lot.randrange(2, 30)

    def declared(self):
        of, lanes = self.ty.of, []
        for one in self.lanes:
            if of == "bool":
                lanes.append(f"({one.text} & 31u) < {self.split}u")
            elif of in FLOATS:
                lanes.append(f"{of}(int({one.text} & 511u) - 256)")
            else:
                lanes.append(f"{of}({one.text})")
        text = lanes[0] if len(lanes) == 1 else f"{self.ty.loose}({', '.join(lanes)})"
        return [f"constant {self.ty.name} {self.name} = {text};"]

    def at(self, which):
        words = [one.value(which) for one in self.lanes]
        if self.ty.of == "bool":
            return [int((word & 31) < self.split) for word in words]
        if self.ty.of in FLOATS:
            return [(word & 511) - 256 for word in words]
        return [signed(word, INTEGERS[self.ty.of]) for word in words]


class Fold:
    """A constant's lanes are folded into the word."""

    def __init__(self, lot, kernel):
        self.of = lot.choice(kernel.all)

    def lines(self):
        return self.of.ty.fold("s", self.of.name)

    def run(self, s, i, which):
        return self.of.ty.folded(s, self.of.at(which))


class On:
    """The word goes on by a constant's number, by one of six ways."""

    def __init__(self, lot, kernel):
        self.text, self.value = lot.choice(kernel.all).lane(lot)
        self.how = lot.choice(["loop", "loop", "shift", "add", "scale", "choose"])
        self.by, self.add = lot.randrange(3, 99, 2), lot.randrange(99)

    def lines(self):
        c = self.text
        return {
            "loop": [f"for (uint k = 0; k < ({c} & 7u); k++) {{", f"    s = s * {self.by}u + k;", "}"],
            "shift": [f"s = (s >> ({c} & 31u)) + s * {self.by}u;"],
            "add": [f"s = s * {self.by}u + {c};"],
            "scale": [f"s = (s ^ {self.add}u) * ({c} | 1u);"],
            "choose": [f"s = s * {self.by}u + (({c} & 1u) != 0 ? s >> 7u : {self.add}u);"],
        }[self.how]

    def run(self, s, i, which):
        c = self.value(which)
        if self.how == "loop":
            for k in range(c & 7):
                s = (s * self.by + k) & WRAP
            return s
        if self.how == "shift":
            return ((s >> (c & 31)) + s * self.by) & WRAP
        if self.how == "add":
            return (s * self.by + c) & WRAP
        if self.how == "scale":
            return (s ^ self.add) * (c | 1) & WRAP
        return (s * self.by + (s >> 7 if c & 1 else self.add)) & WRAP


class Arms:
    """A switch over a constant, or a branch on one."""

    def __init__(self, lot, kernel):
        whole = [one for one in kernel.all if one.ty.lanes == 1 and one.ty.of in INTEGERS and "long" not in one.ty.of]
        self.over = lot.choice(whole) if whole and lot.random() < 0.7 else None
        self.text, self.value = lot.choice(kernel.all).lane(lot)
        labels = {self.over.at(which)[0] for which in range(SETS)} | {lot.randrange(9)} if self.over else {0, 1}
        labels = [label for label in sorted(labels) if lot.random() < 0.8 or not self.over]
        self.arms = {label: On(lot, kernel) for label in labels}
        self.falls = {label for label in labels if self.over and lot.random() < 0.3}
        self.last = On(lot, kernel)

    def lines(self):
        def inside(one):
            return ["    " + line for line in one.lines()]

        if self.over is None:
            return [f"if (({self.text} & 1u) != 0) {{", *inside(self.arms[1]), "} else {", *inside(self.arms[0]), "}"]
        out = [f"switch ({self.over.name}) {{"]
        for label, one in self.arms.items():
            at = f"{label & WRAP}u" if self.over.ty.of == "uint" else f"int({label & WRAP}u)"
            out += [f"case {at}:", *inside(one)] + ([] if label in self.falls else ["    break;"])
        return [*out, "default:", *inside(self.last), "    break;", "}"]

    def run(self, s, i, which):
        if self.over is None:
            return self.arms[self.value(which) & 1].run(s, i, which)
        now = False
        for label, one in self.arms.items():
            now = now or label == self.over.at(which)[0]
            if now:
                s = one.run(s, i, which)
                if label not in self.falls:
                    return s
        return self.last.run(s, i, which)


class Look:
    """A table, a local array or a constant's own lane at an index a constant gives."""

    def __init__(self, lot, kernel):
        self.text, self.value = lot.choice(kernel.all).lane(lot)
        wide = [one for one in kernel.all if one.ty.lanes in (2, 4)]
        self.how = lot.choice(["table", "local"] + ["lane"] * 2 * bool(wide))
        self.of, self.kernel = lot.choice(wide) if wide else None, kernel
        self.by = lot.randrange(3, 99, 2)

    def lines(self):
        if self.how == "table":
            return [f"s = s * {self.by}u + {self.kernel.name}_table[({self.text} + s) & 7u];"]
        if self.how == "local":
            return ["{", "    uint held[4] = {s, s * 3u, s >> 5u, i};", f"    held[(s >> 9u) & 3u] ^= {self.by}u;",
                    f"    s = s * {self.by}u + held[{self.text} & 3u];", "}"]  # fmt: skip
        lane = uint_text(self.of.ty.of, f"{self.of.name}[({self.text} ^ i) & {self.of.ty.lanes - 1}u]")
        return [f"s = s * {self.by}u + {lane};"]

    def run(self, s, i, which):
        c = self.value(which)
        if self.how == "table":
            more = self.kernel.table[(c + s) & 7]
        elif self.how == "local":
            held = [s, s * 3 & WRAP, s >> 5, i]
            held[s >> 9 & 3] ^= self.by
            more = held[c & 3]
        else:
            more = as_uint(self.of.ty.of, self.of.at(which)[(c ^ i) & self.of.ty.lanes - 1])
        return (s * self.by + more) & WRAP


class Asked:
    """What a function constant declares, read where it is there."""

    def __init__(self, lot, kernel):
        self.kernel, self.what = kernel, lot.choice(["more", "image"])
        self.by = lot.randrange(3, 99, 2)
        if self.what not in kernel.takes:
            flags = [one for one in kernel.all if one.ty.of == "bool" and one.ty.lanes == 1]
            kernel.takes[self.what] = lot.choice(flags)

    def lines(self):
        read = {"more": "more[s & 7u]", "image": "image.read(uint2(s & 15u, s >> 4 & 3u)).x"}[self.what]
        return [f"if ({self.kernel.takes[self.what].name}) {{", f"    s = s * {self.by}u + {read};", "}"]

    def run(self, s, i, which):
        if not self.kernel.takes[self.what].at(which)[0]:
            return s
        read = EXTRA[s & 7] if self.what == "more" else TEXTURES[2].texel(0, 0, (s & 15, s >> 4 & 3), 0)
        return (s * self.by + read) & WRAP


class Called:
    """Statements in a function that reads the constants itself."""

    def __init__(self, lot, kernel):
        self.name = f"{kernel.name}_f{len(kernel.functions)}"
        self.body = [lot.choice([Fold, On, On, Arms])(lot, kernel) for _ in range(lot.randrange(1, 4))]
        kernel.functions.append(self)

    def text(self):
        lines = [line for one in self.body for line in one.lines()]
        return "\n".join([f"static uint {self.name}(uint s, uint i) {{", *("    " + line for line in lines), "    return s;", "}"])

    def lines(self):
        return [f"s = {self.name}(s, i);"]

    def run(self, s, i, which):
        for one in self.body:
            s = one.run(s, i, which)
        return s


class Kernel:
    def __init__(self, lot, at):
        self.name, self.takes, self.functions = f"special_{at}", {}, []
        base = at * 16
        self.own = [Constant(lot, f"c{at}_{k}", base + k) for k in range(lot.randrange(3, 9))]
        self.own.append(Constant(lot, f"c{at}_{len(self.own)}", base + len(self.own), Number("bool")))
        lot.shuffle(self.own)
        self.derived = []
        for k in range(lot.randrange(1, 5)):
            self.derived.append(Derived(lot, f"d{at}_{k}", self.own + self.derived))
        self.derived.append(Derived(lot, f"d{at}_{len(self.derived)}", self.own + self.derived, Number("bool")))
        self.all = self.own + self.derived
        self.table = [lot.randrange(1 << 32) for _ in range(8)]
        self.by = lot.randrange(3, 1 << 16, 2)
        ways = [Fold, Fold, On, On, On, Arms, Arms, Look, Look, Asked, Called]
        self.body = [lot.choice(ways)(lot, self) for _ in range(lot.randrange(5, 10))]

    def text(self):
        out = [line for one in self.all for line in one.declared()]
        table = ", ".join(f"{word}u" for word in self.table)
        out.append(f"constant uint {self.name}_table[8] = {{{table}}};")
        out += [one.text() for one in self.functions]
        head = ["device uint4 *out [[buffer(0)]]", "constant uint *given [[buffer(1)]]"]
        if "more" in self.takes:
            head.append(f"constant uint *more [[buffer(2), function_constant({self.takes['more'].name})]]")
        if "image" in self.takes:
            head.append(f"texture2d<ushort> image [[texture(0), function_constant({self.takes['image'].name})]]")
        head.append("uint i [[thread_position_in_grid]]")
        joined = ",\n    ".join(head)
        lines = [f"uint s = given[i & 7u] ^ i * {self.by}u, told[{WORDS}] = {{}};"]
        for at, one in enumerate(self.body):
            lines += [*one.lines(), f"told[{at % WORDS}] ^= s;"]
        lines.append("out[i] = uint4(told[0], told[1], told[2], told[3]);")
        return "\n".join([*out, f"kernel void {self.name}({joined}) {{", *("    " + line for line in lines), "}"])

    def line(self, which):
        """A specialization: the kernel, its constants as index, type and bytes, and what it takes."""
        held = []
        for one in sorted(self.own, key=lambda one: one.index):
            if one.held[which] is not None:
                value = one.held[which] + [0] * (one.ty.lanes == 3)
                held.append(f"{one.index}:{one.ty.loose}:{struct.pack(f'<{len(value)}{PACKS[one.ty.of]}', *value).hex()}")
        takes = [what for what, flag in self.takes.items() if flag.at(which)[0]]
        return f"{self.name}\t{' '.join(held)}\t{' '.join(sorted(takes)) or '-'}\n"

    def words(self, which):
        out = []
        for i in range(THREADS):
            s, left = GIVEN[i & 7] ^ i * self.by & WRAP, [0] * WORDS
            for at, one in enumerate(self.body):
                s = one.run(s, i, which)
                left[at % WORDS] ^= s
            out += left
        return out


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, at) for at in range(count)]


def module(seed, count):
    return "\n".join([HEAD] + [one.text() + "\n" for one in kernels(seed, count)])


def lines(seed, count):
    return "".join(one.line(which) for one in kernels(seed, count) for which in range(SETS))


LIST = FIXTURES.parents[3] / "metal2vulkan-conformance/specialized-functions.tsv"


def written():
    """What each file the script writes holds."""
    head = ["// metal-std: metal4.0", "// metal-optimize: off", f"// metal-source: shader_programs/{NAME}", ""]
    return {
        LIST: lines(SEED, COUNT),
        FIXTURES / f"{NAME}.metal": module(SEED, COUNT),
        FIXTURES / f"{NAME}_o0.metal": "\n".join(head),
    }


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for path, text in written().items():
            path.write_text(text)
    elif args == ["--check"]:
        stale = [path.name for path, text in written().items() if path.read_text() != text]
        if stale:
            sys.exit(f"not as written: {', '.join(stale)}")
    elif len(args) >= 2:
        seed, count = int(args[0]), int(args[1])
        if "--words" in args:
            for one in kernels(seed, count):
                for which in range(SETS):
                    print(f"{one.name}/{which}", *one.words(which))
        else:
            print((lines if "--list" in args else module)(seed, count), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
