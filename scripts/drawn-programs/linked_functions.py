#!/usr/bin/env python3
"""Draw kernels and the visible functions they link, with the words a model gives for each.

The functions stand in a library of their own, so the two sides meet at the signature alone. A function
takes one to five arguments and returns a value or nothing: numbers of every width, `bool` and vectors
by value; and pointers to them in the thread's, the threadgroup's, device and constant memory, a
reference, or a texture. Of the second set, structures of these too, by value or behind a pointer, with
arrays and packed vectors among their members. It folds
what it is given into a number, goes on by arithmetic, branches, loops and early returns, writes
through its pointers and reads back, and calls functions of the same library that come behind it. A
kernel makes its arguments from a number of the thread's, calls its functions one after the other, and
folds in what they return and leave behind their pointers.

What holds in every kernel: a thread's pointers lead to memory of its own, an index stays inside it, a
number is whole and small enough for its type to hold, and only values are folded, never the bytes
between them, so each word has one answer. A loop has its bound in the text, and holds no call.

The conformance case `functions-linked-by-lot` runs the fixtures `shader_programs/linked_lots*` over the
lines of `linked-lots.tsv`. A device test beside it holds the others, `shader_programs/linked_whole*`
and both sets built without optimization, to the digests of the words the model gives, the last field of a
line.

Usage:
  linked_functions.py SEED COUNT [--whole] [--callees|--list|--words]
                                                              print a module of COUNT kernels, the
                                                              library they link, the functions each
                                                              links and how deep they call, or their
                                                              words; of the set with structures
  linked_functions.py --fixtures                              rewrite the committed fixtures and lines
  linked_functions.py --check                                 fail where one is not so written
"""

import hashlib
import random
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampled_textures import TEXTURES  # noqa: E402
from walked_structures import FIXTURES, WRAP  # noqa: E402

SEED, COUNT, THREADS, GROUP = 1, 20, 32, 16
# The two sets: the names of their files and of their kernels.
NAMES = {False: ("linked_lots", "links"), True: ("linked_whole", "wholes")}
# The words of a thread, and the `ulong4`s of device and of threadgroup memory it has for itself.
WORDS, ROOM = 4, 32
GIVEN = [7, 1, 0x10, 3, 0x80000001, 12, 0xFFFF, 5]
INTEGERS = {"uint": 32, "int": -32, "ushort": 16, "short": -16, "uchar": 8, "char": -8, "ulong": 64, "long": -64}
FLOATS = {"float": 0xFFFFF, "half": 1023}
# The elements a pointer leads to.
MANY = 2
HEAD = """// metal-std: metal4.0
//
// Owned fixture: {what} drawn by lot by
// scripts/drawn-programs/linked_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""


def signed(value, bits):
    if bits > 0:
        return value & (1 << bits) - 1
    value &= (1 << -bits) - 1
    return value - (1 << -bits) if value >> -bits - 1 else value


class Number:
    """A number or a vector of them."""

    def __init__(self, of, lanes=1, packed=False):
        self.of, self.lanes = of, lanes
        self.name = ("packed_" if packed else "") + of + (str(lanes) if lanes > 1 else "")
        self.loose = of + (str(lanes) if lanes > 1 else "")

    def __eq__(self, other):
        return self.name == other.name

    def one(self, s, lane):
        """The text and the value function of lane `lane`, from the text `s` of a word."""
        by, shift = 2 * lane + 3, 5 + lane
        word = f"({s} * {by}u + {lane}u)"
        if self.of == "bool":
            return f"(({word} >> {shift}u & 1u) != 0)"
        if self.of in FLOATS:
            most = FLOATS[self.of]
            return f"{self.of}(int({word} >> {shift}u & {most}u) - {(most + 1) // 2})"
        if self.of in ("ulong", "long"):
            return f"{self.of}(ulong({word}) << 32 | ulong({word} ^ 0x5a5a5a5au))"
        return f"{self.of}({word} >> {shift}u)" if abs(INTEGERS[self.of]) < 32 else f"{self.of}({word})"

    def make(self, s):
        lanes = ", ".join(self.one(s, lane) for lane in range(self.lanes))
        return f"{self.loose}({lanes})" if self.lanes > 1 else lanes

    def made(self, s):
        out = []
        for lane in range(self.lanes):
            word = (s * (2 * lane + 3) + lane) & WRAP
            shift = 5 + lane
            if self.of == "bool":
                out.append(word >> shift & 1)
            elif self.of in FLOATS:
                most = FLOATS[self.of]
                out.append((word >> shift & most) - (most + 1) // 2)
            elif self.of in ("ulong", "long"):
                out.append(signed(word << 32 | word ^ 0x5A5A5A5A, INTEGERS[self.of]))
            else:
                bits = INTEGERS[self.of]
                out.append(signed(word >> shift if abs(bits) < 32 else word, bits))
        return out

    def fold(self, h, value):
        """The lines that fold the value of the text `value` into the word `h`."""
        lanes = [f"{value}[{lane}]" for lane in range(self.lanes)] if self.lanes > 1 else [value]
        word = {"ulong": "uint({0} ^ {0} >> 32)", "long": "uint(ulong({0}) ^ ulong({0}) >> 32)"}
        word |= {"float": "uint(int({0}))", "half": "uint(int({0}))"}
        return [f"{h} = {h} * 31u + {word.get(self.of, 'uint({0})').format(lane)};" for lane in lanes]

    def folded(self, h, value):
        for lane in value:
            word = lane & (1 << 64) - 1
            h = (h * 31 + (word ^ word >> 32 if self.of in ("ulong", "long") else word)) & WRAP
        return h


class Record:
    """A structure."""

    def __init__(self, name, members):
        self.name, self.members = name, members

    def text(self):
        many = [f"    {ty.name} {name}{f'[{count}]' if count else ''};" for name, ty, count in self.members]
        lines = ["{", f"    {self.name} v;"]
        for at, (name, ty, count) in enumerate(self.members):
            for k in range(count or 1):
                place = f"v.{name}{f'[{k}]' if count else ''}"
                lines.append(f"    {place} = {ty.make(f'(s + {at * 5 + k}u)')};")
        folds = ["{", "    uint h = 17u;"]
        for name, ty, count in self.members:
            for k in range(count or 1):
                folds += ["    " + line for line in ty.fold("h", f"v.{name}{f'[{k}]' if count else ''}")]
        return "\n".join(
            [f"struct {self.name} {{", *many, "};", ""]
            + [f"static {self.name} make_{self.name}(uint s) " + "\n".join([*lines, "    return v;", "}"]), ""]
            + [f"static uint fold_{self.name}({self.name} v) " + "\n".join([*folds, "    return h;", "}"]), ""]
        )

    def make(self, s):
        return f"make_{self.name}({s})"

    def made(self, s):
        return [
            [ty.made((s + at * 5 + k) & WRAP) for k in range(count or 1)]
            for at, (_, ty, count) in enumerate(self.members)
        ]

    def fold(self, h, value):
        return [f"{h} = {h} * 31u + fold_{self.name}({value});"]

    def folded(self, h, value):
        inner = 17
        for (_, ty, _), held in zip(self.members, value):
            for one in held:
                inner = ty.folded(inner, one)
        return (h * 31 + inner) & WRAP


class Texture:
    name = "texture2d<ushort>"


def number(lot, packed=False):
    of = lot.choice([*INTEGERS, *FLOATS] + ["bool", "float", "uint", "half"])
    lanes = 1 if of == "bool" or lot.random() < 0.45 else lot.randrange(2, 5)
    return Number(of, lanes, packed and lanes > 1 and of not in ("ulong", "long") and lot.random() < 0.3)


class Parameter:
    """An argument of a function: by value, or a pointer or a reference into a kind of memory."""

    def __init__(self, lot, at, records):
        self.at = f"p{at}"
        self.how = lot.choice(["value"] * 9 + ["thread", "refers", "device", "threadgroup", "constant", "texture"])
        self.ty = lot.choice(records) if records and lot.random() < 0.4 else number(lot)
        if self.how == "constant":
            self.ty = Number("uint", lot.choice([1, 2]))
        if self.how == "texture":
            self.ty = Texture()

    def points(self):
        return self.how in ("thread", "refers", "device", "threadgroup")

    def declared(self):
        if self.how in ("value", "texture"):
            return f"{self.ty.name} {self.at}"
        if self.how == "refers":
            return f"thread {self.ty.name} &{self.at}"
        return f"{self.how} {self.ty.name} *{self.at}"

    def element(self, k):
        return self.at if self.how == "refers" else f"{self.at}[{k}]"

    def many(self):
        return 1 if self.how == "refers" else MANY


class Step:
    """The word goes on by arithmetic, alone, in a loop or in the arms of a branch."""

    def __init__(self, lot):
        self.how = lot.choice(["on", "loop", "branch"])
        self.by, self.add, self.shift = lot.randrange(3, 99, 2), lot.randrange(99), lot.randrange(1, 31)
        self.turns = lot.randrange(2, 6)

    def lines(self, function):
        on = f"s = s * {self.by}u + (s >> {self.shift}u) + {self.add}u;"
        if self.how == "loop":
            return [f"for (uint k = 0; k < {self.turns}u; k++) {{", "    " + on, "}"]
        if self.how == "branch":
            return [f"if ((s >> {self.shift}u & 1u) != 0) {{", "    " + on, "} else {", f"    s ^= {self.add}u;", "}"]
        return [on]

    def run(self, s, frame):
        def on(s):
            return (s * self.by + (s >> self.shift) + self.add) & WRAP

        if self.how == "loop":
            for _ in range(self.turns):
                s = on(s)
            return s
        return s ^ self.add if self.how == "branch" and not s >> self.shift & 1 else on(s)


class Leave:
    """The function returns early."""

    def __init__(self, lot):
        self.shift = lot.randrange(3, 30)

    def lines(self, function):
        value = function.gives.make("s") if function.gives else ""
        return [f"if ((s >> {self.shift}u & 3u) == 0) {{", f"    return {value};".replace(" ;", ";"), "}"]

    def run(self, s, frame):
        frame["left"] = s >> self.shift & 3 == 0
        return s


class Write:
    """An element behind a pointer is written, and one read back."""

    def __init__(self, lot, parameter):
        self.of, self.shift, self.back = parameter, lot.randrange(24), lot.randrange(2)

    def lines(self, function):
        many = self.of.many()
        at = self.of.element(f"s >> {self.shift}u & 1u") if many > 1 else self.of.at
        folds = self.of.ty.fold("s", self.of.element(self.back))
        return [f"{at} = {self.of.ty.make('s')};", *folds]

    def run(self, s, frame):
        held = frame[self.of.at]
        held[s >> self.shift & 1 if self.of.many() > 1 else 0] = self.of.ty.made(s)
        return self.of.ty.folded(s, held[self.back if self.of.many() > 1 else 0])


class Call:
    """A function is called with arguments made from the word."""

    def __init__(self, lot, callee, at):
        self.callee, self.at = callee, at
        self.salts = [lot.randrange(1000) for _ in callee.parameters]

    def lines(self, function):
        before, passed, behind = [], [], []
        for k, (one, salt) in enumerate(zip(self.callee.parameters, self.salts)):
            seed, name = f"(s + {salt}u)", f"v{self.at}_{k}"
            if one.how == "texture":
                passed.append("image")
            elif one.how == "constant":
                passed.append(f"(constant {one.ty.name} *)given")
            elif one.how == "value":
                passed.append(one.ty.make(seed))
            else:
                many = one.many()
                if one.how in ("thread", "refers"):
                    before.append(f"{one.ty.name} {name}[{many}];")
                else:
                    held = {"device": "room", "threadgroup": "shared"}[one.how]
                    before.append(f"{one.how} {one.ty.name} *{name} = ({one.how} {one.ty.name} *){held};")
                before += [f"{name}[{e}] = {one.ty.make(f'(s + {salt + e}u)')};" for e in range(many)]
                passed.append(f"{name}[0]" if one.how == "refers" else name)
                for e in range(many):
                    behind += one.ty.fold("s", f"{name}[{e}]")
        call = f"{self.callee.name}({', '.join(passed)})"
        if self.callee.gives is None:
            return [*before, call + ";", *behind]
        got = f"r{self.at}"
        return [*before, f"{self.callee.gives.name} {got} = {call};", *self.callee.gives.fold("s", got), *behind]

    def run(self, s, frame):
        inner, behind = {}, []
        for one, salt in zip(self.callee.parameters, self.salts):
            if one.how == "value":
                inner[one.at] = one.ty.made((s + salt) & WRAP)
            elif one.points():
                inner[one.at] = [one.ty.made((s + salt + e) & WRAP) for e in range(one.many())]
                behind.append(one)
        got = self.callee.run(inner)
        if self.callee.gives is not None:
            s = self.callee.gives.folded(s, got)
        for one in behind:
            for e in range(one.many()):
                s = one.ty.folded(s, inner[one.at][e])
        return s


class Function:
    """A visible function of the library."""

    def __init__(self, lot, name, records, behind):
        self.name = name
        while True:
            self.parameters = [Parameter(lot, k, records) for k in range(lot.randrange(1, 6))]
            # One pointer into each of the two memories a thread has a single part of.
            kinds = [one.how for one in self.parameters]
            if all(kinds.count(how) < 2 for how in ("device", "threadgroup", "texture")):
                break
        self.gives = None if lot.random() < 0.15 else lot.choice(records) if records and lot.random() < 0.4 else number(lot)
        self.salt, self.body = lot.randrange(1 << 16), []
        behind = [one for one in behind if not one.needs()]
        for at in range(lot.randrange(2, 6)):
            ways = [Step] * 3 + [Leave] + [Write] * 3 + [Call] * 2
            way = lot.choice(ways)
            pointed = [one for one in self.parameters if one.points()]
            if way is Write and pointed:
                self.body.append(Write(lot, lot.choice(pointed)))
            elif way is Call and behind:
                self.body.append(Call(lot, lot.choice(behind), at))
            else:
                self.body.append(way(lot) if way in (Step, Leave) else Step(lot))

    def needs(self):
        """Whether a caller needs memory or a texture only a kernel has."""
        return any(one.how in ("device", "threadgroup", "texture", "constant") for one in self.parameters)

    def deep(self):
        return 1 + max([one.callee.deep() for one in self.body if isinstance(one, Call)], default=0)

    def reaches(self):
        out = [self]
        for one in self.body:
            if isinstance(one, Call):
                out += one.callee.reaches()
        return out

    def signature(self):
        gives = self.gives.name if self.gives else "void"
        return f"{gives} {self.name}({', '.join(one.declared() for one in self.parameters)})"

    def text(self):
        lines = [f"uint s = {self.salt}u;"]
        for one in self.parameters:
            if one.how == "texture":
                lines.append(f"s = s * 31u + {one.at}.read(uint2(s & 15u, s >> 4 & 3u)).x;")
            elif one.how == "value":
                lines += one.ty.fold("s", one.at)
            else:
                for k in range(one.many()):
                    lines += one.ty.fold("s", one.element(k))
        for one in self.body:
            lines += one.lines(self)
        if self.gives:
            lines.append(f"return {self.gives.make('s')};")
        return "\n".join([f"[[visible]] {self.signature()} {{", *("    " + line for line in lines), "}"])

    def run(self, frame):
        s, frame = self.salt, {**frame, "left": False}
        for one in self.parameters:
            if one.how == "texture":
                s = (s * 31 + TEXTURES[2].texel(0, 0, (s & 15, s >> 4 & 3), 0)) & WRAP
            elif one.how == "value":
                s = one.ty.folded(s, frame[one.at])
            else:
                for k in range(one.many()):
                    lanes = one.ty.lanes if one.how == "constant" else 0
                    s = one.ty.folded(s, GIVEN[k * lanes :][:lanes] or frame[one.at][k])
        for one in self.body:
            s = one.run(s, frame)
            if frame["left"]:
                break
        return self.gives.made(s) if self.gives else None


class Kernel:
    """A kernel and the functions it links."""

    def __init__(self, lot, at, whole):
        self.name, self.at = f"{NAMES[whole][1]}_{at}", at
        self.records = []
        for k in range(lot.randrange(1, 4) if whole else 0):
            many = lot.randrange(1, 6)
            members = [(f"m{j}", number(lot, True), lot.choice([None, None, None, 2, 3])) for j in range(many)]
            self.records.append(Record(f"Of{at}_{k}", members))
        self.functions = []
        for k in reversed(range(lot.randrange(2, 6))):
            self.functions.insert(0, Function(lot, f"linked_{at}_{k}", self.records, list(self.functions)))
        order = [lot.choice(self.functions) for _ in range(lot.randrange(3, 7))]
        self.calls = [Call(lot, one, k) for k, one in enumerate(dict.fromkeys(order))]
        self.by = lot.randrange(3, 1 << 16, 2)

    def linked(self):
        names = {one.name for call in self.calls for one in call.callee.reaches()}
        return sorted(names), max(call.callee.deep() for call in self.calls)

    def text(self):
        called = [f"[[visible]] {call.callee.signature()};" for call in self.calls]
        lines = [f"uint s = given[i & 7u] ^ i * {self.by}u, told[{WORDS}] = {{}};"]
        for call in self.calls:
            lines += ["{", *("    " + line for line in call.lines(None)), "}", f"told[{call.at % WORDS}] ^= s;"]
        lines.append("out[i] = uint4(told[0], told[1], told[2], told[3]);")
        body = "\n".join("    " + line for line in lines)
        uses = [re.search(rf"\b{word}\b", body) for word in ("room", "shared", "image", "lane")]
        head = ["device uint4 *out [[buffer(0)]]", "constant uint *given [[buffer(1)]]"]
        if uses[2]:
            head.append("texture2d<ushort> image [[texture(0)]]")
        if uses[0]:
            head.append("device ulong4 *rooms [[buffer(2)]]")
        head.append("uint i [[thread_position_in_grid]]")
        starts = []
        if uses[1]:
            head.append("uint lane [[thread_position_in_threadgroup]]")
            starts.append(f"    threadgroup ulong4 all[{GROUP * ROOM}];")
            starts.append(f"    threadgroup ulong4 *shared = all + lane * {ROOM}u;")
        if uses[0]:
            starts.append(f"    device ulong4 *room = rooms + i * {ROOM}u;")
        joined = ",\n    ".join(head)
        return "\n".join([*called, f"kernel void {self.name}({joined}) {{", *starts, body, "}"])

    def words(self):
        out = []
        for i in range(THREADS):
            s, left = GIVEN[i & 7] ^ i * self.by & WRAP, [0] * WORDS
            for call in self.calls:
                s = call.run(s, {})
                left[call.at % WORDS] ^= s
            out += left
        return out


def kernels(seed, count, whole):
    lot = random.Random(seed)
    return [Kernel(lot, at, whole) for at in range(count)]


def module(seed, count, whole):
    parts = [HEAD.format(what="kernels that link visible functions,")]
    for one in kernels(seed, count, whole):
        parts += [record.text() for record in one.records] + [one.text() + "\n"]
    return "\n".join(parts)


def callees(seed, count, whole):
    parts = [HEAD.format(what="visible functions that kernels link,")]
    for one in kernels(seed, count, whole):
        parts += [record.text() for record in one.records]
        parts += [f"[[visible]] {function.signature()};" for function in one.functions] + [""]
        parts += [function.text() + "\n" for function in one.functions]
    return "\n".join(parts)


def lines(seed, count, whole):
    out = []
    for one in kernels(seed, count, whole):
        (names, deep), text = one.linked(), one.text()
        takes = [word for word, place in (("room", "buffer(2)"), ("image", "texture(0)")) if place in text]
        digest = hashlib.sha256(struct.pack(f"<{THREADS * WORDS}I", *one.words())).hexdigest()
        out.append("\t".join([one.name, str(deep), " ".join(names), " ".join(takes) or "-", digest]) + "\n")
    return "".join(out)


LISTS = FIXTURES.parents[3] / "metal2vulkan-conformance"


def written():
    """What each file the script writes holds."""
    out = {}
    for whole, (name, _) in NAMES.items():
        out[LISTS / f"{name.replace('_', '-')}.tsv"] = lines(SEED, COUNT, whole)
        for file, text in ((name, module(SEED, COUNT, whole)), (f"{name}_callees", callees(SEED, COUNT, whole))):
            head = ["// metal-std: metal4.0", "// metal-optimize: off", f"// metal-source: shader_programs/{file}", ""]
            out[FIXTURES / f"{file}.metal"] = text
            out[FIXTURES / f"{file}_o0.metal"] = "\n".join(head)
    return out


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
        seed, count, whole = int(args[0]), int(args[1]), "--whole" in args
        if "--words" in args:
            for one in kernels(seed, count, whole):
                print(one.name, *one.words())
        else:
            ways = {"--callees": callees, "--list": lines}
            print(next((ways[one] for one in args[2:] if one in ways), module)(seed, count, whole), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
