#!/usr/bin/env python3
"""Draw compute kernels by lot from what MSL holds, so that any two right compilations of one agree in
every bit: a kernel hashes what it holds at its end, and one word a thread tells whether two compilers
read it alike.

The conformance cases `programs-drawn-by-lot-*` run the kernels PICKED names, over the fixtures
`shader_programs/drawn_by_lot_structures*` and `drawn_by_lot_specialized`. For a new lot, write a
module, compile it at both settings, run it on Metal and on the runtime and compare the words.

What holds in every kernel:
  - Every `float` and `half` is a multiple of 1/8 below 16 where it is kept, and each step before that
    fits the type's own bits (`Number` counts them), so nothing rounds and fast maths changes nothing.
  - An index, a shift and a divisor are taken into range, whatever they are drawn from.
  - A loop runs a fixed, small count. A thread waits only at a barrier its whole threadgroup reaches.
  - What a kernel keeps in a record has no negative zero, whose sign fast maths leaves open.
  - A word or texel that a kernel writes and reads back is the thread's own. What threads share is
    written by operations whose order does not matter, and is not read back.
  - Every buffer and texture a kernel names is used on every path, as Metal's validation asks.

Metal's compiler for the M3 is itself wrong on three forms (macOS 27.0.1), which are not drawn:
an unsigned 32-bit constant of the last 128 divided by a value, `madsat` with a constant 0 among its
factors, and a signed `subsat` of two constants.

Usage:
  drawn_programs.py SEED COUNT [--constants] [--unoptimized]   print a module of COUNT kernels,
                                                                less those `passes_in_loop` refuses
  drawn_programs.py --fixtures                                  rewrite the committed fixtures
  drawn_programs.py --check                                     fail where a fixture is not so written
"""

import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES = ROOT / "crates/metal2vulkan-validation/fixtures/public/shader_programs"

FLOATS = ("float", "half")
INTEGERS = ("int", "uint", "short", "ushort", "uchar", "char", "long", "ulong")
BITS = {"int": 32, "uint": 32, "short": 16, "ushort": 16, "uchar": 8, "char": 8}
BITS |= {"long": 64, "ulong": 64}
UNSIGNED = {"int": "uint", "short": "ushort", "char": "uchar", "long": "ulong"}
# The bits a whole number of each float type may take: below the significand's.
EXACT = {"float": 20, "half": 9}
LANES = "xyzw"
RELAXED = "memory_order_relaxed"
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"
SIZES = {"t0": "uint2(4u)", "t1": "uint2(2u, 1u)", "t2": "uint2(2u, 1u)"}
# A `Rec`'s fields: the type, the field and what brings what it held into range.
FIELDS = [
    ("float", "a", "tame"),
    ("half3", "b", "tame"),
    ("float2", "c", "tame"),
    ("half", "d", "tame"),
    ("float3", "e", "tame"),
    ("int4", "g", ""),
    ("half4", "h", "tame"),
    ("float", "i[1]", "tame"),
    ("float4", "m[2]", "tame"),
    ("uchar4", "n", ""),
    ("float2", "q.y", "tame"),
    ("short3", "r", ""),
    ("ushort", "s[2]", ""),
    ("ulong", "u", ""),
]
# A `Mix`'s fields.
MIXED = [
    ("p", "float2"),
    ("q", "half3"),
    ("r", "int"),
    ("s", "uchar4"),
    ("u", "ulong"),
    ("v", "float3"),
    ("w", "bool"),
]


def vector(scalar, lanes):
    return scalar if lanes == 1 else f"{scalar}{lanes}"


def split(name):
    """A type's scalar and its lanes."""
    return (name[:-1], int(name[-1])) if name[-1].isdigit() else (name, 1)


def unsigned(scalar):
    return UNSIGNED.get(scalar, scalar)


class Number:
    """A float expression: its text, the most its magnitude is, and the bits after its point."""

    def __init__(self, text, most, fraction):
        self.text, self.most, self.fraction = text, most, fraction

    def exact(self, scalar):
        return self.most <= 1 << 14 and math.log2(max(self.most, 1)) + self.fraction <= EXACT[scalar]


KEPT = (16, 3)


class Kernel:
    def __init__(self, lot, constants):
        self.lot, self.constants = lot, constants
        self.count = 0
        self.lines, self.indent = [], 1
        # The names in scope: (name, type), and of arrays, structures, matrices and packed vectors.
        self.names, self.arrays, self.structures, self.matrices, self.packed = [], [], [], [], []
        self.textures, self.shared = [], []
        self.once = set()
        # The indentation of the block that declared `flat`.
        self.flat = None

    def new(self, prefix="v"):
        self.count += 1
        return f"{prefix}{self.count}"

    def emit(self, line):
        self.lines.append("    " * self.indent + line)

    def named(self, wanted):
        found = [name for name, held in self.names if held == wanted]
        return self.lot.choice(found) if found else None

    def index(self, below, depth):
        return f'({self.whole("uint", depth)}) % {below}u'

    def value(self, wanted, depth=2):
        """An expression of any type that may be kept."""
        scalar, lanes = split(wanted)
        if scalar in FLOATS:
            return self.fold(scalar, self.number(scalar, lanes, depth))
        return self.whole(wanted, depth)

    def bytes(self, wanted):
        """A value whose bytes are compared: fast maths leaves a zero's sign open, so it has none."""
        value = self.value(wanted)
        return f"unsigned_zero({value})" if split(wanted)[0] in FLOATS else value

    # Integers and truths: any value, wrapping.

    def literal(self, scalar):
        if scalar == "bool":
            return self.lot.choice(["true", "false"])
        if self.lot.random() < 0.8 or scalar == "char":
            return f"{scalar}({self.lot.choice([0, 1, 2, 3, 5, 7, 15, 31, 100, 120])})"
        return f"{scalar}(-1)"

    def swizzle(self, scalar, lanes, depth, of):
        """`lanes` lanes of a named vector, or of `of` for each."""
        width = self.lot.choice([2, 3, 4])
        name = self.named(vector(scalar, width))
        if name:
            return f"{name}." + "".join(LANES[self.lot.randrange(width)] for _ in range(lanes))
        return f"{vector(scalar, lanes)}(" + ", ".join(of(depth - 2) for _ in range(lanes)) + ")"

    def lane(self, scalar, how):
        """One lane of a named vector, which `how` writes of the vector's name and width."""
        width = self.lot.choice([2, 3, 4])
        name = self.named(vector(scalar, width))
        return name and how(name, width)

    def whole(self, wanted, depth):
        lot = self.lot
        scalar, lanes = split(wanted)
        name = self.named(wanted)

        def again(kind=wanted):
            return self.whole(kind, depth - 1)

        if scalar in FLOATS:
            return self.fold(scalar, self.number(scalar, lanes, depth))
        if depth <= 0 or lot.random() < 0.1:
            if name and lot.random() < 0.85:
                return name
            if lanes > 1:
                texts = [self.literal(scalar) for _ in range(lot.choice([1, lanes]))]
                return f"{wanted}(" + ", ".join(texts) + ")"
            return self.literal(scalar)
        if lanes > 1 and lot.random() < 0.12:
            return self.swizzle(scalar, lanes, depth, lambda d: self.whole(scalar, d))
        if lanes == 1 and lot.random() < 0.1:

            def lane(name, width):
                if lot.random() < 0.5:
                    return f'{name}[{again("uint")} % {width}u]'
                return f"{name}.{LANES[lot.randrange(width)]}"

            found = self.lane(scalar, lane)
            if found:
                return found
        if scalar == "bool":
            return self.truth(lanes, depth)
        if lot.random() < 0.18:
            found = self.integer_function(scalar, lanes, depth)
            if found:
                return found
        bits, plain = BITS[scalar], vector(unsigned(scalar), lanes)
        kind = lot.randrange(17)
        if kind < 3:
            return f"{wanted}({plain}({again()}) {lot.choice('+-*')} {plain}({again()}))"
        if kind == 3:
            return f"{wanted}({again()} {lot.choice('&|^')} {again()})"
        if kind == 4:
            return f"{wanted}({again()} >> ({again()} & {wanted}({bits - 1})))"
        if kind == 5:
            return f'{lot.choice(["min", "max"])}({again()}, {again()})'
        if kind == 6:
            return f'{lot.choice(["popcount", "clz", "ctz", "reverse_bits"])}({again()})'
        if kind == 7:
            of = lot.choice(FLOATS)
            down = f"floor({self.fold(of, self.number(of, lanes, depth - 1))})"
            if scalar in UNSIGNED:
                return f"{wanted}({down})"
            return f'{wanted}({down} + {16 if of == "float" else "16.0h"})'
        if kind == 8:
            return f"{wanted}({again(vector(lot.choice(INTEGERS), lanes))})"
        if kind == 9:
            return f'{wanted}({again(vector("bool", lanes))})'
        if kind == 10:
            if lanes > 1:
                return f'select({again()}, {again()}, {again(vector("bool", lanes))})'
            return f'({again("bool")} ? {again()} : {again()})'
        if kind == 11 and bits == 32:
            return f'as_type<{wanted}>(abs({self.value(vector("float", lanes), depth - 1)}))'
        if kind == 12 and bits == 16:
            return f'as_type<{wanted}>(abs({self.value(vector("half", lanes), depth - 1)}))'
        over = again(plain)
        if unsigned(scalar) == "uint":
            over = f"min({over}, {plain}(0xffff0000u))"
        return f"{wanted}({over} / {plain}(({again(plain)} & {plain}(15)) + {plain}(1)))"

    def truth(self, lanes, depth):
        lot, wanted = self.lot, vector("bool", lanes)

        def again(kind=wanted):
            return self.whole(kind, depth - 1)

        kind = lot.randrange(7)
        if kind < 3:
            compare = lot.choice(["==", "!=", "<", "<=", ">", ">="])
            of = vector(lot.choice(INTEGERS + FLOATS + FLOATS), lanes)
            return f"({again(of)} {compare} {again(of)})"
        if kind == 3 and lanes == 1:
            return f'{lot.choice(["any", "all"])}({again("bool" + str(lot.choice([2, 3, 4])))})'
        if kind == 4:
            if lanes > 1:
                return f"!({again()})"
            return f"bool({again(lot.choice(INTEGERS))} & 1)"
        if kind == 5:
            if lanes > 1:
                return f"select({again()}, {again()}, {again()})"
            return f"({again()} ? {again()} : {again()})"
        return f'({again()} {lot.choice(["&&", "||"])} {again()})'

    def integer_function(self, scalar, lanes, depth):
        """A function of integers, or None where the one drawn does not take the type."""
        lot, wanted, bits = self.lot, vector(scalar, lanes), BITS[scalar]

        def again(kind=wanted):
            return self.whole(kind, depth - 1)

        def one_of(*kinds):
            return f"as_type<{wanted}>({again(lot.choice(kinds))})"

        kind = lot.randrange(14)
        if kind == 0:
            functions = ["addsat", "hadd", "rhadd"]
            functions += [] if scalar in UNSIGNED else ["subsat"]
            functions += ["mulhi"] if bits < 64 else []
            return f"{lot.choice(functions)}({again()}, {again()})"
        if kind == 1:
            if bits < 64 and lot.random() < 0.4:
                return f"{wanted}(absdiff({again()}, {again()}))"
            low, high = [0, 1, 2], [3, 40, 99]
            return f"clamp({again()}, {wanted}({lot.choice(low)}), {wanted}({lot.choice(high)}))"
        if kind == 2 and bits < 64:
            return f"rotate({again()}, {again()})"
        if kind == 3 and bits == 32:
            at = lot.randrange(0, 20)
            return f"extract_bits({again()}, {at}u, {lot.randrange(1, 32 - at)}u)"
        if kind == 4 and bits == 32:
            at = lot.randrange(0, 20)
            return f"insert_bits({again()}, {again()}, {at}u, {lot.randrange(1, 32 - at)}u)"
        if kind == 5 and bits == 32:
            if scalar == "uint":
                function = lot.choice(["mad24", "madsat"])
                factors = [f"({again()} & {wanted}({mask}))" for mask in ("0xfff", "0x7ff")]
                if function == "madsat":
                    factors = [f"max({factor}, {wanted}(1))" for factor in factors]
                return f"{function}({factors[0]}, {factors[1]}, {again()})"
            plain = vector("uint", lanes)
            return (
                f"mad24({again()} & {wanted}(0xfff), {again()} & {wanted}(0x7ff), "
                f"{wanted}({plain}({again()}) >> 2u))"
            )
        if kind == 6 and bits == 32 and lanes == 1:
            return one_of("uchar4", "char4", "ushort2", "short2")
        if kind == 7 and bits == 32 and lanes == 2:
            return one_of("ulong", "long", "short4", "ushort4")
        if kind == 8 and bits == 64 and lanes == 1:
            return one_of("uint2", "int2", "short4")
        if kind == 9 and bits == 8 and lanes == 4:
            return one_of("uint", "int", "short2")
        if kind == 10 and bits == 16 and lanes == 2:
            return one_of("uint", "int", "uchar4")
        if kind == 11:
            packed = [held for held in self.packed if held[1] == scalar]
            if packed:
                name, _, width = lot.choice(packed)
                if lanes != width or lot.random() < 0.5:
                    return f"{wanted}({name}[{self.index(width, depth - 1)}])"
                return f"{wanted}({name})"
        if kind == 12 and lanes == 1 and scalar in ("short", "uint", "uchar", "long"):
            return f"TABLE_{scalar}[{self.index(5, depth - 1)}]"
        if kind == 13 and self.constants:
            return f'{wanted}({lot.choice(["fc_word", "fc_short", "fc_byte"])})'
        return None

    # Floats, each step exact.

    def fold(self, scalar, number):
        """A number's text, back among the multiples of 1/8 in [-16, 16)."""
        if number.most <= 16 and number.fraction <= 3:
            return number.text
        return f"fold({number.text})"

    def few(self, scalar, number):
        """A number of few bits: a multiple of 1/2 in [-2, 2)."""
        if number.most <= 2 and number.fraction <= 1:
            return number
        return Number(f"few({self.fold(scalar, number)})", 2, 1)

    def number(self, scalar, lanes, depth):
        drawn = self.any_number(scalar, lanes, depth)
        if drawn.most <= 512 and drawn.exact(scalar):
            return drawn
        return Number(f"fold({drawn.text})", *KEPT)

    def any_number(self, scalar, lanes, depth):
        lot, wanted = self.lot, vector(scalar, lanes)
        name = self.named(wanted)

        def again(width=lanes):
            return self.number(scalar, width, depth - 1)

        def kept(width=lanes):
            return Number(self.fold(scalar, again(width)), *KEPT)

        def few(width=lanes):
            return self.few(scalar, again(width))

        if depth <= 0 or lot.random() < 0.1:
            if name and lot.random() < 0.85:
                return Number(name, *KEPT)
            constant = lot.choice([0, 1, 2, 3, -1, -2, 0.5, 0.25, -0.5, 1.5, 0.125, 4, 7, -7.5, 15])
            suffix = "h" if scalar == "half" and isinstance(constant, float) else ""
            return Number(f"{wanted}({constant}{suffix})", max(abs(constant), 0.125), 3)
        if lanes > 1 and lot.random() < 0.12:

            def lane(at):
                return self.fold(scalar, self.number(scalar, 1, at))

            return Number(self.swizzle(scalar, lanes, depth, lane), *KEPT)
        if lanes == 1 and lot.random() < 0.12:

            def one(name, width):
                if lot.random() < 0.5:
                    return f'{name}[{self.whole("uint", depth - 1)} % {width}u]'
                return f"{name}.{LANES[lot.randrange(width)]}"

            found = self.lane(scalar, one)
            if found:
                return Number(found, *KEPT)
        if lot.random() < 0.12:
            found = self.held_number(scalar, lanes, depth)
            if found:
                return found
        kind = lot.randrange(34)
        if kind < 6:
            one, two = again(), again()
            most, fraction = one.most + two.most, max(one.fraction, two.fraction)
            if not Number("", most, fraction).exact(scalar):
                one, two = [Number(self.fold(scalar, side), *KEPT) for side in (one, two)]
                most, fraction = 32, 3
            return Number(f"({one.text} {lot.choice('+-')} {two.text})", most, fraction)
        if kind < 9:
            one, two = kept(), few()
            return Number(f"({one.text} * {two.text})", 32, 4)
        if kind == 9:
            one, two, three = kept(), few(), kept()
            return Number(f"fma({one.text}, {two.text}, {three.text})", 48, 4)
        if kind == 10:
            one, by = kept(), lot.choice([2, 4, 0.5, 0.25])
            by = by if scalar == "float" else f"{wanted}({by})"
            return Number(f"({one.text} / {by})", 64, 5)
        if kind < 14:
            one = again()
            function = lot.choice(["floor", "ceil", "trunc", "rint", "round"])
            return Number(f"{function}({one.text})", one.most + 1, 0)
        if kind == 14:
            one = again()
            return Number(f"fract({one.text})", 1, one.fraction)
        if kind == 15:
            one = again()
            return Number(f'{lot.choice(["abs", "fabs", "-"])}({one.text})', one.most, one.fraction)
        if kind == 16:
            one = again()
            return Number(f'{lot.choice(["sign", "saturate"])}({one.text})', 1, one.fraction)
        if kind < 19:
            one, two = again(), again()
            function = lot.choice(["min", "max", "fmin", "fmax", "copysign_"])
            most, fraction = max(one.most, two.most), max(one.fraction, two.fraction)
            return Number(f"{function}({one.text}, {two.text})", most, fraction)
        if kind == 19:
            one = again()
            low, high = lot.choice([-4, -1.5, 0]), lot.choice([0.5, 3, 7.25])
            text = f"clamp({one.text}, {wanted}({low}), {wanted}({high}))"
            return Number(text, 8, max(3, one.fraction))
        if kind == 20:
            one, two = again(), again()
            return Number(f"step({one.text}, {two.text})", 1, 0)
        if kind == 21:
            one, two = kept(), kept()
            share = lot.choice(["0", "1", "0.5", "0.25"])
            return Number(f"mix({one.text}, {two.text}, {wanted}({share}))", 48, 5)
        if kind == 22:
            one = kept()
            return Number(f"fmod({one.text}, {wanted}({lot.choice([1, 2, 4, 8])}))", 8, 3)
        if kind == 23:
            one = kept()
            by = vector("int", lanes)
            return Number(f"ldexp({one.text}, {by}({lot.choice([-2, -1, 0, 1, 2])}))", 64, 5)
        if kind == 24 and lanes == 1:
            width = lot.choice([2, 3, 4])
            one, two = kept(width), few(width)
            if scalar == "float":
                return Number(f"dot({one.text}, {two.text})", 128, 4)
            return Number(f"dot({two.text}, {few(width).text})", 16, 2)
        if kind == 24 and lanes == 3:
            one, two = few(), few()
            return Number(f"cross({one.text}, {two.text})", 8, 2)
        if kind == 25:
            one, two = again(), again()
            truth = self.whole(vector("bool", lanes), depth - 1)
            text = f"({truth} ? {one.text} : {two.text})"
            if lanes > 1:
                text = f"select({one.text}, {two.text}, {truth})"
            return Number(text, max(one.most, two.most), max(one.fraction, two.fraction))
        if kind == 26:
            of = vector(lot.choice(INTEGERS), lanes)
            return Number(f"{wanted}({self.whole(of, depth - 1)} & {of}(15))", 16, 0)
        if kind == 27:
            of = "half" if scalar == "float" else "float"
            return Number(f"{wanted}({self.value(vector(of, lanes), depth - 1)})", *KEPT)
        if kind == 28:
            return Number(f'{wanted}({self.whole(vector("bool", lanes), depth - 1)})', 1, 0)
        if kind == 29 and lanes > 1:
            width = lot.choice([2, 3, 4])
            columns = [
                self.few(scalar, self.number(scalar, lanes, depth - 2)).text for _ in range(width)
            ]
            matrix = f"{scalar}{width}x{lanes}(" + ", ".join(columns) + ")"
            return Number(f"({matrix} * {few(width).text})", 16, 2)
        if kind > 30:
            found = self.texel(scalar, lanes, depth)
            if found:
                return found
        return Number(f"({kept().text} + {wanted}(1))", 17, 3)

    def held_number(self, scalar, lanes, depth):
        """A number of a matrix, a packed vector, a table, a constant or a structure in scope."""
        lot, wanted = self.lot, vector(scalar, lanes)
        kind = lot.randrange(6)
        matrices = [held for held in self.matrices if held[1] == scalar]

        def times(width):
            return self.few(scalar, self.number(scalar, width, depth - 1)).text

        if kind == 0 and matrices:
            columns = [held for held in matrices if held[3] == lanes]
            if columns and lanes > 1:
                name, _, width, _ = lot.choice(columns)
                return Number(f"{name}[{self.index(width, depth - 2)}]", 2, 1)
            if lanes == 1:
                name, _, width, rows = lot.choice(matrices)
                column = self.index(width, depth - 2)
                return Number(f"{name}[{column}][{self.index(rows, depth - 2)}]", 2, 1)
        if kind == 1 and lanes > 1:
            left = [held for held in matrices if held[3] == lanes]
            if left:
                name, _, width, _ = lot.choice(left)
                return Number(f"({name} * {times(width)})", 16, 2)
            right = [held for held in matrices if held[2] == lanes]
            if right:
                name, _, _, rows = lot.choice(right)
                return Number(f"({times(rows)} * {name})", 16, 2)
        if kind == 2:
            packed = [held for held in self.packed if held[1] == scalar]
            if packed:
                name, _, width = lot.choice(packed)
                if lanes == 1:
                    return Number(f"{name}[{self.index(width, depth - 2)}]", *KEPT)
                return Number(f"{wanted}({name})", *KEPT) if lanes == width else None
        if kind == 3 and wanted == "float":
            return Number(f"TABLE_float[{self.index(5, depth - 2)}]", *KEPT)
        if kind == 3 and wanted == "half3":
            return Number(f"TABLE_half3[{self.index(3, depth - 2)}]", *KEPT)
        if kind == 4 and self.constants and scalar == "float":
            return Number(f'{wanted}({lot.choice(["fc_value", "fc_pair.x", "fc_pair.y"])})', *KEPT)
        if kind == 5 and self.structures:
            return Number(f"{wanted}(sum({lot.choice(self.structures)}))", *KEPT)
        return None

    def texel(self, scalar, lanes, depth):
        """A texel read, or sampled at its centre, or None where no texture holds the type."""
        lot = self.lot
        held = [texture for texture in self.textures if texture[2] == scalar]
        if not held:
            return None
        name, kind, _ = lot.choice(held)
        at = f'{self.whole("uint2", depth - 2)} % {SIZES[name]}'
        if lot.random() < 0.6:
            arguments = ["near", f"(float2({at}) + 0.5f)"]
            if lot.random() < 0.4:
                arguments.append("level(0.0f)")
            if lot.random() < 0.4:
                arguments.append(f"int2({lot.randrange(-2, 3)}, {lot.randrange(-2, 3)})")
            read = f'{name}.sample({", ".join(arguments)})'
        else:
            read = f"{name}.read({at})"
        if kind == "depth2d":
            return Number(f"{vector(scalar, lanes)}(tame({read}))", *KEPT)
        chosen = "".join(lot.choice(LANES) for _ in range(lanes))
        return Number(f"tame({read}).{chosen}", *KEPT)

    # Statements.

    def any_type(self):
        scalar = self.lot.choice(
            ["float", "half", "float", "half"]
            + ["int", "uint", "short", "ushort", "uchar", "char", "bool", "long", "ulong"]
        )
        return vector(scalar, self.lot.choice([1, 1, 2, 3, 4]))

    def declare(self, kind, text, prefix="v"):
        name = self.new(prefix)
        self.emit(f"{kind} {name} = {text};")
        self.names.append((name, kind))
        return name

    def mix(self):
        first = self.value("float", 1)
        return f'made({first}, {self.whole("int", 2)})'

    def scope(self):
        return len(self.structures), len(self.matrices), len(self.packed)

    def leave(self, names, arrays, scope):
        del self.names[names:], self.arrays[arrays:]
        del self.structures[scope[0] :], self.matrices[scope[1] :], self.packed[scope[2] :]

    def block(self, depth):
        names, arrays, scope = len(self.names), len(self.arrays), self.scope()
        self.indent += 1
        for _ in range(self.lot.randrange(1, 5)):
            self.statement(depth)
        self.indent -= 1
        self.leave(names, arrays, scope)
        if self.flat is not None and self.flat > self.indent:
            self.flat = None

    def statement(self, depth):
        lot = self.lot
        if lot.random() < 0.5:
            self.structured()
        kind = lot.randrange(24)
        if kind < 6:
            of = self.any_type()
            self.declare(of, self.whole(of, 3))
            return
        kept = [held for held in self.names if held[0][0] == "v"]
        if kind < 9 and kept:
            name, of = lot.choice(kept)
            self.emit(f"{name} = {self.whole(of, 3)};")
            return
        if kind in (9, 10) and kept:
            name, of = lot.choice(kept)
            scalar, lanes = split(of)
            if lanes > 1 and kind == 9:
                width = lot.randrange(1, lanes + 1)
                chosen = "".join(lot.sample(LANES[:lanes], width))
                self.emit(f"{name}.{chosen} = {self.whole(vector(scalar, width), 2)};")
            elif lanes > 1:
                self.emit(f"{name}[{self.index(lanes, 1)}] = {self.whole(scalar, 2)};")
            return
        if kind == 11:
            self.two_results()
            return
        if kind == 12 and self.shared and self.indent == 1:
            name, of = lot.choice(self.shared)
            self.emit(BARRIER)
            self.emit(f"{name}[lid] = {self.whole(of, 2)};")
            self.emit(BARRIER)
            self.declare(of, f"{name}[{self.index(16, 1)}]")
            return
        if kind == 13:
            # A word many threads update by one operation: their order leaves no trace.
            operations = ["add", "max", "min", "and", "or", "xor"]
            operation, of = lot.choice(operations), lot.choice(["uint", "int"])
            words = "au" if of == "uint" else "ai"
            at = f"{4 * operations.index(operation)}u + {self.index(4, 1)}"
            value = self.whole(of, 2)
            self.emit(f"atomic_fetch_{operation}_explicit(&{words}[{at}], {value}, {RELAXED});")
            return
        if kind == 14:
            of, field, tamed = lot.choice(FIELDS)
            self.declare(of, f"{tamed}({of}(in[{self.index(16, 1)}].{field}))")
            return
        if kind == 15:
            of, field, _ = lot.choice(FIELDS)
            self.emit(f"keep[tid].{field} = {self.bytes(of)};")
            return
        if kind == 16 and self.arrays:
            name, of, length = lot.choice(self.arrays)
            self.emit(f"{name}[{self.index(length, 1)}] = {self.whole(of, 2)};")
            self.declare(of, f"{name}[{self.index(length, 1)}]")
            return
        if kind == 17 and kept:
            name, of = lot.choice(kept)
            if split(of)[0] in FLOATS + ("int", "uint", "short", "ushort"):
                self.emit(f'{lot.choice(["pass", "turn"])}({name}, {self.whole(of, 1)});')
            return
        if depth > 0:
            self.nested(kind, depth)

    def two_results(self):
        lot = self.lot
        scalar = lot.choice(FLOATS)
        of = vector(scalar, lot.choice([1, 2, 3, 4]))
        name, other = self.new(), self.new()
        function = lot.choice(["modf", "frexp"])
        second = of if function == "modf" else vector("int", split(of)[1])
        value = self.value(of)
        if function == "frexp":
            value = f"(abs({value}) + {of}(1))"
        self.emit(f"{second} {other}; {of} {name} = fold({function}({value}, {other}));")
        self.names += [(name, of), (other, second)]

    def nested(self, kind, depth):
        lot = self.lot
        names, arrays, scope = len(self.names), len(self.arrays), self.scope()
        if kind in (18, 19):
            self.emit(f'if ({self.whole("bool", 2)}) {{')
            self.block(depth - 1)
            if lot.random() < 0.5:
                self.emit("} else {")
                self.block(depth - 1)
            self.emit("}")
        elif kind in (20, 21):
            step = self.new("c")
            self.emit(f"for (uint {step} = 0; {step} < {lot.randrange(2, 6)}u; {step}++) {{")
            self.names.append((step, "uint"))
            self.block(depth - 1)
            if lot.random() < 0.4:
                truth = self.whole("bool", 1)
                self.emit(f'    if ({truth}) {lot.choice(["break", "continue"])};')
            self.emit("}")
        elif kind == 22:
            self.emit(f"switch ({self.index(4, 2)}) {{")
            for case in lot.sample(range(4), 3):
                self.emit(f"case {case}u: {{")
                self.block(depth - 1)
                self.emit("}" + (" break;" if lot.random() < 0.7 else ""))
            self.emit("}")
        else:
            of, name, length = self.any_type(), self.new("a"), lot.randrange(2, 7)
            values = ", ".join(self.whole(of, 1) for _ in range(length))
            self.emit(f"{of} {name}[{length}] = {{ {values} }};")
            self.arrays.append((name, of, length))
            return
        self.leave(names, arrays, scope)

    def structured(self):
        """A statement over a structure, a record, a matrix, a packed vector, an atomic or a texel."""
        lot = self.lot
        kind = lot.randrange(22)
        if kind < 3 or not self.structures:
            name = self.new("s")
            if lot.random() < 0.7 or not self.structures:
                self.emit(f"Mix {name} = {self.mix()};")
            else:
                held = lot.choice(self.structures)
                self.emit(f'Mix {name} = turned({held}, {self.whole("uint", 1)});')
            self.structures.append(name)
        elif kind < 11:
            self.structure(kind)
        elif kind == 11:
            self.record()
        elif kind == 12:
            # The bytes of a record written as another type.
            if self.flat is None:
                self.flat = self.indent
                self.emit("device Flat *flat = (device Flat *)&keep[tid].m[0];")
            of, field = lot.choice([("float2", "a"), ("int2", "b"), ("half4", "c"), ("uint2", "d")])
            self.emit(f"flat->{field} = {self.bytes(of)};")
        elif kind == 13 or kind == 14 and self.packed:
            self.packed_vector(kind == 13)
        elif kind in (15, 16):
            self.new_matrix()
        elif kind == 17 and self.matrices:
            self.change_matrix()
        elif kind in (18, 19):
            self.own_atomic(kind == 18)
        elif kind == 20 and self.indent == 1:
            self.once.add("shared")
            name = self.new()
            self.emit(BARRIER)
            self.emit(f"atomic_store_explicit(&shared, 7u, {RELAXED});")
            self.emit(BARRIER)
            operation = lot.choice(["add", "xor", "max", "or"])
            value = self.whole("uint", 1)
            self.emit(f"atomic_fetch_{operation}_explicit(&shared, {value}, {RELAXED});")
            self.emit(BARRIER)
            self.emit(f"uint {name} = atomic_load_explicit(&shared, {RELAXED});")
            self.names.append((name, "uint"))
        elif kind == 21:
            texture, at = lot.choice(
                [("t3", "uint2(tid % 4u, tid / 4u % 4u), tid / 16u"), ("t4", "tid")]
            )
            self.once.add(texture)
            self.emit(f'{texture}.write(uint4({self.whole("uint", 2)}), {at});')
            self.emit(f"{texture}.fence();")
            self.declare("uint", f"{texture}.read({at}).x")

    def structure(self, kind):
        lot = self.lot
        name, other = lot.choice(self.structures), lot.choice(self.structures)
        if kind == 3:
            values = [f'turned({other}, {self.whole("uint", 1)})', other]
            values.append(f'({self.whole("bool", 1)} ? {name} : {other})')
            self.emit(f"{name} = {lot.choice(values)};")
        elif kind == 4:
            field, of = lot.choice(MIXED)
            self.emit(f"{name}.{field} = {self.value(of)};")
        elif kind == 5:
            field, of = lot.choice(MIXED)
            self.declare(of, f"{name}.{field}")
        elif kind == 6:
            self.emit(f'{name}.t[{self.index(3, 1)}] = {self.whole("short", 2)};')
            self.declare("short", f"{name}.t[{self.index(3, 1)}]")
        elif kind == 7:
            self.emit(f'{name}.m[{self.index(3, 1)}] = few({self.value("float2")});')
            self.declare("float2", f"{name}.m[{self.index(3, 1)}]")
        elif kind == 8:
            self.emit(f'bump({name}, {self.whole("int", 1)});')
        elif kind == 9:
            field, of = lot.choice([held for held in MIXED if held[0] not in "sw"])
            pointer = self.new("p")
            to = "packed_float3" if field == "v" else of
            truth = self.whole("bool", 1)
            self.emit(f"thread {to} *{pointer} = ({truth}) ? &{name}.{field} : &{other}.{field};")
            self.emit(f"*{pointer} = {self.value(of)};")
            self.declare(of, f"{lot.choice([name, other])}.{field}")
        else:
            array, length = self.new("a"), lot.randrange(2, 4)
            values = [lot.choice([name, other, self.mix()]) for _ in range(length)]
            self.emit(f'Mix {array}[{length}] = {{ {", ".join(values)} }};')
            at = self.index(length, 1)
            self.emit(f'{array}[{at}].t[{self.index(3, 1)}] += short({self.whole("int", 1)});')
            self.emit(f'{array}[{self.index(length, 1)}].p.y = {self.value("float")};')
            copy = self.new("s")
            self.emit(f"Mix {copy} = {array}[{self.index(length, 1)}];")
            self.structures.append(copy)

    def record(self):
        """A record of the buffer by pointer, by value and by reference."""
        lot, name, how = self.lot, self.new("r"), self.lot.randrange(3)
        at = self.index(16, 1)
        self.emit(
            [
                f"device const Rec *{name} = in + {at};",
                f"Rec {name} = in[{at}];",
                f"device const Rec &{name} = in[{at}];",
            ][how]
        )
        of, field, tamed = lot.choice(FIELDS)
        self.declare(of, f'{tamed}({of}({name}{"->" if how == 0 else "."}{field}))')
        if how == 1:
            self.declare("float", f"tame({name}.m[{self.index(3, 1)}][{self.index(4, 1)}])")
        else:
            self.declare("float", f'weight({"*" if how == 0 else ""}{name})')

    def packed_vector(self, new):
        lot = self.lot
        if new:
            kinds = [("float", 3), ("short", 3), ("ushort", 2), ("half", 4), ("int", 3), ("uint", 2)]
            scalar, lanes = lot.choice(kinds + [("half", 3)])
            name, of = self.new("k"), f"packed_{scalar}{lanes}"
            self.emit(f"{of} {name} = {of}({self.value(vector(scalar, lanes))});")
            self.packed.append((name, scalar, lanes))
            return
        name, scalar, lanes = lot.choice(self.packed)
        if lot.random() < 0.6:
            self.emit(f"{name}[{self.index(lanes, 1)}] = {self.value(scalar)};")
        else:
            self.emit(f"{name} = packed_{scalar}{lanes}({self.value(vector(scalar, lanes))});")

    def new_matrix(self):
        lot = self.lot
        scalar, columns, rows = lot.choice(FLOATS), lot.choice([2, 3, 4]), lot.choice([2, 3, 4])
        name, of = self.new("m"), f"{scalar}{columns}x{rows}"
        held = [matrix for matrix in self.matrices if matrix[1] == scalar]
        turned = [matrix for matrix in held if matrix[2:] == (rows, columns)]
        pairs = [
            (left, right)
            for left in held
            for right in held
            if left[2] == right[3] and right[2] == columns and left[3] == rows
        ]
        share = lot.random()
        if turned and share < 0.4:
            value = f"transpose({lot.choice(turned)[0]})"
        elif pairs and share < 0.8:
            left, right = lot.choice(pairs)
            value = f"fewer({left[0]} * {right[0]})"
        else:
            texts = [self.few(scalar, self.number(scalar, rows, 1)).text for _ in range(columns)]
            value = f'{of}({", ".join(texts)})'
        self.emit(f"{of} {name} = {value};")
        self.matrices.append((name, scalar, columns, rows))

    def change_matrix(self):
        lot = self.lot
        name, scalar, columns, rows = lot.choice(self.matrices)
        kind = lot.randrange(3)
        if kind == 0:
            column = self.few(scalar, self.number(scalar, rows, 2)).text
            self.emit(f"{name}[{self.index(columns, 1)}] = {column};")
        elif kind == 1:
            value = self.few(scalar, self.number(scalar, 1, 2)).text
            self.emit(f"{name}[{self.index(columns, 1)}][{self.index(rows, 1)}] = {value};")
        else:
            alike = [held[0] for held in self.matrices if held[1:] == (scalar, columns, rows)]
            self.emit(f"{name} = fewer({name} {lot.choice('+-')} {lot.choice(alike)});")

    def own_atomic(self, once):
        """An atomic word that no other thread touches, so what it held is certain."""
        lot = self.lot
        if once:
            operations = ["add", "sub", "max", "min", "and", "or", "xor"]
            operation = lot.choice(["exchange"] + [f"fetch_{name}" for name in operations])
        words, of = lot.choice([("au", "uint"), ("ai", "int")])
        word = f"&{words}[32u + tid]"
        if once:
            self.declare(of, f"atomic_{operation}_explicit({word}, {self.whole(of, 2)}, {RELAXED})")
            return
        name = self.declare(of, f"atomic_load_explicit({word}, {RELAXED})")
        step, to = self.new("c"), f"{of}({name} ^ {self.whole(of, 1)})"
        exchange = f"atomic_compare_exchange_weak_explicit({word}, &{name}, {to}, {RELAXED}, {RELAXED})"
        self.emit(f"for (uint {step} = 0; {step} < 4u && !{exchange}; {step}++) {{ }}")

    # The whole kernel.

    def draw(self):
        lot = self.lot
        for name, kind, scalar in (
            ("t0", "texture2d", "half"),
            ("t1", "texture2d", "float"),
            ("t2", "depth2d", "float"),
        ):
            if lot.random() < 0.6:
                self.textures.append((name, kind, scalar))
        self.names = [("tid", "uint"), ("lid", "uint")]
        for at in range(lot.randrange(0, 3)):
            of = self.any_type()
            of = "int3" if split(of)[0] == "bool" else of
            self.emit(f"threadgroup {of} tg{at}[16];")
            self.shared.append((f"tg{at}", of))
        for name, of in self.shared:
            self.emit(f"{name}[lid] = {of}(lid % 8u);")
        if self.shared:
            self.emit(BARRIER)
        for of in ("float", "half4", "float3"):
            self.declare(of, f"tame({of}(words[(tid + {self.count + 1}u) % 64u]))")
        for of in ("int", "ushort2"):
            self.declare(of, f"{of}(uint(tid * {self.count + 1}u + 77u))")
        for _ in range(lot.randrange(6, 12)):
            self.statement(3)
        self.hash()

    def hash(self):
        def mix(text):
            self.emit(f"h = (h ^ {text}) * 16777619u;")

        self.emit("uint h = 2166136261u;")
        for name in self.structures:
            mix(
                f"uint({name}.r) ^ uint({name}.u >> 32) ^ as_type<uint>({name}.s) ^ "
                f"uint(ushort({name}.t[0])) << 8 ^ uint({name}.t[2])"
            )
            mix(f"uint(int(sum({name}) * 8))")
        for name, scalar, columns, rows in self.matrices:
            for at in range(columns):
                mix(f"uint(int(dot({name}[{at}] * 2, {scalar}{rows}(1)) + {at}))")
        for name, scalar, lanes in self.packed:
            for at in range(lanes):
                mix(f'uint(int({name}[{at}]{" * 8" if scalar in FLOATS else ""}))')
        for name, of in self.names:
            if name[0] != "v":
                continue
            scalar, lanes = split(of)
            for at in range(lanes):
                lane = f"{name}.{LANES[at]}" if lanes > 1 else name
                mix(f"uint(int(rint({lane} * 8)))" if scalar in FLOATS else f"uint({lane})")
                if BITS.get(scalar) == 64:
                    mix(f"uint(ulong({lane}) >> 32)")
        # Metal's validation stops a kernel that is bound what its compiler finds no use of.
        whole = "\n".join(self.lines)
        for name, line in (
            ("words", "h = h * 31u + uint(as_type<int>(words[tid % 64u]));"),
            ("in", "h = h * 31u + uint(in[tid % 16u].g.x);"),
            ("keep", "keep[tid].r[0] = short(tid);"),
            ("au", f"atomic_fetch_add_explicit(&au[31], 1u, {RELAXED});"),
            ("ai", f"atomic_fetch_add_explicit(&ai[31], 1, {RELAXED});"),
            ("t0", "h = h * 31u + uint(t0.read(uint2(tid & 1u, 0u)).x * 8);"),
            ("t1", "h = h * 31u + uint(t1.read(uint2(tid & 1u, 0u)).x * 8);"),
            ("t2", "h = h * 31u + uint(t2.read(uint2(tid & 1u, 0u)) * 8);"),
            ("t3", "t3.write(uint4(h), uint2(tid % 4u, tid / 4u % 4u), tid / 16u);"),
            ("t4", "t4.write(uint4(h), tid);"),
        ):
            if re.search(rf"\b{name}\b", whole):
                self.emit(line)

    def text(self, name):
        arguments = ["device const float *words [[buffer(0)]]", "device const Rec *in [[buffer(1)]]"]
        arguments += ["device Rec *keep [[buffer(2)]]", "device uint *out [[buffer(3)]]"]
        arguments += ["device atomic_uint *au [[buffer(4)]]", "device atomic_int *ai [[buffer(5)]]"]
        arguments += ["uint tid [[thread_position_in_grid]]"]
        arguments += ["uint lid [[thread_index_in_threadgroup]]"]
        for texture, kind, scalar in self.textures:
            arguments.append(f"{kind}<{scalar}> {texture} [[texture({texture[1]})]]")
        if "t3" in self.once:
            arguments.append("texture2d_array<uint, access::read_write> t3 [[texture(3)]]")
        if "t4" in self.once:
            arguments.append("texture_buffer<uint, access::read_write> t4 [[texture(4)]]")
        shared = ["    threadgroup atomic_uint shared;"] if "shared" in self.once else []
        body = "\n".join(shared + self.lines)
        return f'kernel void {name}({", ".join(arguments)}) {{\n{body}\n    out[tid] = h;\n}}\n'


CONSTANTS = """\
constant uint fc_word [[function_constant(0)]];
constant short fc_short [[function_constant(1)]];
constant uchar fc_byte [[function_constant(2)]];
constant float fc_value [[function_constant(3)]];
constant float2 fc_pair [[function_constant(4)]];
"""

SUPPORT = """\
struct Two { half x; float2 y; };
struct Rec { float a; half3 b; packed_float2 c; half d; packed_float3 e; int4 g; packed_half4 h; float i[3]; float4 m[3]; uchar4 n; Two q; packed_short3 r; ushort s[3]; ulong u; };
constexpr sampler near(filter::nearest, address::clamp_to_edge, coord::pixel);
// A multiple of 1/8 in [-16, 16).
template <typename T> static T fold(T x) { x = floor(x * 8) / 8; return x - 32 * floor(x / 32) - 16; }
// A multiple of 1/2 in [-2, 2).
template <typename T> static T few(T x) { x = floor(x * 2) / 2; return x - 4 * floor(x / 4) - 2; }
// What a buffer or a texture held, whatever it was.
static float tame(float x) { return fold(float(as_type<int>(x) >> 12 & 1023)); }
static half tame(half x) { return fold(half(as_type<short>(x) >> 2 & 127)); }
template <typename T> static vec<T, 2> tame(vec<T, 2> x) { return vec<T, 2>(tame(x.x), tame(x.y)); }
template <typename T> static vec<T, 3> tame(vec<T, 3> x) { return vec<T, 3>(tame(x.x), tame(x.y), tame(x.z)); }
template <typename T> static vec<T, 4> tame(vec<T, 4> x) { return vec<T, 4>(tame(x.x), tame(x.y), tame(x.z), tame(x.w)); }
static float unsigned_zero(float x) { return float(int(rint(x * 8))) / 8; }
static half unsigned_zero(half x) { return half(int(rint(x * 8))) / 8; }
template <typename T, int N> static vec<T, N> unsigned_zero(vec<T, N> x) { return vec<T, N>(vec<int, N>(rint(x * 8))) / 8; }
template <typename T> static T copysign_(T a, T b) { return select(-abs(a), abs(a), b >= T(0)); }
template <typename T> static void turn(thread T &x, T y) { T z = x; x = y; if (all(z == x)) x = z; }
template <typename T> __attribute__((noinline)) static void pass(thread T &x, T y) { x = max(x, y); }
template <typename T, int C, int N> static matrix<T, C, N> fewer(matrix<T, C, N> m) { for (int i = 0; i < C; i++) m[i] = few(m[i]); return m; }
struct Mix { float2 p; half3 q; int r; uchar4 s; float3x2 m; short t[3]; ulong u; packed_float3 v; bool w; };
struct Flat { float2 a; int2 b; half4 c; uint2 d; };
constant float TABLE_float[5] = { 0.5, -3.25, 7, 15.875, -16 };
constant half3 TABLE_half3[3] = { half3(1, -2.5, 3), half3(0.125h), half3(-7, 0, 4.5) };
constant short TABLE_short[5] = { 5, -7, 300, -32768, 32767 };
constant uint TABLE_uint[5] = { 0, 1, 0x80000000, 0xffffffff, 77 };
constant uchar TABLE_uchar[5] = { 0, 255, 7, 128, 33 };
constant long TABLE_long[5] = { -1, 0x123456789abcdef, 5, -0x7fffffffffffffff, 1l << 40 };
static Mix made(float a, int b) {
    Mix x = { float2(a, 1), half3(few(half(a))), b, uchar4(b, b >> 8, 3, 4), float3x2(1), { short(b), 2, short(b >> 3) }, ulong(b) * 0x100000001ul, packed_float3(a, 2, a), b > 5 };
    return x;
}
__attribute__((noinline)) static Mix turned(Mix x, uint n) {
    x.p = x.p.yx; x.r = int(uint(x.r) + n); x.t[n % 3] = short(x.r); x.m[n % 3] = few(x.p); x.w = !x.w; x.v[n % 3] = few(x.v.x);
    return x;
}
static void bump(thread Mix &x, int n) { x.u += ulong(n); x.s = x.s.wzyx; x.q[uint(n) % 3u] = 2.5h; thread short *t = x.t + uint(n) % 3u; *t = short(*t ^ n); }
static float sum(thread const Mix &x) { return fold(x.p.x + x.p.y + float(x.q.x + x.q.y) + float(x.q.z) + float(x.r & 15) + float(x.t[1] & 7) + x.m[2].x + x.v.y + (x.w ? 1 : 0)); }
static float weight(device const Rec &r) { return fold(tame(r.i[1]) + tame(r.m[1].z) + float(r.r[2] & 7) + float(r.u & 3)); }
"""

HEAD = """\
// Owned fixture: kernels drawn by lot from what MSL holds, by scripts/drawn-programs/drawn_programs.py.
// Every float is a multiple of 1/8 below 16 and each step exact in its type, every index and shift is
// kept in range and no divisor is zero, so any two right compilations agree in each bit. Written for
// this repository; no third-party source.
"""
PLAIN = "// metal-std: metal4.1\n// metal-optimize: off\n"
BEGIN = "#include <metal_stdlib>\nusing namespace metal;\n"


def drawn(seed, count, constants):
    """The kernels of a seed, each still to be named."""
    lot = random.Random(f"{seed}{' constants' if constants else ''}")
    kernels = []
    for _ in range(count):
        kernels.append(Kernel(lot, constants))
        kernels[-1].draw()
    return kernels


def passes_in_loop(kernel):
    """Whether a loop of the kernel calls `turned`, which takes and returns a large structure by value out
    of line: such a loop has held a Mac's GPU for a minute, and no new lot has one."""
    blocks = []
    for line in "\n".join(kernel.lines).split("\n"):
        looped = any(blocks) or bool(re.search(r"\b(?:for|while|do)\b", line))
        if looped and re.search(r"\bturned\(", line):
            return True
        for one in re.findall(r"[{}]", line):
            blocks.append(looped) if one == "{" else blocks.pop()
    return False


def module(kernels, constants, plain):
    text = HEAD + (PLAIN if plain else "") + BEGIN + (CONSTANTS if constants else "") + SUPPORT
    return text + "".join(f'\n{kernel.text(f"drawn_{at}")}' for at, kernel in enumerate(kernels))


# The committed fixtures: whether with function constants, whether without optimization, and the seed
# and place of each kernel.
PICKED = {
    "drawn_by_lot_structures": (
        False,
        False,
        [(9, 4), (12, 6), (4, 1), (7, 1), (9, 5), (3, 8), (10, 0), (5, 3), (13, 5), (10, 1)]
        + [(13, 8), (13, 0), (8, 8), (3, 9)],
    ),
    "drawn_by_lot_structures_plain": (
        False,
        True,
        [(6, 5), (14, 8), (11, 7), (4, 6), (9, 7), (8, 6)],
    ),
    "drawn_by_lot_specialized": (True, False, [(2, 9), (2, 6), (1, 5), (1, 8)]),
}
# The kernels of a seed's module.
LOT = 10


def fixtures():
    for name, (constants, plain, picked) in PICKED.items():
        kernels = [drawn(seed, LOT, constants)[at] for seed, at in picked]
        yield FIXTURES / f"{name}.metal", module(kernels, constants, plain)


def main():
    arguments = sys.argv[1:]
    if arguments in (["--fixtures"], ["--check"]):
        wrong = []
        for path, text in fixtures():
            if arguments == ["--fixtures"]:
                path.write_text(text)
            elif not path.is_file() or path.read_text() != text:
                wrong.append(path.name)
        if wrong:
            sys.exit(f'not as drawn: {", ".join(wrong)}; run {sys.argv[0]} --fixtures')
        return
    flags = [argument for argument in arguments if argument.startswith("--")]
    numbers = [argument for argument in arguments if argument.isdigit()]
    known = set(flags) <= {"--constants", "--unoptimized"}
    if not known or len(numbers) != 2 or len(arguments) != 2 + len(flags):
        sys.exit(__doc__)
    constants, plain = "--constants" in flags, "--unoptimized" in flags
    kernels = drawn(int(numbers[0]), int(numbers[1]), constants)
    kernels = [kernel for kernel in kernels if not passes_in_loop(kernel)]
    print(module(kernels, constants, plain), end="")


if __name__ == "__main__":
    main()
