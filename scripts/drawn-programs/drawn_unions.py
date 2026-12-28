#!/usr/bin/env python3
"""Draw compute kernels over unions, with the words a model of the unions' bytes gives for each.

A kernel sets one union or two of its own, each from its words or from bytes of a buffer read as the
union, then draws steps: a number of a member written; the numbers of a whole member read; a union
copied, always or on one way of a branch. At its end it reads every number of every member. The members
are numbers of 8, 16 and 32 bits, 64-bit integers, their vectors, packed or not, arrays of these, and a
structure. Metal's compiler holds such a union as one integer as wide as the whole.

What holds in every kernel: each byte of a union is set before any is read, and a number is moved as its
bits, so no NaN is computed with. No union is returned by a function: Metal's compiler copies one there
by the numbers of its largest member, and the bytes between them are lost.

The runtime's device test `walked_structures` runs the fixtures `shader_programs/drawn_unions*` and
compares what they write with `drawn_unions.words`. No recording holds them: Metal's own compiler
gives up on one of them (seen on the M3 Max).

Usage:
  drawn_unions.py SEED COUNT [--words]   print a module of COUNT kernels, or the words of each
  drawn_unions.py --fixtures             rewrite the committed fixtures
  drawn_unions.py --check                fail where a fixture is not so written
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES = ROOT / "crates/metal2vulkan-validation/fixtures/public/shader_programs"
SEED, COUNT = 1, 12

BYTES = {
    "char": 1, "uchar": 1, "short": 2, "ushort": 2, "half": 2,
    "int": 4, "uint": 4, "float": 4, "long": 8, "ulong": 8,
}  # fmt: skip
WORD = {1: "uchar", 2: "ushort", 4: "uint", 8: "ulong"}
WRAP = 0xFFFFFFFF
THREADS = 8
# The words of buffer 1, from 0: 256 bytes, no word of zeros.
GIVEN = [(0x41000800 + n * 0x00010107) & WRAP for n in range(64)]


def up(x, to):
    return (x + to - 1) // to * to


def drawn_type(lot):
    """A number, a vector or an array of them: its text, array length, size, alignment and numbers."""
    scalar, lanes = lot.choice(list(BYTES)), lot.choice([1, 2, 3, 3, 4])
    of = BYTES[scalar]
    if lanes == 1:
        ty, size, align, numbers = scalar, of, of, [("", 0, scalar)]
    elif lot.random() < 0.4:
        ty, size, align = f"packed_{scalar}{lanes}", of * lanes, of
        numbers = [(f"[{k}]", of * k, scalar) for k in range(lanes)]
    else:
        ty, size = f"{scalar}{lanes}", of * (4 if lanes == 3 else lanes)
        align, numbers = size, [("." + "xyzw"[k], of * k, scalar) for k in range(lanes)]
    if lot.random() < 0.5:
        count = lot.randrange(2, 5)
        numbers = [(f"[{k}]{p}", k * size + o, t) for k in range(count) for p, o, t in numbers]
        return ty, count, size * count, align, numbers
    return ty, 0, size, align, numbers


class Union:
    """A drawn union: its text, size and members, each its numbers (path, offset, type)."""

    def __init__(self, lot, name):
        self.name = name
        while True:
            self.members, lines, size, align = [], [], 0, 4
            for at in range(lot.randrange(2, 5)):
                if lot.random() < 0.3:
                    offset, inside, numbers, most = 0, [], [], 1
                    for k in range(lot.randrange(2, 4)):
                        ty, count, of, to, each = drawn_type(lot)
                        offset = up(offset, to)
                        numbers += [(f"m{at}.n{k}{p}", offset + o, t) for p, o, t in each]
                        inside.append(f"{ty} n{k}{f'[{count}]' if count else ''};")
                        offset, most = offset + of, max(most, to)
                    lines.append(f"    struct {{ {' '.join(inside)} }} m{at};")
                    offset = up(offset, most)
                else:
                    ty, count, offset, most, each = drawn_type(lot)
                    numbers = [(f"m{at}{p}", o, t) for p, o, t in each]
                    lines.append(f"    {ty} m{at}{f'[{count}]' if count else ''};")
                self.members.append(numbers)
                size, align = max(size, offset), max(align, most)
            self.size = up(size, align)
            if 12 <= self.size <= 64 and align <= 16:
                break
        lines.append(f"    uint words[{self.size // 4}];")
        self.text = "\n".join([f"union {name} {{", *lines, "};"])


class Kernel:
    """A drawn kernel: its text, and its steps on a model of the unions' bytes."""

    def __init__(self, lot, name):
        self.lot, self.name, self.of = lot, name, Union(lot, f"{name}_union")
        self.lines, self.steps = [], []
        self.held = ["a", "b"] if lot.random() < 0.7 else ["a"]
        for held in self.held:
            self.begin(held)
        for _ in range(lot.randrange(5, 12)):
            self.step()
        for held in self.held:
            for member in self.of.members:
                self.read(held, member)

    def begin(self, held):
        lot, size = self.lot, self.of.size
        if lot.random() < 0.5:
            count, by = 256 // size, lot.randrange(4)
            self.lines.append(f"{self.of.name} {held} = ((constant {self.of.name} *)in)[(i + {by}u) % {count}u];")
            every = b"".join(w.to_bytes(4, "little") for w in GIVEN)

            def step(e):
                at = (e["i"] + by) % count * size
                e[held] = bytearray(every[at : at + size])

        else:
            by = [lot.randrange(64) for _ in range(size // 4)]
            self.lines.append(f"{self.of.name} {held};")
            self.lines += [f"{held}.words[{k}] = in[(i + {b}u) & 63u];" for k, b in enumerate(by)]

            def step(e):
                e[held] = bytearray(b"".join(GIVEN[(e["i"] + b) & 63].to_bytes(4, "little") for b in by))

        self.steps.append(step)

    def word(self):
        a, b = self.lot.randrange(64), self.lot.randrange(3, 30)
        return self.lot.choice(
            [
                (f"i * {b}u + {a}u", lambda e: e["i"] * b + a),
                (f"in[(i + {a}u) & 63u]", lambda e: GIVEN[(e["i"] + a) & 63]),
                (f"(sum >> {b}u)", lambda e: e["sum"] >> b),
            ]
        )

    def read(self, held, member):
        """The numbers of a member read at once, into the sum."""
        texts = []
        for path, _, ty in member:
            text = f"as_type<{WORD[BYTES[ty]]}>({held}.{path})"
            low = f"uint({text})" if BYTES[ty] != 4 else text
            texts.append(f"({low} ^ uint({text} >> 32))" if BYTES[ty] == 8 else low)
        self.lines += [f"sum = (sum ^ {text}) * 33u;" for text in texts]

        def step(e):
            for _, at, ty in member:
                bits = int.from_bytes(e[held][at : at + BYTES[ty]], "little")
                e["sum"] = ((e["sum"] ^ (bits & WRAP) ^ (bits >> 32)) * 33) & WRAP

        self.steps.append(step)

    def step(self):
        lot, held = self.lot, self.lot.choice(self.held)
        kind = lot.choice(["store", "store", "read", "copy", "turn"])
        if kind == "read" or kind != "store" and len(self.held) == 1:
            self.read(held, lot.choice(self.of.members))
            return
        text, value = self.word()
        if kind == "store":
            path, at, ty = lot.choice(lot.choice(self.of.members))
            of = BYTES[ty]
            self.lines.append(f"{held}.{path} = as_type<{ty}>({WORD[of]}({text}));")

            def step(e):
                bits = value(e) & WRAP & ((1 << 8 * of) - 1)
                e[held][at : at + of] = bits.to_bytes(of, "little")

        else:
            other = "b" if held == "a" else "a"
            self.lines.append(f"{other} = {held};" if kind == "copy" else f"if ((({text}) & 1u) != 0u) {{ {other} = {held}; }}")

            def step(e):
                if kind == "copy" or value(e) & 1:
                    e[other][:] = e[held]

        self.steps.append(step)

    def text(self):
        body = ["uint sum = i;", *self.lines, "out[i] = sum;"]
        return "\n".join(
            [
                self.of.text,
                f"kernel void {self.name}(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],",
                "    uint i [[thread_position_in_grid]]) {",
                *("    " + line for line in body),
                "}",
            ]
        )

    def words(self):
        out = []
        for i in range(THREADS):
            e = {"i": i, "sum": i}
            for step in self.steps:
                step(e)
            out.append(e["sum"])
        return out


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, f"lot_{k}") for k in range(count)]


def module(seed, count):
    head = """// metal-std: metal4.0
//
// Owned fixture: unions drawn by lot by scripts/drawn-programs/drawn_unions.py. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""
    return head + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"


def fixtures():
    unoptimized = "\n".join(
        ["// metal-std: metal4.0", "// metal-optimize: off", "// metal-source: shader_programs/drawn_unions", ""]
    )
    words = "".join(f"{k.name} {' '.join(map(str, k.words()))}\n" for k in kernels(SEED, COUNT))
    return {
        "drawn_unions.metal": module(SEED, COUNT),
        "drawn_unions_o0.metal": unoptimized,
        "drawn_unions.words": words,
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
        seed, count = int(args[0]), int(args[1])
        if "--words" in args:
            for kernel in kernels(seed, count):
                print(kernel.name, *kernel.words())
        else:
            print(module(seed, count), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
