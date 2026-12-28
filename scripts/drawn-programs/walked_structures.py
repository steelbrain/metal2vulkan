#!/usr/bin/env python3
"""Draw compute kernels that walk structures by their bytes, with the words a model of those bytes
gives for each.

A kernel sets every member of one structure or two, then draws steps: a byte written or read at a place
the run picks, by a pointer to the structure or to one of its members; every byte written in a loop; a
member written or read; a whole structure copied. At its end it hashes every member. A structure holds
numbers of 8, 16 and 32 bits, their vectors, packed or not, arrays and a structure of these, and often a
pointer to the kernel's own output, which the last words are written through.

What holds in every kernel: a byte read or written is one a member of numbers holds, never the
pointer's and never padding; and a number is moved as its bits, so no NaN is computed with.

The runtime's device test `walked_structures` runs the fixtures `shader_programs/walked_by_lot*` and
compares what they write with `walked_by_lot.words`. No recording holds them: Metal's own
compiler gives other words for some (seen on the M3 Max), and a pointer that leaves the member it
starts at has no answer in the language, so its bytes are our own.

Usage:
  walked_structures.py SEED COUNT [--words]   print a module of COUNT kernels, or the words of each
  walked_structures.py --fixtures             rewrite the committed fixtures
  walked_structures.py --check                fail where a fixture is not so written
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES = ROOT / "crates/metal2vulkan-validation/fixtures/public/shader_programs"
SEED, COUNT = 1, 20

BYTES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "half": 2, "int": 4, "uint": 4, "float": 4}
WORD = {1: "uchar", 2: "ushort", 4: "uint"}
WRAP = 0xFFFFFFFF
THREADS = 16
# The words of buffer 1.
GIVEN = [7, 1, 0x10, 3, 0x80000001, 12, 0xFFFF, 5]


def up(x, to):
    return (x + to - 1) // to * to


class Structure:
    """A drawn structure: its text, size, alignment, numbers (path, offset, type) and pointer."""

    def __init__(self, lot, name, inner, pointer):
        self.name, self.inner, self.pointer, self.numbers = name, inner, None, []
        offset, self.align, lines = 0, 1, []
        members = ["number"] * lot.randrange(2, 5) + ["pointer"] * pointer + ["inner"] * bool(inner)
        lot.shuffle(members)
        if lot.random() < 0.6:
            members.insert(0, "array")
        for at, kind in enumerate(members):
            path = f"m{at}"
            if kind == "pointer":
                ty, size, align, numbers = "device uint *", 8, 8, []
            elif kind == "inner":
                ty, size, align = inner.name, inner.size, inner.align
                numbers = [("." + p, o, t) for p, o, t in inner.numbers]
            else:
                scalar = lot.choice(["char", "uchar"] if kind == "array" else list(BYTES))
                ty, size, align, numbers = self.vector(lot, scalar)
            count = 0
            if kind == "array" or kind == "number" and lot.random() < 0.3:
                count = lot.randrange(2, 5)
            offset = up(offset, align)
            if kind == "pointer":
                self.pointer = path
            each = [f"{path}[{k}]" for k in range(count)] if count else [path]
            for k, one in enumerate(each):
                self.numbers += [(one + p, offset + k * size + o, t) for p, o, t in numbers]
            gap = "" if ty.endswith("*") else " "
            lines.append(f"    {ty}{gap}{path}{f'[{count}]' if count else ''};")
            offset += size * max(count, 1)
            self.align = max(self.align, align)
        self.size = up(offset, self.align)
        self.text = f"struct {name} {{\n" + "\n".join(lines) + "\n};"

    @staticmethod
    def vector(lot, scalar):
        """A scalar or a vector of it: its type, size, alignment and lanes."""
        of, lanes = BYTES[scalar], lot.choice([1, 1, 2, 3, 4])
        if lanes == 1:
            return scalar, of, of, [("", 0, scalar)]
        if lot.random() < 0.5:
            each = [(f"[{k}]", of * k, scalar) for k in range(lanes)]
            return f"packed_{scalar}{lanes}", of * lanes, of, each
        whole = of * (4 if lanes == 3 else lanes)
        each = [("." + "xyzw"[k], of * k, scalar) for k in range(lanes)]
        return f"{scalar}{lanes}", whole, whole, each

    def places(self):
        """The offset of each byte a number holds."""
        return sorted(o + k for _, o, t in self.numbers for k in range(BYTES[t]))


class Thread:
    """What the model holds of one thread."""

    def __init__(self, i, size):
        self.i, self.sum, self.held = i, i, {"s": bytearray(size), "t": bytearray(size)}


class Kernel:
    """A drawn kernel: its text, and its steps on a model of the structures' bytes."""

    def __init__(self, lot, name):
        self.lot, self.name = lot, name
        inner = Structure(lot, f"{name}_inner", None, False) if lot.random() < 0.35 else None
        self.of = Structure(lot, f"{name}_whole", inner, lot.random() < 0.6)
        self.places, self.lines, self.steps = self.of.places(), [], []
        self.held = ["s", "t"] if lot.random() < 0.3 else ["s"]
        # A third only read by their bytes: every store of a member is then one a walk may read.
        self.reads = lot.random() < 0.35
        for held in self.held:
            for number in self.of.numbers:
                bits = lot.getrandbits(8 * BYTES[number[2]])
                self.store(held, number, (f"{bits}u + i", lambda e, bits=bits: bits + e.i))
            if self.of.pointer:
                self.lines.append(f"{held}.{self.of.pointer} = out + i * 8;")
        for _ in range(lot.randrange(5, 11)):
            self.step()
        self.finish()

    def word(self):
        """A word the run picks: its text, and its value."""
        kind, a, b = self.lot.randrange(5), self.lot.randrange(8), self.lot.randrange(1, 40)
        return [
            (f"i * {b}u", lambda e: e.i * b),
            (f"i + {b}u", lambda e: e.i + b),
            (f"in[(i + {a}u) & 7u]", lambda e: GIVEN[(e.i + a) & 7]),
            (f"(sum >> {a}u)", lambda e: e.sum >> a),
            (f"{b}u + in[{a}]", lambda e: b + GIVEN[a]),
        ][kind]

    def byte(self, held, text):
        """The byte of `held` that word `text` picks, by a pointer to it or to one of its members."""
        place = f"{self.name}_places[({text}) % {len(self.places)}u]"
        path, offset, _ = self.lot.choice(self.of.numbers)
        if self.lot.random() < 0.6 or path[-2:] in (".x", ".y", ".z", ".w") or path[-1] == "]":
            return f"((thread uchar *)&{held})[{place}]"
        return f"((thread uchar *)&{held}.{path})[int({place}) - {offset}]"

    def place(self, value):
        return self.places[(value & WRAP) % len(self.places)]

    def store(self, held, number, word):
        path, offset, ty = number
        text, value = word
        of = BYTES[ty]
        self.lines.append(f"{held}.{path} = as_type<{ty}>({WORD[of]}({text}));")

        def step(e):
            bits = value(e) & ((1 << 8 * of) - 1)
            e.held[held][offset : offset + of] = bits.to_bytes(of, "little")

        self.steps.append(step)

    @staticmethod
    def load(held, number):
        path, offset, ty = number
        of = BYTES[ty]
        text = f"as_type<{WORD[of]}>({held}.{path})"
        return text if of == 4 else f"uint({text})", lambda e: int.from_bytes(
            e.held[held][offset : offset + of], "little"
        )

    def step(self):
        lot, held = self.lot, self.lot.choice(self.held)
        (at, where), word = self.word(), self.word()
        kind = lot.choice(["read", "read", "store", "load", "copy"] + ["write", "write", "all", "turn"] * (not self.reads))
        if kind == "copy" and len(self.held) == 1:
            kind = "read"
        if kind == "store":
            self.store(held, lot.choice(self.of.numbers), word)
            return
        if kind == "read":
            self.lines.append(f"sum = sum * 31u + uint({self.byte(held, at)});")

            def step(e):
                e.sum = (e.sum * 31 + e.held[held][self.place(where(e))]) & WRAP

        elif kind == "load":
            text, value = self.load(held, lot.choice(self.of.numbers))
            self.lines.append(f"sum = (sum ^ {text}) * 17u;")

            def step(e):
                e.sum = ((e.sum ^ value(e)) * 17) & WRAP

        elif kind == "copy":
            other = "t" if held == "s" else "s"
            self.lines.append(f"{other} = {held};")

            def step(e):
                e.held[other][:] = e.held[held]

        elif kind == "write":
            self.lines.append(f"{self.byte(held, at)} = uchar({word[0]});")

            def step(e):
                e.held[held][self.place(where(e))] = word[1](e) & 255

        elif kind == "turn":
            self.lines.append(f"if ((({word[0]}) & 1u) != 0u) {{ {self.byte(held, at)} ^= 5; }}")

            def step(e):
                if word[1](e) & 1:
                    e.held[held][self.place(where(e))] ^= 5

        else:
            by, count = lot.randrange(1, 60), len(self.places)
            byte = self.byte(held, f"n + {at}")
            self.lines.append(f"for (uint n = 0; n < {count}u; n++) {{ {byte} = uchar(n * {by}u + {word[0]}); }}")

            def step(e):
                for n in range(count):
                    e.held[held][self.place(n + where(e))] = (n * by + word[1](e)) & 255

        self.steps.append(step)

    def finish(self):
        """Seven words that hash every member, and the sum."""
        self.ends = [[] for _ in range(7)]
        for k, number in enumerate(self.of.numbers):
            self.ends[k % 7].append(self.load(self.lot.choice(self.held), number))
        for k, end in enumerate(self.ends):
            self.lines.append(f"uint end{k} = {k}u;")
            self.lines += [f"end{k} = end{k} * 33u + {text};" for text, _ in end]
        to = f"s.{self.of.pointer}[" if self.of.pointer else "out[i * 8 + "
        self.lines += [f"{to}{k}] = end{k};" for k in range(7)] + [f"{to}7] = sum;"]

    def text(self):
        inner = [self.of.inner.text] if self.of.inner else []
        places = ", ".join(map(str, self.places))
        head = f"constant ushort {self.name}_places[{len(self.places)}] = {{{places}}};"
        body = ["uint sum = i;", f"{self.of.name} {', '.join(self.held)};", *self.lines]
        return "\n".join(
            [
                *inner,
                self.of.text,
                head,
                f"kernel void {self.name}(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],",
                "    uint i [[thread_position_in_grid]]) {",
                *("    " + line for line in body),
                "}",
            ]
        )

    def words(self):
        out = []
        for i in range(THREADS):
            e = Thread(i, self.of.size)
            for step in self.steps:
                step(e)
            for k, end in enumerate(self.ends):
                word = k
                for _, value in end:
                    word = (word * 33 + value(e)) & WRAP
                out.append(word)
            out.append(e.sum)
        return out


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, f"walk_{k}") for k in range(count)]


def module(seed, count):
    head = """// metal-std: metal4.0
//
// Owned fixture: structures walked by their bytes, drawn by lot by
// scripts/drawn-programs/walked_structures.py. Every byte a kernel names is one a number of its
// structure holds. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""
    return head + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"


def fixtures():
    unoptimized = "\n".join(
        ["// metal-std: metal4.0", "// metal-optimize: off", "// metal-source: shader_programs/walked_by_lot", ""]
    )
    words = "".join(f"{k.name} {' '.join(map(str, k.words()))}\n" for k in kernels(SEED, COUNT))
    return {
        "walked_by_lot.metal": module(SEED, COUNT),
        "walked_by_lot_o0.metal": unoptimized,
        "walked_by_lot.words": words,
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
