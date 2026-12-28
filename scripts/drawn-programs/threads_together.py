#!/usr/bin/env python3
"""Draw compute kernels whose threads work together, with the words a model gives for each.

The threads of a group share arrays in threadgroup or device memory, one element a thread, of numbers of
8, 16 and 32 bits, their vectors, packed or not, and structures of them; atomics, alone or as members of a
structure; and a list with its count. Between two barriers a thread writes elements no other thread
touches, whose bytes may lie in one word with another thread's, or reads any element nobody writes. It
copies whole elements, passes numbers round the group in a loop, joins numbers by atomics of every kind
and by compare and exchange, and appends to the list one by one or a SIMD group at a time. The last groups
of some grids are smaller.

What holds in every kernel: no thread reads or writes what another writes between the same two barriers,
atomics aside; what an order of threads or the width of a SIMD group decides is joined by an operation
that no order changes; and a number is moved as its bits, so no NaN is computed with.

No wrong answer of a device makes a kernel run on or write past its memory: a loop has a bound fixed in
the text ([`bounded`] holds every module to it), a place in the list stays inside it, and a thread whose
compare and exchange fails TRIES times gives up and says so in its last word, which is 0 otherwise.

The conformance cases `threads-together-by-lot` run the fixtures `shader_programs/threads_together*`.

Usage:
  threads_together.py SEED COUNT [--words|--rows]   print a module of COUNT kernels, the words of each, or
                                                    its grid, its group and the bytes of its argument
  threads_together.py --fixtures                    rewrite the committed fixtures
  threads_together.py --check                       fail where a fixture is not so written
"""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walked_structures import BYTES, FIXTURES, GIVEN, WORD, WRAP, Structure, up  # noqa: E402

SEED, COUNT = 1, 16
# Grids and threadgroups. A grid that is no multiple of its group ends in smaller ones.
SHAPES = [
    ((32, 1), (16, 1)),
    ((40, 1), (16, 1)),
    ((8, 8), (4, 4)),
    ((24, 1), (12, 1)),
    ((9, 4), (4, 4)),
    ((64, 1), (32, 1)),
    ((21, 1), (7, 1)),
]
# The bytes of device memory a group has for itself.
ROOM = 16384
# The words of a thread: hashes of the arrays, its sum, the list's counts, and whether it gave up.
HASHES = 5
WORDS = HASHES + 3
TRIES = 65536
LOOP = re.compile(r"\(uint (\w+) = 0; \1 < (?:\d+u|min\(\w+, \d+u\))(?: && !\w+)?; \1\+\+\)")
# Loops that memory alone ends, which `bounded` must refuse.
ENDLESS = [
    "while (!swapped) {}",
    "do { k++; } while (k < 4u);",
    "for (;;) {}",
    "for (uint k = 0; k < all; k++) {}",
    "for (uint k = 0, all = count; k < all; k++) {}",
    "for (uint k = 0; k < max(all, 16u); k++) {}",
]
JOINS = {
    "add": (0, lambda x, y: x + y),
    "min": (WRAP, min),
    "max": (0, max),
    "and": (WRAP, lambda x, y: x & y),
    "or": (0, lambda x, y: x | y),
    "xor": (0, lambda x, y: x ^ y),
}


def bounded(text):
    """Whether every loop of `text` ends by itself, whatever its memory holds."""
    code = re.sub(r"//.*", "", text)
    loops = [code[at.end() :].lstrip() for at in re.finditer(r"\bfor\b", code)]
    return not re.search(r"\b(while|do|goto)\b", code) and all(LOOP.match(loop) for loop in loops)


class Group:
    """What the model holds of one threadgroup: its place, its threads' sums and its memory."""

    def __init__(self, place, threads, shared):
        self.place, self.sum, self.n, self.counts = place, list(threads), len(threads), 0
        self.memory = {one.name: bytearray(one.size * one.count) for one in shared}
        self.atoms = {}

    def put(self, one, element, offset, size, value):
        at = element * one.size + offset
        self.memory[one.name][at : at + size] = (value & ((1 << 8 * size) - 1)).to_bytes(size, "little")

    def get(self, one, element, offset, size):
        at = element * one.size + offset
        return int.from_bytes(self.memory[one.name][at : at + size], "little")


class Shared:
    """An array the threads of a group share: its element's type, and where it lies."""

    def __init__(self, lot, kernel, name, count, argument):
        self.name, self.count, self.text = name, count, ""
        self.space = lot.choice(["local", "local", "device", "argument" if argument else "local"])
        if lot.random() < 0.45:
            self.ty, self.size, self.align, self.numbers = Structure.vector(
                lot, lot.choice([*BYTES, "uchar", "char", "ushort"])
            )
            return
        inner = Structure(lot, f"{kernel}_{name}_inner", None, False) if lot.random() < 0.3 else None
        of = Structure(lot, f"{kernel}_{name}", inner, False)
        self.text = "\n".join([*([inner.text] if inner else []), of.text])
        self.ty, self.size, self.align, self.numbers = of.name, of.size, of.align, of.numbers

    def places(self):
        """The offset of each byte a number of an element holds."""
        return sorted(offset + k for _, offset, ty in self.numbers for k in range(BYTES[ty]))

    def number(self, element, number):
        """The text of a number of element `element`, its offset, its type and its size."""
        path, offset, ty = number
        dot = "." if path and path[0] not in ".[" else ""
        return f"{self.name}[{element}]{dot}{path}", offset, ty, BYTES[ty]


def as_word(text, ty):
    word = f"as_type<{WORD[BYTES[ty]]}>({text})"
    return word if BYTES[ty] == 4 else f"uint({word})"


def from_word(ty, text):
    return f"as_type<{ty}>({WORD[BYTES[ty]]}({text}))"


class Kernel:
    """A drawn kernel: its text, and its steps on the model of a group."""

    def __init__(self, lot, name):
        self.lot, self.name, self.lines, self.steps = lot, name, [], []
        self.grid, self.group = lot.choice(SHAPES)
        self.most = most = self.group[0] * self.group[1]
        self.shared = []
        for k in range(lot.randrange(1, 4)):
            argument = all(one.space != "argument" for one in self.shared)
            self.shared.append(Shared(lot, name, f"s{k}", most, argument))
        self.atoms = lot.randrange(0, 4)
        self.atoms_lie = lot.choice(["threadgroup", "threadgroup", "device"])
        self.boxed, self.listed, self.waits = lot.random() < 0.5, lot.random() < 0.5, lot.random() < 0.3
        flags = ["mem_flags::mem_threadgroup"]
        if self.atoms_lie == "device" or any(one.space == "device" for one in self.shared):
            flags.append("mem_flags::mem_device")
        self.flags = " | ".join(flags)
        for one in self.shared:
            self.fill(one)
        for atom in range(self.atoms):
            self.start(atom, lot.getrandbits(20))
        self.barrier()
        kinds = [self.read, self.read, self.write, self.write, self.change, self.move, self.byte, self.turns]
        kinds += [self.join, self.join, self.exchange, self.load] * bool(self.atoms)
        kinds += [self.append, self.compact, self.join_groups, self.count] * self.listed
        for _ in range(lot.randrange(3, 8)):
            lot.choice(kinds)()
            self.barrier()
        self.finish()

    def barrier(self):
        waits = self.waits and self.lot.random() < 0.5
        self.lines.append(f"{self.name}_wait();" if waits else f"threadgroup_barrier({self.flags});")

    def word(self):
        """A word of thread `i`: its text, and its value."""
        kind, a, b = self.lot.randrange(6), self.lot.randrange(8), self.lot.randrange(1, 40)
        return [
            (f"i * {b}u", lambda e, i: i * b),
            (f"g + i + {b}u", lambda e, i: e.place + i + b),
            (f"in[(i + {a}u) & 7u]", lambda e, i: GIVEN[(i + a) & 7]),
            (f"(sum >> {a}u)", lambda e, i: e.sum[i] >> a),
            (f"{b}u + in[{a}]", lambda e, i: b + GIVEN[a]),
            ("sum", lambda e, i: e.sum[i]),
        ][kind]

    def own(self):
        """An element thread `i` alone names: its text, and its place among `n`."""
        by = self.lot.randrange(1, 30)
        return self.lot.choice(
            [
                ("i", lambda n, i: i),
                ("i", lambda n, i: i),
                (f"(i + {by}u) % n", lambda n, i: (i + by) % n),
                ("n - 1u - i", lambda n, i: n - 1 - i),
            ]
        )

    def any(self):
        """An element the run picks."""
        text, value = self.word()
        return f"({text}) % n", lambda e, i: (value(e, i) & WRAP) % e.n

    def each(self, does):
        """A step of the model that each thread takes behind the one before it."""
        self.steps.append(lambda e: [does(e, i) for i in range(e.n)])

    def sums(self, value):
        """A step that gives each thread its new sum, from what all held before it."""

        def step(e):
            e.sum = [value(e, i) & WRAP for i in range(e.n)]

        self.steps.append(step)

    def fill(self, one):
        """Every number of the array, one element a thread."""
        at, place = self.own()
        for number in one.numbers:
            text, offset, ty, size = one.number(at, number)
            bits, by = self.lot.getrandbits(8 * size), self.lot.randrange(1, 9)
            self.lines.append(f"{text} = {from_word(ty, f'{bits}u + i * {by}u + g')};")
            self.each(
                lambda e, i, offset=offset, size=size, bits=bits, by=by: e.put(
                    one, place(e.n, i), offset, size, bits + i * by + e.place
                )
            )

    def read(self):
        one = self.lot.choice(self.shared)
        at, place = self.any()
        text, offset, ty, size = one.number(at, self.lot.choice(one.numbers))
        self.lines.append(f"sum = sum * 31u + {as_word(text, ty)};")
        self.sums(lambda e, i: e.sum[i] * 31 + e.get(one, place(e, i), offset, size))

    def write(self):
        one = self.lot.choice(self.shared)
        at, place = self.own()
        for number in self.lot.sample(one.numbers, self.lot.randrange(1, min(4, len(one.numbers)) + 1)):
            text, offset, ty, size = one.number(at, number)
            word, value = self.word()
            self.lines.append(f"{text} = {from_word(ty, word)};")
            self.each(
                lambda e, i, offset=offset, size=size, value=value: e.put(one, place(e.n, i), offset, size, value(e, i))
            )

    def change(self):
        one = self.lot.choice(self.shared)
        whole = [number for number in one.numbers if number[2] not in ("half", "float")]
        if not whole:
            return
        at, place = self.own()
        text, offset, ty, size = one.number(at, self.lot.choice(whole))
        word, value = self.word()
        self.lines.append(f"{text} ^= {ty}({word});")

        def does(e, i):
            element = place(e.n, i)
            e.put(one, element, offset, size, e.get(one, element, offset, size) ^ value(e, i))

        self.each(does)

    def byte(self):
        one = self.lot.choice(self.shared)
        at, place = self.own()
        offset, (word, value) = self.lot.choice(one.places()), self.word()
        space = "device" if one.space == "device" else "threadgroup"
        self.lines.append(f"(({space} uchar *)&{one.name}[{at}])[{offset}] = uchar({word});")
        self.each(lambda e, i: e.put(one, place(e.n, i), offset, 1, value(e, i)))

    def move(self):
        """Each thread takes a whole element, waits, and puts it at its own place."""
        one, taken = self.lot.choice(self.shared), f"taken{len(self.lines)}"
        (whence, source), (at, place) = self.any(), self.own()
        self.lines.append(f"{one.ty} {taken} = {one.name}[{whence}];")
        self.barrier()
        self.lines.append(f"{one.name}[{at}] = {taken};")

        def step(e):
            took = [[e.get(one, source(e, i), k, 1) for k in one.places()] for i in range(e.n)]
            for i in range(e.n):
                for k, value in zip(one.places(), took[i]):
                    e.put(one, place(e.n, i), k, 1, value)

        self.steps.append(step)

    def turns(self):
        """Rounds in which each thread leaves a number and reads one of a neighbour's."""
        one, rounds = self.lot.choice(self.shared), self.lot.randrange(2, 5)
        number = self.lot.choice(one.numbers)
        own, offset, ty, size = one.number("i", number)
        other = one.number("(i + r + 1u) % n", number)[0]
        self.lines += [f"for (uint r = 0; r < {rounds}u; r++) {{", f"{own} = {from_word(ty, 'sum + r')};"]
        self.barrier()
        self.lines.append(f"sum = sum * 5u + {as_word(other, ty)};")
        self.barrier()
        self.lines.append("}")

        def step(e):
            for r in range(rounds):
                for i in range(e.n):
                    e.put(one, i, offset, size, e.sum[i] + r)
                read = [e.get(one, (i + r + 1) % e.n, offset, size) for i in range(e.n)]
                e.sum = [(was * 5 + new) & WRAP for was, new in zip(e.sum, read)]

        self.steps.append(step)

    def atom(self, atom):
        """An atomic's address: the list's count, or one of the kernel's own."""
        if atom == "count":
            return "&count"
        return f"&box.a{atom}" if self.boxed else f"&atoms[{atom}]"

    def start(self, atom, value):
        """The last thread sets the atomic."""
        self.lines.append(
            f"if (i == n - 1u) atomic_store_explicit({self.atom(atom)}, {value}u, memory_order_relaxed);"
        )
        self.steps.append(lambda e: e.atoms.__setitem__(atom, value))

    def loaded(self, atom):
        return f"atomic_load_explicit({self.atom(atom)}, memory_order_relaxed)"

    def join(self):
        atom, (word, value) = self.lot.randrange(self.atoms), self.word()
        name = self.lot.choice([*JOINS, "sub"])
        joined = JOINS[name][1] if name in JOINS else lambda x, y: x - y
        self.lines.append(f"atomic_fetch_{name}_explicit({self.atom(atom)}, {word}, memory_order_relaxed);")

        def does(e, i):
            e.atoms[atom] = joined(e.atoms[atom], value(e, i) & WRAP) & WRAP

        self.each(does)

    def exchange(self):
        atom, (word, value) = self.lot.randrange(self.atoms), self.word()
        name, at = len(self.lines), self.atom(atom)
        order = "memory_order_relaxed, memory_order_relaxed"
        swap = f"atomic_compare_exchange_weak_explicit({at}, &was{name}, was{name} + ({word}) * 3u, {order})"
        self.lines += [
            f"uint was{name} = {self.loaded(atom)};",
            f"bool done{name} = false;",
            f"for (uint k = 0; k < {TRIES}u && !done{name}; k++) {{ done{name} = {swap}; }}",
            f"if (!done{name}) gave_up = 1u;",
        ]

        def does(e, i):
            e.atoms[atom] = (e.atoms[atom] + value(e, i) * 3) & WRAP

        self.each(does)

    def load(self):
        atom = self.lot.randrange(self.atoms)
        self.lines.append(f"sum ^= {self.loaded(atom)} * 7u;")
        self.sums(lambda e, i: e.sum[i] ^ e.atoms[atom] * 7)

    def totalled(self):
        """The list's numbers, however they stand in it, go into each sum; the list is empty again."""
        name = len(self.lines)
        self.barrier()
        turn = f"total{name} += list[k] * 5u + 1u;"
        self.lines += [
            f"uint total{name} = 0, all{name} = {self.loaded('count')};",
            f"for (uint k = 0; k < min(all{name}, {self.most}u); k++) {{ {turn} }}",
            f"sum ^= total{name};",
            f"counts = counts * 33u + all{name};",
        ]
        self.barrier()
        self.start("count", 0)

    def listing(self, chosen, value):
        """The step that adds the numbers of the threads `chosen` names."""

        def step(e):
            listed = [value(e, i) & WRAP for i in range(e.n) if chosen(e, i)]
            total = sum(one * 5 + 1 for one in listed)
            e.sum = [(one ^ total) & WRAP for one in e.sum]
            e.counts = (e.counts * 33 + len(listed)) & WRAP

        self.steps.append(step)

    def append(self):
        (word, value), by = self.word(), self.lot.randrange(1, 9)
        place = "atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed)"
        self.lines.append(f"if (((i + {by}u) & 3u) != 0u) {{ list[min({place}, {self.most - 1}u)] = {word}; }}")
        self.totalled()
        self.listing(lambda e, i: (i + by) & 3, value)

    def compact(self):
        """A SIMD group takes a run of the list for those of its threads that have a number to add."""
        (word, value), (test, keeps) = self.word(), self.word()
        name, last = f"{len(self.lines)}", self.most - 1
        self.lines += [
            f"uint keep{name} = ({test}) & 1u, kept{name} = simd_sum(keep{name});",
            f"uint before{name} = simd_prefix_exclusive_sum(keep{name});",
            f"uint from{name} = simd_is_first() ? atomic_fetch_add_explicit(&count, kept{name}, memory_order_relaxed) : 0u;",
            f"from{name} = simd_broadcast_first(from{name});",
            f"if (keep{name} != 0u) {{ list[min(from{name} + before{name}, {last}u)] = {word}; }}",
        ]
        self.totalled()
        self.listing(lambda e, i: keeps(e, i) & 1, value)

    def counted(self, value):
        """The count goes into each sum, and is 0 again."""
        self.barrier()
        self.lines.append(f"sum = (sum ^ {self.loaded('count')}) * 3u;")
        self.barrier()
        self.start("count", 0)

        def step(e):
            joined = value(e) & WRAP
            e.sum = [((one ^ joined) * 3) & WRAP for one in e.sum]

        self.steps.append(step)

    def join_groups(self):
        """Each SIMD group's join of a number, joined once more over the threadgroup."""
        (word, value), name = self.word(), self.lot.choice(list(JOINS))
        start, joined = JOINS[name]
        self.start("count", start)
        self.barrier()
        simd = f"simd_{'sum' if name == 'add' else name}(uint({word}))"
        self.lines.append(f"uint joined{len(self.lines)} = {simd};")
        self.lines.append(
            f"if (simd_is_first()) atomic_fetch_{name}_explicit(&count, joined{len(self.lines) - 1}, "
            "memory_order_relaxed);"
        )

        def all_joined(e):
            all = start
            for i in range(e.n):
                all = joined(all, value(e, i) & WRAP) & WRAP
            return all

        self.counted(all_joined)

    def count(self):
        """How many threads a test holds for, a SIMD group's ballot at a time."""
        test, value = self.word()
        ballot = f"ballot{len(self.lines)}"
        self.lines.append(f"ulong {ballot} = ulong(simd_vote::vote_t(simd_ballot((({test}) & 3u) != 0u)));")
        self.lines.append(
            f"if (simd_is_first()) atomic_fetch_add_explicit(&count, uint(popcount({ballot})), memory_order_relaxed);"
        )
        self.counted(lambda e: sum(1 for i in range(e.n) if value(e, i) & 3))

    def finish(self):
        """Words that hash every number of the arrays, the sum with the atomics, and what `WORDS` names."""
        self.ends = [[] for _ in range(HASHES)]
        numbers = [(one, number) for one in self.shared for number in one.numbers]
        for k, (one, number) in enumerate(numbers):
            at, place = self.any() if self.lot.random() < 0.3 else ("i", lambda e, i: i)
            text, offset, ty, size = one.number(at, number)
            self.ends[k % len(self.ends)].append((as_word(text, ty), (one, place, offset, size)))
        for k, end in enumerate(self.ends):
            self.lines.append(f"uint end{k} = {k}u;")
            self.lines += [f"end{k} = end{k} * 33u + {text};" for text, _ in end]
        for atom in range(self.atoms):
            self.lines.append(f"sum = sum * 3u + {self.loaded(atom)};")
        self.lines += [f"out[at * {WORDS}u + {k}u] = end{k};" for k in range(len(self.ends))]
        ends = ["sum", "counts", "gave_up"]
        self.lines += [f"out[at * {WORDS}u + {HASHES + k}u] = {end};" for k, end in enumerate(ends)]

    def argument(self):
        """The bytes of the threadgroup memory the encoder gives."""
        return sum(up(one.size * one.count, 16) for one in self.shared if one.space == "argument")

    def text(self):
        head = ["device uint *out [[buffer(0)]]", "constant uint *in [[buffer(1)]]", "device uchar *room [[buffer(2)]]"]
        body, structures, taken = [], [one.text for one in self.shared if one.text], 0
        for one in self.shared:
            if one.space == "local":
                body.append(f"threadgroup {one.ty} {one.name}[{one.count}];")
            elif one.space == "argument":
                head.append(f"threadgroup {one.ty} *{one.name} [[threadgroup(0)]]")
            else:
                body.append(f"device {one.ty} *{one.name} = (device {one.ty} *)(room + g * {ROOM}u + {taken}u);")
                taken += up(one.size * one.count, 16)
        if self.atoms:
            box = f"{self.name}_atoms"
            if self.boxed:
                members = " ".join(f"atomic_uint a{k}; ushort beside{k};" for k in range(self.atoms))
                structures.append(f"struct {box} {{ {members} }};")
            place = f"(room + g * {ROOM}u + {taken}u)"
            body.append(
                {
                    ("device", True): f"device {box} &box = *(device {box} *){place};",
                    ("device", False): f"device atomic_uint *atoms = (device atomic_uint *){place};",
                    ("threadgroup", True): f"threadgroup {box} box;",
                    ("threadgroup", False): f"threadgroup atomic_uint atoms[{self.atoms}];",
                }[self.atoms_lie, self.boxed]
            )
        assert taken < ROOM - 64
        if self.listed:
            body += ["threadgroup atomic_uint count;", f"threadgroup uint list[{self.group[0] * self.group[1]}];"]
        # What names no other line's name stands first: threadgroup variables, then the numbers they need.
        body.sort(key=lambda line: not line.startswith("threadgroup"))
        head += [
            "uint i [[thread_index_in_threadgroup]]",
            "uint2 group [[threadgroup_position_in_grid]]",
            "uint2 groups [[threadgroups_per_grid]]",
            "uint2 position [[thread_position_in_grid]]",
            "uint2 grid [[threads_per_grid]]",
            "uint2 size [[threads_per_threadgroup]]",
        ]
        locals_ = [line for line in body if line.startswith("threadgroup")]
        rest = [line for line in body if not line.startswith("threadgroup")]
        places = [
            "uint n = size.x * size.y, g = group.y * groups.x + group.x;",
            "uint at = position.y * grid.x + position.x, sum = at, counts = 0, gave_up = 0;",
        ]
        begin = ["if (i == n - 1u) atomic_store_explicit(&count, 0u, memory_order_relaxed);"] * self.listed
        waits = [f"static void {self.name}_wait() {{ threadgroup_barrier({self.flags}); }}"] * self.waits
        return "\n".join(
            [
                *structures,
                *waits,
                f"kernel void {self.name}({(',' + chr(10) + '    ').join(head)}) {{",
                *("    " + line for line in locals_ + places + rest + begin + self.lines),
                "}",
            ]
        )

    def words(self):
        (across, down), (width, height) = self.grid, self.group
        out, place = [0] * (across * down * WORDS), 0
        for y in range(0, down, height):
            for x in range(0, across, width):
                threads = [
                    at * across + k
                    for at in range(y, min(y + height, down))
                    for k in range(x, min(x + width, across))
                ]
                e = Group(place, threads, self.shared)
                for step in self.steps:
                    step(e)
                for i, thread in enumerate(threads):
                    for k, end in enumerate(self.ends):
                        word = k
                        for _, (one, where, offset, size) in end:
                            word = (word * 33 + e.get(one, where(e, i), offset, size)) & WRAP
                        out[thread * WORDS + k] = word
                    last = e.sum[i]
                    for atom in range(self.atoms):
                        last = (last * 3 + e.atoms[atom]) & WRAP
                    out[thread * WORDS + HASHES] = last
                    out[thread * WORDS + HASHES + 1] = e.counts
                place += 1
        return out


def kernels(seed, count):
    lot = random.Random(seed)
    return [Kernel(lot, f"together_{k}") for k in range(count)]


def module(seed, count):
    head = """// metal-std: metal4.0
//
// Owned fixture: kernels whose threads work together, drawn by lot by
// scripts/drawn-programs/threads_together.py. No thread touches what another writes between the
// same two barriers, atomics aside. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""
    text = head + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"
    assert bounded(text), "a loop that a device's wrong answer may not end"
    return text


def fixtures():
    source = "// metal-source: shader_programs/threads_together"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    return {
        "threads_together.metal": module(SEED, COUNT),
        "threads_together_o0.metal": "\n".join(unoptimized),
    }


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for name, text in fixtures().items():
            (FIXTURES / name).write_text(text)
    elif args == ["--check"]:
        assert not any(map(bounded, ENDLESS)), "`bounded` takes a loop with no end of its own"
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
                print(kernel.name, *kernel.grid, *kernel.group, kernel.argument())
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
