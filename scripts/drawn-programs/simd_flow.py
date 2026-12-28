#!/usr/bin/env python3
"""Draw compute kernels whose threads part and meet around SIMD-group functions, with the words a model gives.

A kernel keeps four words a thread. Its statements are arithmetic on them, a function of the SIMD group or of
the quad (sums, products of small numbers, minima, bits, running sums, broadcasts, votes, ballots, shuffles),
and what parts the threads: an `if` with or without an `else`, a `switch`, a loop whose trips a thread's own
word ends by its condition, a `break` or a `continue`, one in another, and calls of functions that hold the
same. The model runs the 32 threads of a SIMD group side by side with the set of those that are active.

What holds in every kernel, so that each word has one answer: a function of the group stands where the
threads that run it are those its text's structure says, never in an arm that leaves the loop; a shuffle and a
broadcast read a thread that is active there; a floating sum is of whole numbers it holds exactly; and a loop
runs three times at most, by a bound in its text. A short arm of plain numbers around a shuffle, a quad's
broadcast or `simd_is_first` runs on Metal for every thread that reaches its branch, and so it does in the
model (`short`); but not in a kernel compiled without optimization that gives its words to a function, where
each arm sets a word another function was given.

The conformance cases `simd-groups-part-and-meet` run the fixtures `shader_programs/simd_flow*`.

Usage:
  simd_flow.py SEED COUNT [--words | --unoptimized-words]
                                      print a module of COUNT kernels, or the words of each
  simd_flow.py --fixtures             rewrite the committed fixtures
  simd_flow.py --check                fail where a fixture is not so written
"""

import itertools
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walked_structures import FIXTURES, GIVEN, WRAP  # noqa: E402

SEED, COUNT = 1, 24
LANES, NAMES = 32, "abcd"
# The threads of a kernel and of its threadgroups, by its number: whole SIMD groups, and a last one cut short.
SHAPES = [(64, 32), (128, 64), (96, 64), (80, 40), (64, 64), (70, 48)]


def groups(at):
    """The number and the lanes of each SIMD group of kernel `at`, one threadgroup after another."""
    threads, group = SHAPES[at % len(SHAPES)]
    out, simds = [], -(-group // LANES)
    for start in range(0, threads, group):
        size, first = min(group, threads - start), start // group * simds
        out += [(first + lane // LANES, min(LANES, size - lane)) for lane in range(0, size, LANES)]
    return out


def signed(x):
    return x - (1 << 32) if x >> 31 else x


class Group:
    """A SIMD group as the model runs it: the words of each lane."""

    def __init__(self, number, lanes):
        self.number, self.lanes = number, lanes
        # The lanes that keep what a short arm gives, inside one.
        self.kept = None
        self.words = {}
        for lane in range(lanes):
            key = number * LANES + lane
            self.words[lane] = {
                "a": GIVEN[lane & 7] ^ key * 0x9E3779B9 & WRAP,
                "b": lane,
                "c": key * 7 + 3,
                "d": number,
                "lane": lane,
            }


def bits(lanes):
    return sum(1 << lane for lane in lanes)


def running(lanes, values, join, start, own):
    out, held = {}, start
    for lane in sorted(lanes):
        after = join(held, values[lane])
        out[lane], held = after if own else held, after
    return out


def folded(lanes, values, join):
    held = None
    for lane in sorted(lanes):
        held = values[lane] if held is None else join(held, values[lane])
    return dict.fromkeys(lanes, held)


ADD = lambda x, y: (x + y) & WRAP  # noqa: E731
# A function of the group: the text around its argument, and what each active lane gets of the active
# lanes' arguments. The second list's results differ from lane to lane.
SAME = [
    ("simd_sum({})", lambda n, v: folded(n, v, ADD)),
    ("simd_min({})", lambda n, v: folded(n, v, min)),
    ("simd_max({})", lambda n, v: folded(n, v, max)),
    ("uint(simd_min(int({})))", lambda n, v: folded(n, v, lambda x, y: x if signed(x) < signed(y) else y)),
    ("simd_and({} | 0xffff0000u)", lambda n, v: folded(n, {k: v[k] | 0xFFFF0000 for k in n}, lambda x, y: x & y)),
    ("simd_or({})", lambda n, v: folded(n, v, lambda x, y: x | y)),
    ("simd_xor({})", lambda n, v: folded(n, v, lambda x, y: x ^ y)),
    ("simd_product({} | 1u)", lambda n, v: folded(n, {k: v[k] | 1 for k in n}, lambda x, y: x * y & WRAP)),
    ("uint(simd_sum(float({} & 1023u)))", lambda n, v: folded(n, {k: v[k] & 1023 for k in n}, ADD)),
    ("uint(simd_max(half({} & 1023u)))", lambda n, v: folded(n, {k: v[k] & 1023 for k in n}, max)),
    (
        "uint(simd_sum(ushort({})))",
        lambda n, v: folded(n, {k: v[k] & 0xFFFF for k in n}, lambda x, y: (x + y) & 0xFFFF),
    ),
    ("simd_broadcast_first({})", lambda n, v: dict.fromkeys(n, v[min(n)])),
    ("uint(simd_all(({} & 6u) != 0))", lambda n, v: dict.fromkeys(n, int(all(v[k] & 6 for k in n)))),
    ("uint(simd_any(({} & 31u) == 7u))", lambda n, v: dict.fromkeys(n, int(any(v[k] & 31 == 7 for k in n)))),
    ("ballot(simd_ballot(({} & 4u) != 0))", lambda n, v: dict.fromkeys(n, bits(k for k in n if v[k] & 4))),
    ("(ballot(simd_active_threads_mask()) ^ {})", lambda n, v: {k: bits(n) ^ v[k] for k in n}),
]
OWN = [
    ("simd_prefix_inclusive_sum({})", lambda n, v: running(n, v, ADD, 0, True)),
    ("simd_prefix_exclusive_sum({})", lambda n, v: running(n, v, ADD, 0, False)),
    (
        "simd_prefix_exclusive_product({} | 1u)",
        lambda n, v: running(n, {k: v[k] | 1 for k in n}, lambda x, y: x * y & WRAP, 1, False),
    ),
    ("({} + uint(simd_is_first()))", lambda n, v: {k: ADD(v[k], int(k == min(n))) for k in n}),
]


def quads(lanes):
    return [[lane for lane in lanes if lane // 4 == quad] for quad in range(LANES // 4)]


def by_quad(join):
    def model(n, v):
        out = {}
        for quad in quads(n):
            if quad:
                out |= join(quad, v)
        return out

    return model


QUAD = [
    ("quad_sum({})", by_quad(lambda n, v: folded(n, v, ADD))),
    ("quad_max({})", by_quad(lambda n, v: folded(n, v, max))),
    ("quad_xor({})", by_quad(lambda n, v: folded(n, v, lambda x, y: x ^ y))),
    ("quad_broadcast_first({})", by_quad(lambda n, v: dict.fromkeys(n, v[min(n)]))),
    ("quad_prefix_exclusive_sum({})", by_quad(lambda n, v: running(n, v, ADD, 0, False))),
]


# What a loop's counter is called until its kernel is whole.
COUNTER = itertools.count()


class Moves:
    """A function that reads another lane of the group: `source` says which."""

    def __init__(self, text, source):
        self.text, self.source = text, source

    def model(self, lanes, values):
        return {lane: values[self.source(lane)] for lane in lanes if self.source(lane) in lanes}


MOVES = [
    *[Moves(f"simd_shuffle({{}}, ushort(lane ^ {by}u))", lambda k, by=by: k ^ by) for by in (1, 2, 3, 5, 16)],
    *[Moves(f"quad_broadcast({{}}, {by})", lambda k, by=by: (k & 28) + by) for by in range(4)],
    *[Moves(f"simd_broadcast({{}}, {by})", lambda k, by=by: by) for by in (0, 1, 6, 13, 31)],
    *[Moves(f"quad_shuffle({{}}, ushort(lane & 3) ^ {by})", lambda k, by=by: k ^ by) for by in (1, 2, 3)],
    *[Moves(f"simd_shuffle_rotate_down({{}}, {by})", lambda k, by=by: (k + by) % LANES) for by in (1, 7)],
    *[Moves(f"simd_shuffle_rotate_up({{}}, {by})", lambda k, by=by: (k - by) % LANES) for by in (1, 9)],
]


class Set:
    """A word takes a number: `word = word * k + number`."""

    def __init__(self, lot):
        (self.text, self.value), self.into, self.by = number(lot), lot.choice(NAMES), lot.randrange(3, 90) | 1

    def lines(self):
        return [f"{self.into} = {self.into} * {self.by}u + {self.text};"]

    def run(self, groups, active):
        for group, lanes in zip(groups, active):
            for lane in lanes:
                words = group.words[lane]
                words[self.into] = (words[self.into] * self.by + self.value(words)) & WRAP


class Joined:
    """A word takes a function of the group of a number. One that moves a word between lanes gives way to
    another function where some lane it reads is not active."""

    def __init__(self, lot):
        (self.argument, self.value), self.into = number(lot), lot.choice(NAMES)
        self.function, self.instead = lot.choice(SAME + OWN * 2 + QUAD), None
        if lot.random() < 0.35:
            move = lot.choice(MOVES)
            self.function, self.instead = (move.text, move.model), self.function

    def lines(self):
        return [f"{self.into} = {self.into} * 5u + {self.function[0].format(self.argument)};"]

    def run(self, groups, active):
        for group, lanes in zip(groups, active):
            if lanes:
                values = {lane: self.value(w) for lane, w in group.words.items()}
                # By the language's text a lane that reads one asleep gets no number.
                awake = lanes if group.kept is None else lanes & group.kept
                if awake and awake - self.function[1](sorted(awake), values).keys():
                    self.function, self.instead = self.instead, None
                    raise Asleep
                got = self.function[1](sorted(lanes), values)
                for lane in lanes:
                    group.words[lane][self.into] = (group.words[lane][self.into] * 5 + got.get(lane, 0)) & WRAP


class Asleep(Exception):
    """A function read a lane that is not active."""


def parted(groups, active, test):
    """The active lanes `test` holds for, and the others."""
    yes = [{lane for lane in lanes if test(group.words[lane])} for group, lanes in zip(groups, active)]
    return yes, [lanes - some for lanes, some in zip(active, yes)]


# The functions Metal's compiler gives every lane of a short arm's branch: it runs an arm that holds
# plain numbers and these alone, up to so many instructions, for all lanes that reach the branch, and
# chooses each word by the condition after it. Any other function of a group keeps the arm's lanes.
WIDE = re.compile(r"simd_shuffle|quad_shuffle|quad_broadcast|simd_is_first")
SHORT = 25


def size(arms):
    """About how many instructions the arms hold, and whether one is a function of `WIDE`; `None` where
    one keeps them the branch's."""
    held, wide = 0, False
    for one in [one for arm in arms for one in arm]:
        if isinstance(one, Branch):
            inner = short((one.yes, one.no)) and size((one.yes, one.no))
            if not inner:
                return None
            held, wide = held + inner[0] + 3, wide or inner[1]
        elif isinstance(one, (Set, Joined)):
            text = one.lines()[0]
            if isinstance(one, Joined) and not WIDE.search(text):
                return None
            held += len(re.findall(r" (?:[-+*&|^%]|>>) |simd_|quad_|bool", text))
            wide = wide or isinstance(one, Joined)
        else:
            return None
    return held, wide


class Compiled:
    """Whether the kernel's words are variables that functions the compiler left as calls are given: an arm
    that sets one is then no short one."""

    calls = False


def short(arms):
    """Whether the compiler runs these arms for every lane, in a way that shows in their words."""
    held = not Compiled.calls and size(arms)
    if not held or not held[1] or held[0] > SHORT:
        return False
    return len({one.into for arm in arms for one in arm if not isinstance(one, Branch)}) < 3


def part(groups, active, arms, takes):
    """Each of `arms` runs for the lanes `takes` names, or a short one for all of them."""
    if not short(arms):
        for arm, lanes in zip(arms, takes):
            arm.run(groups, lanes)
        return
    before = [{lane: dict(words) for lane, words in group.words.items()} for group in groups]
    after = []
    for arm, taken in zip(arms, takes):
        outer = [group.kept for group in groups]
        for group, words, lanes, held in zip(groups, before, taken, outer):
            group.words = {lane: dict(one) for lane, one in words.items()}
            group.kept = lanes if held is None else lanes & held
        arm.run(groups, active)
        after.append([group.words for group in groups])
        for group, held in zip(groups, outer):
            group.kept = held
    for at, group in enumerate(groups):
        group.words = before[at]
        for held, lanes in zip(after, takes):
            group.words |= {lane: held[at][lane] for lane in lanes[at]}


class Block(list):
    """Statements, one after another."""

    def lines(self):
        return ["    " + line for one in self for line in one.lines()]

    def run(self, groups, active):
        for one in self:
            one.run(groups, active)


class Branch:
    def __init__(self, lot, deep):
        self.text, self.test = condition(lot)
        self.yes = drawn(lot, deep + 1, lot.randrange(1, 4))
        self.no = drawn(lot, deep + 1, lot.randrange(1, 4) if lot.random() < 0.6 else 0)

    def lines(self):
        no = ["} else {", *self.no.lines()] if self.no else []
        return [f"if ({self.text}) {{", *self.yes.lines(), *no, "}"]

    def run(self, groups, active):
        part(groups, active, (self.yes, self.no), parted(groups, active, self.test))


class Switch:
    def __init__(self, lot, deep):
        (self.text, self.value), count = number(lot), lot.randrange(2, 5)
        self.wide = 3 if count > 2 else 1
        self.arms = [drawn(lot, deep + 2, lot.randrange(1, 3)) for _ in range(count)]

    def lines(self):
        out, last = [f"switch ({self.text} & {self.wide}u) {{"], len(self.arms) - 1
        for k, arm in enumerate(self.arms):
            head = "default" if k == last else f"case {k}"
            out += [f"    {head}: {{", *("    " + line for line in arm.lines()), "        break;", "    }"]
        return [*out, "}"]

    def run(self, groups, active):
        last = len(self.arms) - 1
        arm = lambda words: min(self.value(words) & self.wide, last)  # noqa: E731
        takes = [parted(groups, active, lambda words, k=k: arm(words) == k)[0] for k in range(last + 1)]
        if last == 1:
            return part(groups, active, self.arms, takes)
        for block, lanes in zip(self.arms, takes):
            block.run(groups, lanes)


class Loop:
    """A loop of two or three trips at most; `leaves` are the places a thread may leave a trip or the loop at."""

    def __init__(self, lot, deep):
        self.trips, self.counter = lot.randrange(2, 4), f"k{next(COUNTER)}"
        self.text, self.test = condition(lot) if lot.random() < 0.5 else ("", None)
        self.body = Block()
        for _ in range(lot.randrange(2, 5)):
            if lot.random() < 0.3:
                self.body.append(Leave(lot))
            else:
                self.body += drawn(lot, deep + 1, 1)

    def lines(self):
        more = f" && ({self.text})" if self.text else ""
        head = f"for (uint {self.counter} = 0; {self.counter} < {self.trips}{more}; {self.counter}++) {{"
        return [head, *self.body.lines(), "}"]

    def run(self, groups, active):
        for _ in range(self.trips):
            if self.test:
                active = parted(groups, active, self.test)[0]
            here = active
            for one in self.body:
                if isinstance(one, Leave):
                    gone, here = one.leaves(groups, here)
                    if one.word == "break":
                        active = [lanes - some for lanes, some in zip(active, gone)]
                else:
                    one.run(groups, here)


class Leave:
    """`if (..) break;` or `continue`, with a number set ahead of it."""

    def __init__(self, lot):
        (self.text, self.test), self.word = condition(lot), "break" if lot.random() < 0.6 else "continue"
        self.ahead = Block([Set(lot)] * (lot.random() < 0.5))

    def lines(self):
        return [f"if ({self.text}) {{", *self.ahead.lines(), f"    {self.word};", "}"]

    def leaves(self, groups, active):
        gone, stays = parted(groups, active, self.test)
        self.ahead.run(groups, gone)
        return gone, stays


class Call:
    """A function of the four words, which holds statements of its own."""

    def __init__(self, lot, name):
        self.name, self.body = name, drawn(lot, 1, lot.randrange(2, 5))
        self.kept = "[[gnu::noinline]] " * (lot.random() < 0.5)

    def lines(self):
        return [f"{self.name}(a, b, c, d, lane);"]

    def declared(self):
        words = ", ".join(f"thread uint &{x}" for x in NAMES)
        return "\n".join([f"{self.kept}static void {self.name}({words}, uint lane) {{", *self.body.lines(), "}"])

    def run(self, groups, active):
        self.body.run(groups, active)


def number(lot):
    """A number of the thread's: its text, and its value on a lane's words."""
    x, y, k = lot.choice(NAMES), lot.choice(NAMES), lot.randrange(1, 32)
    return lot.choice(
        [
            (x, lambda w: w[x]),
            (f"({x} + {k}u)", lambda w: ADD(w[x], k)),
            (f"({x} ^ {y} >> {k}u)", lambda w: w[x] ^ w[y] >> k),
            (f"({x} * {k}u + {y})", lambda w: (w[x] * k + w[y]) & WRAP),
            (f"({x} & {y})", lambda w: w[x] & w[y]),
            (f"(lane * {k}u + {x})", lambda w: (w["lane"] * k + w[x]) & WRAP),
        ]
    )


def condition(lot):
    """A condition: its text and its value."""
    (text, value), by, k = number(lot), lot.randrange(5), lot.randrange(1, 32)
    return lot.choice(
        [
            (f"({text} >> {by}u & 1u) != 0", lambda w: value(w) >> by & 1 != 0),
            (f"({text} & 31u) < {k}u", lambda w: value(w) & 31 < k),
            (f"(lane + {k}u) % {by + 2}u == 0", lambda w: (w["lane"] + k) % (by + 2) == 0),
            (f"lane < {k}u", lambda w: w["lane"] < k),
        ]
    )


class Lot(random.Random):
    """The lot, with the statements that hold no others."""

    leaves = [Set] + [Joined] * 4


def drawn(lot, deep, count):
    """So many statements, `deep` constructs down."""
    out = Block()
    for _ in range(count):
        ways = list(lot.leaves)
        if deep < 3:
            ways += [Branch, Branch, Loop, Switch]
        way = lot.choice(ways)
        out.append(way(lot) if way in lot.leaves else way(lot, deep))
    return out


class Kernel:
    """A drawn kernel, and the words the model gives of it."""

    def __init__(self, lot, at):
        self.name, self.at, self.calls = f"parts_{at}", at, []
        self.body = Block()
        for _ in range(lot.randrange(7, 12)):
            if lot.random() < 0.15:
                self.calls.append(Call(lot, f"{self.name}_f{len(self.calls)}"))
                self.body.append(self.calls[-1])
            else:
                self.body += drawn(lot, 0, 1)
        while True:
            try:
                self.run()
                break
            except Asleep:
                pass

    def run(self):
        self.held = [Group(number, lanes) for number, lanes in groups(self.at)]
        self.body.run(self.held, [set(range(group.lanes)) for group in self.held])

    def text(self):
        head = (
            f"kernel void {self.name}(device uint *out [[buffer(0)]], constant uint *in [[buffer(1)]],\n"
            "    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],\n"
            "    uint group [[threadgroup_position_in_grid]]) {\n"
        )
        simds = -(-SHAPES[self.at % len(SHAPES)][1] // LANES)
        start = (
            f"    uint number = group * {simds}u + simd, key = number * {LANES}u + lane;\n"
            "    uint a = in[lane & 7] ^ key * 0x9e3779b9u, b = lane, c = key * 7u + 3u, d = number;\n"
        )
        end = "\n".join(f"    out[key * 4u + {k}u] = {x};" for k, x in enumerate(NAMES))
        body = "\n".join(self.body.lines())
        # A loop's counter is numbered in the kernel's own order.
        text = "\n\n".join([*(call.declared() for call in self.calls), f"{head}{start}{body}\n{end}\n}}"])
        names = {name: f"k{at}" for at, name in enumerate(dict.fromkeys(re.findall(r"\bk\d+\b", text)))}
        return re.sub(r"\bk\d+\b", lambda found: names[found[0]], text)

    def words(self, optimized=True):
        Compiled.calls = not optimized and bool(self.calls)
        self.run()
        Compiled.calls = False
        threads, group = SHAPES[self.at % len(SHAPES)]
        out = [0] * (len(NAMES) * LANES * -(-threads // group) * -(-group // LANES))
        for one in self.held:
            for lane, words in one.words.items():
                for k, x in enumerate(NAMES):
                    out[(one.number * LANES + lane) * len(NAMES) + k] = words[x]
        return out


def kernels(seed, count):
    lot = Lot(seed)
    return [Kernel(lot, at) for at in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: kernels whose threads part and meet around SIMD-group functions, drawn by lot by
// scripts/drawn-programs/simd_flow.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

static uint ballot(simd_vote vote) {
    return uint(ulong(simd_vote::vote_t(vote)));
}
"""


def module(seed, count):
    text = HEAD + "\n" + "\n\n".join(k.text() for k in kernels(seed, count)) + "\n"
    loops = re.findall(r"\bfor \(uint k\d+ = 0; k\d+ < [23](?: && \(.*\))?; k\d+\+\+\) \{", text)
    assert len(loops) == len(re.findall(r"\b(?:for|while|goto|do)\b", re.sub(r"//.*", "", text))), "a loop unbounded"
    return text


def fixtures():
    source = "// metal-source: shader_programs/simd_flow"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    return {
        "simd_flow.metal": module(SEED, COUNT),
        "simd_flow_o0.metal": "\n".join(unoptimized),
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
        if len(args) > 2:
            for kernel in kernels(int(args[0]), int(args[1])):
                print(kernel.name, *kernel.words(args[2] == "--words"))
        else:
            print(module(int(args[0]), int(args[1])), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
