#!/usr/bin/env python3
"""Draw vertex and fragment functions, by turning the kernels of the other scripts here into functions of a
draw, and kernels between them.

A thread of a kernel becomes a vertex of a draw of points that rasterizes nothing, or a pixel of a target of
eight a row that two triangles cover, whose shared edge brings helper threads. The words stay those the
kernel's script works out:

  sampled    `sampled_textures.py`: textures sampled, gathered, compared and read
  graphs     `argument_graphs.py`: argument buffers walked to numbers, textures and samplers
  programs   `drawn_programs.py`: whole small programs, those without threadgroup memory
  written    `written_textures.py`: textures written, read back and counted in, where a barrier of the
             kernel's threadgroup ends the pass and the next one goes on
  counted    drawn here: each atomic of device memory, on elements of a thread's own, whose answers it
             keeps, and on ones that threads share, where a pass has one operation for an array of numbers

What holds in every function besides what its kernel's script says: a draw may run a vertex more than once,
so a vertex function does nothing whose repetition changes a word (`twice`).

`crates/metal2vulkan-conformance/stage-lots.tsv` holds the rows of the cases `*-by-lot-in-fragments`,
`-in-vertices` and `-in-turns-of-stages`: a line a pass (`run`: its stage, its function, and the buffers, the
textures and the samplers it is bound) and a line a buffer an argument buffer leads to or is (`buffer`: where
it is bound, and its words as `argument_graphs.py` writes them, `w` a texture of `textures_written_by_lot`).
A line `later` marks a row whose function the language of an older program lacks.

Usage:
  stage_functions.py --words FAMILY   print the words of each row of a family, a row a line
  stage_functions.py --fixtures       rewrite the committed fixtures and rows
  stage_functions.py --check          fail where one is not so written
"""

import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import argument_graphs  # noqa: E402
import drawn_programs  # noqa: E402
import sampled_textures  # noqa: E402
import written_textures  # noqa: E402
from walked_structures import FIXTURES, GIVEN, ROOT, WRAP  # noqa: E402

ROWS = ROOT / "crates/metal2vulkan-conformance/stage-lots.tsv"
SEED = 2
mix = sampled_textures.mix
WHERE = {"fragment": "in-fragments", "vertex": "in-vertices", "turns": "in-turns-of-stages"}
# What a vertex function leaves alone, as a vertex runs once or more: a number that grows each time, and
# reading what it writes itself.
ONCE = re.compile(r"\batomic_(?:fetch_(?:add|sub|xor)|exchange|compare)|\bgot = atomic_fetch")
READS, WRITES = re.compile(r"\.read\(|_load_"), re.compile(r"\.write\(|_f\d+\(|_store_|_fetch_")

HEAD = """// metal-std: metal4.0
//
// Owned fixture: {what}, drawn by lot by
// scripts/drawn-programs/stage_functions.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

// The two triangles that cover a target.
vertex float4 covers(uint v [[vertex_id]]) {{
    return float4(float(v & 1u) * 2.0f - 1.0f, float(v >> 1u) * 2.0f - 1.0f, 0.0f, 1.0f);
}}
"""


def staged(text, stage):
    """The text with its one kernel as a function of `stage`, whose thread's number is as it was."""
    if stage == "kernel":
        return text
    found = re.search(r"^kernel void (\w+)\((.*?)\) \{\n", text, re.M | re.S)
    head = found.group(2)
    thread = re.search(r"uint (\w+) \[\[thread_position_in_grid\]\]", head).group(1)
    first = ""
    if stage == "fragment":
        head = head.replace(f"uint {thread} [[thread_position_in_grid]]", "float4 pixel [[position]]")
        first = f"    uint {thread} = uint(pixel.y) * 8u + uint(pixel.x);\n"
    else:
        head = head.replace("[[thread_position_in_grid]]", "[[vertex_id]]")
    lid = re.search(r",\s*uint (\w+) \[\[thread_index_in_threadgroup\]\]", head)
    if lid:
        head = head.replace(lid.group(0), "")
        if re.search(rf"\b{lid.group(1)}\b", text[found.end() :]):
            first += f"    uint {lid.group(1)} = {thread} % 16u;\n"
    return f"{text[: found.start()]}{stage} void {found.group(1)}({head}) {{\n{first}{text[found.end() :]}"


def twice(text):
    """Whether a thread that runs `text` again leaves what it left."""
    return not ONCE.search(text) and not (READS.search(text) and WRITES.search(text))


class Turn:
    """One pass: its stage, its function's name, and what it is bound."""

    def __init__(self, stage, name, buffers, textures=(), samplers=()):
        self.stage, self.name, self.bound = stage, name, [list(buffers), list(textures), list(samplers)]

    def line(self):
        return "\t".join(["run", self.stage, self.name] + [" ".join(map(str, one)) or "-" for one in self.bound])


class Row:
    """A row of a case: its text, its passes, its buffers' lines, or `later` where an older
    program's language lacks what it does, and its words where a model gives them."""

    def __init__(self, case, text, turns, buffers=(), words=None):
        self.case, self.text, self.turns, self.buffers, self.words = case, text, turns, buffers, words
        self.name = re.match(r"[a-z]+_\d+", turns[0].name).group()

    def lines(self):
        return [f"{self.case}\t{self.name}\t{line}" for line in [*(t.line() for t in self.turns), *self.buffers]]


def turned(family, count, kernels, rows):
    """`count` kernels as fragment functions and vertex functions by turns."""
    out = []
    for at, one in enumerate(kernels):
        stage = ("fragment", "vertex")[at % 2]
        out.append(rows(f"{family}-{WHERE[stage]}", stage, one))
    assert len(out) == count
    return out


def sampled():
    def row(case, stage, one):
        textures = [f"{k}=t{at}" for k, at in enumerate(one.textures())]
        turn = Turn(stage, one.name, [0, 1], textures, sorted(one.bound))
        text = staged(one.text(), stage)
        # Before Metal 2.3 a Mac's `sample_compare` takes no level but a zero written as such.
        later = bool(re.search(r"sample_compare\(.*level\((?!0\.0f\))", text))
        if later:
            text = f"#if __METAL_VERSION__ >= 230\n{text}\n#endif"
        return Row(case, text, [turn], ["later"] * later, one.words())

    text = HEAD.format(what="draws that sample, gather, compare and read textures")
    text += sampled_textures.HEAD.split("using namespace metal;\n")[1]
    return text, turned("textures-sampled-by-lot", 16, sampled_textures.kernels(SEED, 16), row)


def graphs():
    def row(case, stage, one):
        lines = [line.split("\t", 1)[1] for line in one.rows()]
        roots = [k + 2 for k in range(len(one.roots))]
        turn = Turn(stage, one.name, [0, 1, *roots])
        return Row(case, staged(one.text(), stage), [turn], [f"buffer\t{line}" for line in lines], one.words())

    text = HEAD.format(what="draws that read their way through argument buffers")
    text += argument_graphs.HEAD.split("using namespace metal;\n")[1]
    return text, turned("argument-graphs-drawn-by-lot", 14, argument_graphs.kernels(SEED, 14), row)


def programs():
    """The kernels of further seeds that share nothing by a threadgroup; one drawn as a vertex function writes
    its words alone."""
    names = ["words", "in", "keep", "out", "au", "ai"]

    def fits(kernel, stage):
        lines = "\n".join(kernel.lines)
        if "threadgroup" in lines or "shared" in kernel.once or drawn_programs.passes_in_loop(kernel):
            return False
        return stage != "vertex" or not re.search(r"\b(?:keep|au|ai|t3|t4)\b", lines)

    kernels, seed = [], 100
    while len(kernels) < 14:
        stage = ("fragment", "vertex")[len(kernels) % 2]
        kernels += [one for one in drawn_programs.drawn(seed, drawn_programs.LOT, False) if fits(one, stage)][:1]
        seed += 1
    name = iter(range(len(kernels)))

    def row(case, stage, one):
        text = one.text(f"drawn_{next(name)}")
        head, rest = text.split(") {\n", 1)
        parts = head.split("(", 1)
        named = lambda a: re.search(r"(\w+) \[\[", a).group(1)  # noqa: E731
        arguments = re.split(r", (?!access)", parts[1])
        arguments = [a for a in arguments if "[[thread" in a or re.search(rf"\b{named(a)}\b", rest)]
        text = f"{parts[0]}({(', ').join(arguments)}) {{\n{rest}"
        buffers = [k for k, of in enumerate(names) if any(re.search(rf"\*{of} \[\[buffer", a) for a in arguments)]
        textures = [f"{at}=i{at}" for at in range(5) if any(re.search(rf"\bt{at} \[\[texture", a) for a in arguments)]
        return Row(case, staged(text, stage), [Turn(stage, re.search(r"void (\w+)", text).group(1), buffers, textures)])

    # A draw here hands no large structure by value to a function out of line (`passes_in_loop`).
    kept = "__attribute__((noinline)) static Mix turned("
    assert drawn_programs.SUPPORT.count(kept) == 1, "the function"
    support = drawn_programs.SUPPORT.replace(kept, "__attribute__((always_inline)) static Mix turned(")
    text = HEAD.format(what="draws of whole small programs") + "\n" + support
    return text, turned("programs-drawn-by-lot", 14, kernels, row)


class Phases:
    """What the drawn programs of several passes share: a barrier ends the pass."""

    def begin(self):
        self.phases = []

    def end(self):
        if self.lines:
            self.phases.append(self.lines)
            self.lines = []

    def stage(self, lot, case, lines):
        """The stage of a pass: fragments, or one of the three by turns."""
        if case == "fragment":
            return "fragment"
        stages = ["vertex"] * 3 + ["fragment", "kernel"] if twice("\n".join(lines)) else ["fragment", "kernel"]
        return lot.choice(stages)


class Written(written_textures.Pair, Phases):
    """`written_textures.Pair`, whose barriers end the pass."""

    def __init__(self, lot, name):
        self.begin()
        super().__init__(lot, name)
        self.end()

    def turn(self, slot, barrier, fence=False):
        if barrier or (fence and not slot.both):
            self.end()
            for one in self.slots:
                one.wrote = one.fenced = one.shown = one.read = False
                one.joined = None
        elif fence:
            # A slot both read and written: `Pair` would put its threadgroup's barrier here at times,
            # which fragments have no use for.
            for k in range(len(slot.listed)):
                self.lines.append(f"{slot.name}{f'[{k}]' if len(slot.listed) > 1 else ''}.fence();")
            slot.fenced = False

    def passes(self, case):
        """The functions' text, and their passes."""
        texts, turns = list(self.functions), []
        for at, lines in enumerate(self.phases + [None]):
            seen = lines is None
            lines = self.tail if seen else lines
            stage = "kernel" if seen else self.stage(self.lot, case, lines)
            name = f"{self.name}_{'seen' if seen else at}"
            access = lambda slot: "read" if seen else "read_write" if slot.both else "write"  # noqa: E731
            used = "\n".join(lines)
            text, turn = self.function(name, access, lines, used)
            texts += [*text[:-1], staged(text[-1], stage)]
            turns.append(Turn(stage, name, *turn))
        return "\n\n".join(texts), turns

    def function(self, name, access, lines, used):
        """`Pair.kernel`, with the arguments the pass uses alone."""
        uses = lambda slot: re.search(rf"\b{slot.name}\b", used)  # noqa: E731
        held = [slot for slot in self.slots if slot.held]
        inside = any(uses(slot) for slot in held)
        head, bound = ["constant uint *in [[buffer(1)]]"], [1]
        if re.search(r"\bout\[", used):
            head, bound = ["device uint *out [[buffer(0)]]", *head], [0, *bound]
        text, at, textures = [], 0, []
        if inside:
            members = "".join(f"    {slot.declared(access(slot))};\n" for slot in held)
            text.append(f"struct {name}_held {{\n{members}}};")
            head.append(f"constant {name}_held &held [[buffer(2)]]")
            bound.append(2)
        for slot in self.slots:
            if slot.held:
                continue
            if uses(slot):
                head.append(f"{slot.declared(access(slot))} [[texture({at})]]")
                textures += [f"{at + k}=w{one.at}" for k, one in enumerate(slot.listed)]
            at += len(slot.listed)
        head.append("uint i [[thread_position_in_grid]]")
        lanes = ["lane = i % 16u", "group = i / 16u"]
        lanes = [f"    uint {one};" for one in lanes if re.search(rf"\b{one.split()[0]}\b", used)]
        body = "\n".join(lanes + ["    " + line for line in lines])
        named = "|".join(slot.name for slot in held)
        if inside:
            body = re.sub(rf"\b({named})\b(?=[\[.,])", r"held.\1", body)
        text.append(f"kernel void {name}({(',' + chr(10) + '    ').join(head)}) {{\n{body}\n}}")
        return text, (bound, textures)


def written():
    rows, lot = [], random.Random(SEED)
    at = 0
    while len(rows) < 12:
        case = ("fragment", "turns")[len(rows) % 2]
        one = Written(lot, f"written_{len(rows)}")
        # One pass asks what the kernels' lot does, and many are long.
        if one.word and 2 <= len(one.phases) <= 7:
            text, turns = one.passes(case)
            held = [f"w{texture.at}" for slot in one.slots if slot.held for texture in slot.listed]
            buffers = [f"buffer\t2+0\t{' '.join(held)}"] if held else []
            rows.append(Row(f"textures-written-by-lot-{WHERE[case]}", text, turns, buffers, one.out))
        at += 1
        assert at < 400
    text = HEAD.format(what="draws and kernels that write, read back and count in textures")
    return text + written_textures.HEAD.split("using namespace metal;\n")[1], rows


# The arrays the counted passes share: the type, its number type and its elements.
ARRAYS = {"u": ("atomic_uint", "uint"), "n": ("atomic_int", "int"), "f": ("atomic_float", "float")}
JOINS = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "and": lambda x, y: x & y,
    "or": lambda x, y: x | y,
    "xor": lambda x, y: x ^ y,
    "min": min,
    "max": max,
}
OWN, SHARED, WORDS = 64, 16, 8
RELAXED = "memory_order_relaxed"


def kept(array, value):
    """What an element of `array` keeps of a value."""
    if array == "f":
        return value
    value &= WRAP
    return value - (1 << 32) if array == "n" and value >> 31 else value


class Counted(Phases):
    """Passes over three arrays of atomics, each of an element a thread and of some that threads share."""

    def __init__(self, lot, name, case):
        self.lot, self.name, self.lines, self.word = lot, name, [], 0
        self.out = [0] * (OWN * WORDS)
        self.held = {one: [0] * (OWN + SHARED) for one in ARRAYS}
        self.begin()
        # What the pass does to each array's shared elements, which threads' own ones it wrote, and the
        # arrays of which it read another thread's or a shared one, by whether it was shared.
        self.now, self.wrote, self.read = {}, set(), set()
        self.stages, self.at = [], "fragment"
        while self.word < WORDS:
            if case != "fragment":
                self.next()
                self.at = lot.choice(["vertex", "vertex", "fragment", "kernel"])
            for _ in range(lot.randrange(2, 6)):
                array = lot.choice(["u", "n"] if self.at == "vertex" else list(ARRAYS))
                lot.choice([self.shared, self.shared, self.own, self.own, self.beside])(array)
        self.next()

    def next(self):
        if self.lines:
            self.stages.append(self.at)
        self.end()
        self.now, self.wrote, self.read = {}, set(), set()

    def number(self, array):
        """The number a thread brings: its text, and its value."""
        a, b = self.lot.randrange(1, 1 << 16), self.lot.randrange(8)
        word = f"mix(i * {a}u + in[{b}])"
        of = lambda i: mix((i * a + GIVEN[b]) & WRAP)  # noqa: E731
        if array == "u":
            return word, of
        if array == "n":
            return f"int({word} >> 12) - 524288", lambda i: (of(i) >> 12) - 524288
        return f"float({word} & 255u)", lambda i: of(i) & 255

    def shared(self, array):
        """Every thread joins its number into one of a few elements, by the pass's one operation there."""
        kinds = ["add", "sub"] if array == "f" else ["and", "or", "min", "max"] if self.at == "vertex" else list(JOINS)
        if (array, True) in self.read:
            self.next()
        kind = self.now.get(array)
        if kind is None or self.lot.random() < 0.3:
            if kind is not None:
                self.next()
            kind = self.lot.choice(kinds)
        self.now[array] = kind
        few, k = self.lot.choice([1, 3, 16]), self.lot.randrange(16)
        text, value = self.number(array)
        ty = ARRAYS[array][1]
        call = f"atomic_fetch_{kind}_explicit(&{array}[{OWN}u + (i + {k}u) % {few}u], {ty}({text}), {RELAXED});"
        self.lines.append(call)
        for i in range(OWN):
            at = OWN + (i + k) % few
            self.held[array][at] = kept(array, JOINS[kind](self.held[array][at], value(i)))

    def own(self, array):
        """A thread's own element, whose earlier number an operation answers."""
        lot, ty = self.lot, ARRAYS[array][1]
        kinds = ["add", "sub", "exchange", "store", "load", "weak"]
        kinds += [] if array == "f" else ["and", "or", "xor", "min", "max"]
        kind = "store" if self.at == "vertex" else lot.choice(kinds)
        if kind != "load" and (array, False) in self.read:
            self.next()
        text, value = self.number(array)
        self.lines += ["{", f"{ty} more = {text};"]
        at = f"&{array}[i]"
        cells, got = self.held[array], []
        if kind == "store":
            self.lines += [f"atomic_store_explicit({at}, more, {RELAXED});", f"{ty} got = more;"]
        elif kind == "load":
            self.lines.append(f"{ty} got = atomic_load_explicit({at}, {RELAXED}) + more;")
        elif kind == "exchange":
            self.lines.append(f"{ty} got = atomic_exchange_explicit({at}, more, {RELAXED});")
        elif kind == "weak":
            # A weak exchange may fail though the numbers are alike, so it is tried a few times.
            self.lines += [f"{ty} got = atomic_load_explicit({at}, {RELAXED});", "bool done = false;"]
            weak = f"atomic_compare_exchange_weak_explicit({at}, &got, more, {RELAXED}, {RELAXED})"
            self.lines.append(f"for (uint k = 0; k < 64u && !done; k++) {{ done = {weak}; }}")
        else:
            self.lines.append(f"{ty} got = atomic_fetch_{kind}_explicit({at}, more, {RELAXED});")
        for i in range(OWN):
            before, more = cells[i], value(i)
            got.append(more if kind == "store" else kept(array, before + more) if kind == "load" else before)
            if kind in ("store", "exchange", "weak"):
                cells[i] = kept(array, more)
            elif kind != "load":
                cells[i] = kept(array, JOINS[kind](before, more))
        self.keep(array, got)
        self.lines.append("}")
        if kind != "load":
            self.wrote.add(array)

    def beside(self, array):
        """Another thread's element, or a shared one, as an earlier pass left it."""
        shared = self.lot.random() < 0.6
        if (array in self.now) if shared else (array in self.wrote):
            self.next()
        k = self.lot.randrange(1, 64)
        at = f"{OWN}u + (i + {k}u) % {SHARED}u" if shared else f"(i + {k}u) % {OWN}u"
        where = lambda i: OWN + (i + k) % SHARED if shared else (i + k) % OWN  # noqa: E731
        self.lines += ["{", f"{ARRAYS[array][1]} got = atomic_load_explicit(&{array}[{at}], {RELAXED});"]
        self.keep(array, [self.held[array][where(i)] for i in range(OWN)])
        self.lines.append("}")
        self.read.add((array, shared))

    def keep(self, array, got):
        if self.word < WORDS:
            text = "uint(got)" if array == "u" else "uint(int(got))"
            self.lines.append(f"out[i * {WORDS}u + {self.word}u] = {text};")
            for i, value in enumerate(got):
                self.out[i * WORDS + self.word] = int(value) & WRAP
        self.word += 1

    def passes(self):
        texts, turns = [], []
        for at, lines in enumerate(self.phases):
            stage, name, used = self.stages[at], f"{self.name}_{at}", "\n".join(lines)
            head, bound = [], []
            for index, (one, text) in enumerate(
                [("out", "device uint *out"), ("in", "constant uint *in")]
                + [(one, f"device {ty} *{one}") for one, (ty, _) in ARRAYS.items()]
            ):
                if re.search(rf"\b{one}\[", used):
                    head.append(f"{text} [[buffer({index})]]")
                    bound.append(index)
            head.append("uint i [[thread_position_in_grid]]")
            body = "\n".join("    " + line for line in lines)
            texts.append(staged(f"kernel void {name}({(',' + chr(10) + '    ').join(head)}) {{\n{body}\n}}", stage))
            turns.append(Turn(stage, name, bound))
        return "\n\n".join(texts), turns


def counted():
    lot, rows = random.Random(SEED), []
    for at in range(12):
        case = ("fragment", "turns")[at % 2]
        one = Counted(lot, f"counted_{at}", case)
        text, turns = one.passes()
        words = [*one.out, *(int(v) & WRAP for array in ARRAYS for v in one.held[array])]
        rows.append(Row(f"buffers-counted-by-lot-{WHERE[case]}", text, turns, words=words))
    text = HEAD.format(what="draws and kernels that count in device memory")
    return text + written_textures.HEAD.split("using namespace metal;\n")[1], rows


FAMILIES = {"sampled": sampled, "graphs": graphs, "programs": programs, "written": written, "counted": counted}
# The deployment target an older program would have each family's functions of, and its language.
OLDER = {
    "sampled": ("macos-metal2.0", "10.13"),
    "graphs": ("macos-metal2.3", "11.0"),
    "programs": ("macos-metal2.4", "12.0"),
    "counted": ("metal3.0", "13.0"),
    "written": ("metal3.1", "14.0"),
}
# The loops a fixture's text holds, each of a bound in the text.
LOOPS = [
    r"\bfor \(uint p = i; p < \d+u; p \+= 64u\) \{",
    r"\bfor \(uint k = 0; k < [1-3] && ",
    r"\bfor \(uint k = 0; k < 64u && !done; k\+\+\) \{",
]


def fixtures():
    out, lines = {}, []
    for family, make in FAMILIES.items():
        head, rows = make()
        text = head + "\n" + "\n\n".join(row.text for row in rows) + "\n"
        if family != "programs":
            loops = sum(len(re.findall(one, text)) for one in LOOPS)
            assert loops == len(re.findall(r"\b(?:for|while|goto|do)\b", re.sub(r"//.*", "", text))), "a loop unbounded"
        out[FIXTURES / f"stage_{family}.metal"] = text
        standard, target = OLDER[family]
        older = [f"// metal-std: {standard}", f"// metal-macos-min: {target}"]
        older.append(f"// metal-source: shader_programs/stage_{family}")
        named = target.removesuffix(".0").replace(".", "_")
        out[FIXTURES.parent / f"old_targets/stage_{family}_{named}.metal"] = "\n".join(older) + "\n"
        lines += [line for row in rows for line in row.lines()]
    out[ROWS] = "\n".join(lines) + "\n"
    return out


def main():
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for path, text in fixtures().items():
            path.write_text(text)
    elif args == ["--check"]:
        stale = [path.name for path, text in fixtures().items() if path.read_text() != text]
        if stale:
            sys.exit(f"not as written: {', '.join(stale)}")
    elif len(args) == 2 and args[0] == "--words" and args[1] in FAMILIES:
        for row in FAMILIES[args[1]]()[1]:
            if row.words:
                print(row.case, row.name, *row.words)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
