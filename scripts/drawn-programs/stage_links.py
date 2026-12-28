#!/usr/bin/env python3
"""Draw pairs of a vertex and a fragment function joined by a drawn stage input, with the texels a model
gives for each colour target.

A vertex function writes one to eleven members of any number type and width, whole, a lane at a time or in
a loop, with a position, and now and then clip distances and a point size. The fragment function takes them
through the same structure, or through one of its own: fewer members, another order, linked by name or by
`user` attributes, some as interpolants it pulls at the centre, the centroid, an offset or a sample. It
adds what it reads, beside its place, its face, its primitive, its sample, its coverage or a target's own
colour, into four sums, by branches and by loops of at most three turns, and writes them in a drawn order
of lanes to one to four targets of any type, of which it may leave a pixel by `discard_fragment` or by the
mask it returns.

What holds in every pair: a member has the same whole number at each vertex, so any interpolation gives it
back, and a sum stays below 2,048.

The conformance cases `stages-linked-by-lot` run the fixtures `shader_programs/stage_links*` by the rows
this script writes into `fixture-draws.jsonl`.

Usage:
  stage_links.py SEED COUNT [--rows|--texels]   print a module of COUNT pairs, their rows, or the texels of
                                                each target
  stage_links.py --fixtures                     rewrite the committed fixtures and rows
  stage_links.py --check                        fail where one is not so written
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walked_structures import FIXTURES, ROOT  # noqa: E402

ROWS = ROOT / "crates/metal2vulkan-conformance/fixture-draws.jsonl"
SEED, COUNT, SIDE = 1, 24, 4
FLOATS, WHOLE = ("float", "half"), ("int", "uint", "short", "ushort")
LANES = "xyzw"
MODES = [f"{at}_{by}" for at in ("center", "centroid", "sample") for by in ("perspective", "no_perspective")]
PULLS = ["interpolate_at_center()", "interpolate_at_centroid()", "interpolate_at_offset(float2(0.25f, 0.5f))"]
PULLS.append("interpolate_at_sample(0)")
NAME = "stage_links"
CASES = {"stages-linked-by-lot": NAME, "stages-linked-by-lot-without-optimization": f"{NAME}_o0"}


def wide(ty, lanes):
    return ty + (str(lanes) if lanes > 1 else "")


class Member:
    """A member the stages hand over: its name, type and lanes, and where its numbers lie in the buffer."""

    def __init__(self, lot, name, first):
        self.name, self.first = name, first
        self.ty = lot.choice(FLOATS if lot.random() < 0.6 else WHOLE)
        self.lanes = lot.randrange(1, 5)
        self.flat = self.ty in WHOLE or lot.random() < 0.2
        self.mode = lot.choice(MODES) if not self.flat and lot.random() < 0.5 else None
        self.pulled = False

    def said(self):
        return "[[flat]]" if self.flat else f"[[{self.mode}]]" if self.mode else ""

    def interpolant(self):
        by = "no_perspective" if self.mode and "no_" in self.mode else "perspective"
        return f"interpolant<{wide(self.ty, self.lanes)}, interpolation::{by}>"


class Pair:
    """A drawn pair: its text, its row and the model of its targets."""

    def __init__(self, lot, at):
        self.lot, self.at, self.numbers = lot, at, []
        self.apart = lot.random() < 0.6
        self.user = self.apart and lot.random() < 0.6
        self.members = []
        for k in range(lot.randrange(1, 12)):
            member = Member(lot, f"m{k}", len(self.numbers))
            self.numbers += [lot.randrange(0, 13) for _ in range(member.lanes)]
            self.members.append(member)
        self.clips = lot.choice([0, 0, 0, 1, 2, 5])
        # Only a structure with one clip distance is a stage input too.
        self.apart = self.apart or self.clips > 1
        self.point = lot.random() < 0.1
        self.text = [self.sent(), *self.taken(), self.vertex(), self.fragment()]

    def linked(self, member):
        return f" [[user(u_{member.name})]]" if self.user else ""

    def sent(self):
        lines = ["float4 pos [[position]];"]
        for member in self.members:
            said = "" if self.apart else f" {member.said()}".rstrip()
            lines.append(f"{wide(member.ty, member.lanes)} {member.name}{self.linked(member)}{said};")
        if self.clips:
            lines.append("float clip [[clip_distance]]" + (f" [{self.clips}];" if self.clips > 1 else ";"))
        if self.point:
            lines.append("float size [[point_size]];")
        return self.structure(f"Sent{self.at}", lines)

    def structure(self, name, lines):
        self.lot.shuffle(lines)
        return f"struct {name} {{\n" + "\n".join(f"    {line}" for line in lines) + "\n};"

    def taken(self):
        """The fragment function's own structure, where it has one."""
        self.read, self.placed, self.input = self.members, True, f"Sent{self.at}"
        if not self.apart:
            return []
        self.read, self.placed, lines = [], self.lot.random() < 0.7, []
        for member in self.members:
            if self.lot.random() < 0.25:
                continue
            member.pulled = not member.flat and self.lot.random() < 0.35
            ty = member.interpolant() if member.pulled else wide(member.ty, member.lanes)
            said = "" if member.pulled else f" {member.said()}".rstrip()
            lines.append(f"{ty} {member.name}{self.linked(member)}{said};")
            self.read.append(member)
        if self.placed:
            lines.append("float4 pos [[position]];")
        self.input = f"Taken{self.at}" if lines else None
        return [self.structure(self.input, lines)] if lines else []

    def vertex(self):
        lot, name = self.lot, f"Sent{self.at}"
        lines = [f"{name} o;", "o.pos = float4(float(i & 1) * 4.0f - 1.0f, float(i >> 1) * 4.0f - 1.0f, 0.5f, 1.0f);"]
        for member in self.members:
            ty, lanes, way = member.ty, member.lanes, lot.random()
            given = [f"in[{member.first + c}]" for c in range(lanes)]
            whole = wide(ty, lanes)
            if lanes > 1 and way < 0.25:
                lines.append(f"for (uint c = 0; c < {lanes}; c++) o.{member.name}[c] = {ty}(in[{member.first} + c]);")
            elif lanes > 1 and way < 0.5:
                lines.append(f"o.{member.name} = {whole}({', '.join(f'{ty}({one})' for one in given)});")
            elif lanes > 1 and way < 0.7:
                lines += [f"o.{member.name}.{LANES[c]} = {ty}({given[c]});" for c in lot.sample(range(lanes), lanes)]
            else:
                lines.append(f"o.{member.name} = {whole}({wide('uint', lanes)}({', '.join(given)}));")
        if self.clips > 1:
            lines.append(f"for (uint c = 0; c < {self.clips}; c++) o.clip[c] = 1.0f + float(c);")
        elif self.clips:
            lines.append("o.clip = 1.0f;")
        if self.point:
            lines.append("o.size = 1.0f;")
        head = f"vertex {name} sends_{self.at}(constant uint *in [[buffer(0)]], uint i [[vertex_id]]) {{"
        return "\n".join([head, *(f"    {line}" for line in [*lines, "return o;"]), "}"])

    def terms(self):
        """What the fragment function may add: each a text and its number at a pixel."""
        lot, terms = self.lot, []
        for member in self.read:
            for lane in range(member.lanes):
                text = f"in.{member.name}"
                if member.pulled:
                    text += f".{lot.choice(PULLS)}"
                if member.lanes == 4 and lot.random() < 0.2:
                    text += f"[(by[0] + {lane}) & 3]"
                elif member.lanes > 1:
                    text += f".{LANES[lane]}" if lot.random() < 0.8 else f"[by[0] + {lane}]"
                text = f"int(rint({text}))" if member.ty in FLOATS else f"int({text})"
                terms.append((text, lambda x, y, held=self.numbers[member.first + lane]: held))
        if self.placed and self.input:
            terms += [("int(in.pos.x)", lambda x, y: x), ("int(in.pos.y)", lambda x, y: y)]
        for chance, argument, text, held in [
            (0.2, "bool front [[front_facing]]", "int(front)", 0),
            (0.15, "uint primitive [[primitive_id]]", "int(primitive)", 0),
            (0.1, "uint sample [[sample_id]]", "int(sample)", 0),
            (0.1, "uint covered [[sample_mask]]", "int(covered)", 1),
        ]:
            if lot.random() < chance:
                self.arguments.append(argument)
                terms.append((text, lambda x, y, held=held: held))
        return terms

    def targets(self, terms):
        """The colour targets, one of which the function may read."""
        lot = self.lot
        self.places = sorted(lot.sample(range(8), lot.choice([1, 1, 2, 3, 4])))
        self.types = [lot.choice([*FLOATS, *WHOLE]) for _ in self.places]
        self.clears = [[lot.randrange(0, 9) for _ in range(4)] for _ in self.places]
        if lot.random() < 0.25:
            at = lot.randrange(len(self.places))
            self.arguments.append(f"{self.types[at]}4 was [[color({self.places[at]})]]")
            for lane in range(4):
                terms.append((f"int(was.{LANES[lane]})", lambda x, y, held=self.clears[at][lane]: held))

    def fragment(self):
        lot = self.lot
        self.arguments = [f"{self.input} in [[stage_in]]"] if self.input else []
        self.arguments.append("constant int *by [[buffer(3)]]")
        terms = self.terms()
        self.targets(terms)
        terms = terms or [("int(by[1])", lambda x, y: 5)]
        lines, self.steps = ["int4 s = int4(by[0]);"], []
        for _ in range(lot.randrange(3, 14)):
            (text, held), (other, also) = lot.choice(terms), lot.choice(terms)
            lane, times, way = lot.randrange(4), lot.randrange(1, 4), lot.random()
            if way < 0.6:
                lines.append(f"s.{LANES[lane]} += {times} * {text};")
                self.steps.append(lambda s, x, y, a=(lane, times, held): self.adds(s, a[0], a[1] * a[2](x, y)))
            elif way < 0.8:
                past = lot.randrange(0, 9)
                lines.append(f"if ({other} > {past}) s.{LANES[lane]} += {times} * {text};")
                self.steps.append(
                    lambda s, x, y, a=(lane, times, held, also, past): self.adds(
                        s, a[0], a[1] * a[2](x, y) * (a[3](x, y) > a[4])
                    )
                )
            elif way < 0.95:
                lines.append(f"for (int l = 0; l < ({other} & 3); l++) s.{LANES[lane]} += {text} + l;")
                self.steps.append(
                    lambda s, x, y, a=(lane, held, also): self.adds(
                        s, a[0], sum(a[1](x, y) + turn for turn in range(a[2](x, y) & 3))
                    )
                )
            else:
                lines.append("s = s.yzwx;")
                self.steps.append(lambda s, x, y: s.append(s.pop(0)))
        self.left = lot.randrange(4) if self.placed and self.input and lot.random() < 0.3 else None
        if self.left is not None:
            lines.append(f"if (((int(in.pos.x) ^ int(in.pos.y)) & 3) == {self.left}) discard_fragment();")
        self.masked = lot.random() < 0.12
        outputs = [f"{ty}4 c{k} [[color({at})]];" for k, (at, ty) in enumerate(zip(self.places, self.types))]
        if self.masked:
            outputs.append("uint mask [[sample_mask]];")
        self.turned = [lot.randrange(4) for _ in self.places]
        lines.append(f"Told{self.at} o;")
        for k, (ty, by) in enumerate(zip(self.types, self.turned)):
            lines.append(f"o.c{k} = {ty}4(s.{''.join(LANES[(lane + by) & 3] for lane in range(4))});")
        if self.masked:
            lines.append("o.mask = uint(s.x) & 1;")
        head = f"fragment Told{self.at} tells_{self.at}({(',' + chr(10) + '    ').join(self.arguments)}) {{"
        body = [head, *(f"    {line}" for line in [*lines, "return o;"]), "}"]
        return self.structure(f"Told{self.at}", outputs) + "\n" + "\n".join(body)

    @staticmethod
    def adds(s, lane, number):
        s[lane] += number

    def texels(self):
        """Each target's texels, row by row."""
        told = [[] for _ in self.places]
        for y in range(SIDE):
            for x in range(SIDE):
                s = [0, 0, 0, 0]
                for step in self.steps:
                    step(s, x, y)
                assert max(s) < 2048, "a half holds each sum"
                left = (x ^ y) & 3 == self.left or (self.masked and not s[0] & 1)
                for texels, clear, by in zip(told, self.clears, self.turned):
                    texels.append(clear if left else [s[(lane + by) & 3] for lane in range(4)])
        return told

    def format(self, ty):
        return "rgba32_" + ("float" if ty in FLOATS else "uint" if ty[0] == "u" else "sint")

    def row(self, case, fixture):
        targets = [
            {"index": at, "format": self.format(ty), "clear": clear}
            for at, ty, clear in zip(self.places, self.types, self.clears)
        ]
        draw = {
            "vertex": {"entry": f"sends_{self.at}", "buffers": [{"binding": 0, "u32": self.numbers}]},
            "fragment": {"entry": f"tells_{self.at}", "buffers": [{"binding": 3, "u32": [0, 5]}]},
            "vertex_count": 3,
        }
        row = {"case": case, "fixture": f"shader_programs/{fixture}", "row": f"pair {self.at}", "size": [SIDE, SIDE]}
        return {**row, "render_targets": targets, "draws": [draw]}


def pairs(seed, count):
    lot = random.Random(seed)
    return [Pair(lot, at) for at in range(count)]


HEAD = """// metal-std: metal4.0
//
// Owned fixture: vertex and fragment functions joined by stage inputs drawn by lot, by
// scripts/drawn-programs/stage_links.py. A member has the same whole number at each vertex. Written for this
// repository; no third-party source.
#include <metal_stdlib>
using namespace metal;
"""


def module(seed, count):
    return HEAD + "\n" + "\n\n".join(text for pair in pairs(seed, count) for text in pair.text) + "\n"


def rows(seed, count, case, fixture):
    return [pair.row(case, fixture) for pair in pairs(seed, count)]


def texels(seed, count):
    return [
        [f"pair {pair.at}", list(zip(map(pair.format, pair.types), pair.texels()))] for pair in pairs(seed, count)
    ]


def written(script):
    """What each file `script` writes holds: a module of its functions, and its rows among the others."""
    source = f"// metal-source: shader_programs/{script.NAME}"
    unoptimized = ["// metal-std: metal4.0", "// metal-optimize: off", source, ""]
    held = ROWS.read_text().splitlines()
    first = next((at for at, line in enumerate(held) if json.loads(line).get("case") in script.CASES), len(held))
    kept = [line for line in held if json.loads(line).get("case") not in script.CASES]
    rows = [row for case, fixture in script.CASES.items() for row in script.rows(SEED, script.COUNT, case, fixture)]
    kept[first:first] = [json.dumps(row, separators=(",", ":")) for row in rows]
    return {
        FIXTURES / f"{script.NAME}.metal": script.module(SEED, script.COUNT),
        FIXTURES / f"{script.NAME}_o0.metal": "\n".join(unoptimized),
        ROWS: "\n".join(kept) + "\n",
    }


def main(script, usage):
    args = sys.argv[1:]
    if args == ["--fixtures"]:
        for path, text in written(script).items():
            path.write_text(text)
    elif args == ["--check"]:
        stale = [path.name for path, text in written(script).items() if path.read_text() != text]
        if stale:
            sys.exit(f"not as written: {', '.join(stale)}")
    elif len(args) >= 2:
        seed, count = int(args[0]), int(args[1])
        if "--rows" in args:
            case, fixture = next(iter(script.CASES.items()))
            print("\n".join(map(json.dumps, script.rows(seed, count, case, fixture))))
        elif "--texels" in args:
            print("\n".join(map(json.dumps, script.texels(seed, count))))
        else:
            print(script.module(seed, count), end="")
    else:
        sys.exit(usage)


if __name__ == "__main__":
    main(sys.modules[__name__], __doc__)
