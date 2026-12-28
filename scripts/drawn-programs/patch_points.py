#!/usr/bin/env python3
"""Draw post-tessellation vertex functions over drawn control points and patch attributes, with the texels
a model gives.

A patch of 1 to 32 control points holds one to five attributes a point and up to three of its own. Each
attribute is fetched from a vertex format of any width and of fewer, as many or more lanes than the type
that reads it. The function reads points at fixed places, at places the run works out and in a loop over
all of them, whole or a lane at a time, beside its patch, its instance and the number of its points, adds
what it reads into four sums, and hands them to a fragment function as whole numbers, floats and halves.

What holds in every function: the numbers are whole and below 11, a sum stays below 2,048, and every point
is one of the patch's. A lane the format lacks is 0, or 1 where it is the fourth.

The conformance cases `patch-points-drawn-by-lot` run the fixtures `shader_programs/patch_points*` by the
rows this script writes into `fixture-draws.jsonl`.

Usage:
  patch_points.py SEED COUNT [--rows|--texels]  print a module of COUNT functions, their rows, or the four
                                                sums of each
  patch_points.py --fixtures                    rewrite the committed fixtures and rows
  patch_points.py --check                       fail where one is not so written
"""

import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_links  # noqa: E402
from stage_links import FLOATS, LANES, wide  # noqa: E402

COUNT = 24
NAME = "patch_points"
CASES = {"patch-points-drawn-by-lot": NAME, "patch-points-drawn-by-lot-without-optimization": f"{NAME}_o0"}
# What each type of a function may be fetched from: a format's name, its letter to `struct` and its bytes.
FORMATS = {
    "float": [("float", "f", 4), ("half", "e", 2)],
    "half": [("float", "f", 4), ("half", "e", 2)],
    "uint": [("uint", "I", 4), ("ushort", "H", 2), ("uchar", "B", 1)],
    "int": [("int", "i", 4), ("short", "h", 2), ("char", "b", 1)],
    "ushort": [("ushort", "H", 2), ("uchar", "B", 1)],
    "short": [("short", "h", 2), ("char", "b", 1)],
}
CLEAR = [1, 2, 3, 4]


class Attribute:
    """An attribute: the function's type and lanes, and the format, its lanes and its place in a point."""

    def __init__(self, lot, index, offset):
        self.index, self.offset = index, offset
        self.ty, self.lanes = lot.choice(list(FORMATS)), lot.randrange(1, 5)
        self.format, self.letter, self.bytes = lot.choice(FORMATS[self.ty])
        self.held = self.lanes if lot.random() < 0.75 else lot.randrange(1, 5)
        # The formats of one lane and of three lanes of fewer than 32 bits are seldom a program's.
        if self.bytes < 4 and self.held in (1, 3) and lot.random() < 0.8:
            self.held += 1

    def descriptor(self, buffer):
        return {"index": self.index, "format": wide(self.format, self.held), "buffer": buffer, "offset": self.offset}

    def fetched(self, numbers):
        whole = [*numbers, *[0, 0, 0, 1][len(numbers) :]]
        return whole[: self.lanes]

    def member(self):
        return f"{wide(self.ty, self.lanes)} a{self.index} [[attribute({self.index})]];"


class Elements:
    """Attributes in one buffer: their stride, their bytes and what each element's fetches give."""

    def __init__(self, lot, first, count, elements):
        self.attributes, offset = [], 0
        for k in range(count):
            attribute = Attribute(lot, first + k, offset)
            self.attributes.append(attribute)
            offset = (offset + attribute.bytes * attribute.held + 3) // 4 * 4 + 4 * lot.randrange(2)
        self.stride, held, self.fetched = offset, bytearray(offset * elements), []
        for element in range(elements):
            fetched = {}
            for one in self.attributes:
                numbers = [lot.randrange(0, 11) for _ in range(one.held)]
                struct.pack_into(f"<{one.held}{one.letter}", held, element * offset + one.offset, *numbers)
                fetched[one.index] = one.fetched(numbers)
            self.fetched.append(fetched)
        self.bytes = list(held)


def whole(ty, text):
    return f"int(rint({text}))" if ty in FLOATS else f"int({text})"


class Function:
    """A drawn function: its text, its row and its four sums."""

    def __init__(self, lot, at):
        self.lot, self.at = lot, at
        self.points, self.quad = lot.choice([1, 3, 3, 4, 4, 9, 16, 32]), lot.random() < 0.5
        self.each = Elements(lot, 0, lot.randrange(1, 6), self.points)
        self.patch = Elements(lot, 8, lot.randrange(0, 4), 1)
        self.factor = lot.choice([1, 1, 2, 3])
        self.sums, self.lines = [0] * 4, ["int4 s = int4(by[0]);"]
        terms = self.terms()
        for _ in range(lot.randrange(3, 14)):
            self.step(terms)
        assert max(self.sums) < 2048, "a half holds each sum"

    def lane(self, attribute, lane):
        if attribute.lanes == 1:
            return ""
        return f".{LANES[lane]}" if self.lot.random() < 0.8 else f"[by[0] + {lane}]"

    def terms(self):
        lot, terms = self.lot, [("int(patch)", 0), ("int(in.points.size())", self.points), ("int(instance)", 0)]
        for one in self.each.attributes:
            for lane in [*range(one.lanes)] * 2:
                point = lot.randrange(self.points)
                place = lot.choice(
                    [f"{point}", f"by[0] + {point}", f"(by[1] * {point + self.points}) % {self.points}"]
                    + [f"patch + {point}"]
                )
                text = f"in.points[{place}].a{one.index}{self.lane(one, lane)}"
                terms.append((whole(one.ty, text), self.each.fetched[point][one.index][lane]))
        for one in self.patch.attributes:
            for lane in range(one.lanes):
                text = f"in.a{one.index}{self.lane(one, lane)}"
                terms.append((whole(one.ty, text), self.patch.fetched[0][one.index][lane]))
        return terms

    def step(self, terms):
        lot = self.lot
        (text, held), (other, also) = lot.choice(terms), lot.choice(terms)
        into, times, way = lot.randrange(4), lot.randrange(1, 4), lot.random()
        one, point = lot.choice(self.each.attributes), lot.randrange(self.points)
        lane, sum_ = lot.randrange(one.lanes), f"s.{LANES[into]} +="
        dot = f".{LANES[lane]}" if one.lanes > 1 else ""
        fetched = [element[one.index][lane] for element in self.each.fetched]
        if way < 0.55:
            self.lines.append(f"{sum_} {times} * {text};")
            self.sums[into] += times * held
        elif way < 0.7:
            past = lot.randrange(0, 9)
            self.lines.append(f"if ({other} > {past}) {sum_} {times} * {text};")
            self.sums[into] += times * held * (also > past)
        elif way < 0.9:
            read = whole(one.ty, f"in.points[k].a{one.index}{dot}")
            self.lines.append(f"for (uint k = 0; k < min(uint(in.points.size()), 32u); k++) {sum_} {read};")
            self.sums[into] += sum(fetched)
        else:
            read = whole(one.ty, f"held.a{one.index}{dot}")
            self.lines.append(f"{{ Point{self.at} held = in.points[by[0] + {point}]; {sum_} {read}; }}")
            self.sums[into] += fetched[point]

    def text(self):
        lot, at = self.lot, self.at
        points = [one.member() for one in self.each.attributes]
        patch = [f"patch_control_point<Point{at}> points;", *(one.member() for one in self.patch.attributes)]
        lot.shuffle(patch)
        ty, count = ("quad", 2) if self.quad else ("triangle", 3)
        corners = ["uv.x * float2(-1, -1)", "uv.y * float2(3, -1)", "uv.z * float2(-1, 3)"]
        place = "float2(uv) * 2.0f - 1.0f" if self.quad else " + ".join(corners)
        small = [lot.choice(["uint", "ushort"]) for _ in range(2)]
        arguments = [f"Patch{at} in [[stage_in]]", f"float{count} uv [[position_in_patch]]"]
        arguments += [f"{small[0]} patch [[patch_id]]", f"{small[1]} instance [[instance_id]]"]
        arguments.append("constant int *by [[buffer(5)]]")
        taken = f"({(',' + chr(10) + '    ').join(arguments)})"
        lines = [*self.lines, f"Sent{at} o;", f"o.pos = float4({place}, 0.5f, 1.0f);", "o.a = s;"]
        lines += ["o.b = float4(s.wzyx);", "o.c = half2(s.xy);", "return o;"]
        sent = ["float4 pos [[position]];", "int4 a [[flat]];", "float4 b;", "half2 c [[center_no_perspective]];"]
        return "\n\n".join(
            [
                self.block(f"struct Point{at}", points) + ";",
                self.block(f"struct Patch{at}", patch) + ";",
                self.block(f"struct Sent{at}", sent) + ";",
                self.block(f"[[patch({ty}, {self.points})]] vertex Sent{at} sends_{at}{taken}", lines),
                self.block(
                    f"fragment Told tells_{at}(Sent{at} in [[stage_in]])",
                    ["return {in.a, float4(rint(in.b.xyz), rint(float(in.c.x)))};"],
                ),
            ]
        )

    @staticmethod
    def block(head, lines):
        return f"{head} {{\n" + "\n".join(f"    {line}" for line in lines) + "\n}"

    def texels(self):
        x, y, z, w = self.sums
        return [[x, y, z, w], [w, z, y, x]]

    def row(self, case, fixture):
        layouts = [{"buffer": 0, "stride": self.each.stride, "step": "per_patch_control_point"}]
        buffers = [{"binding": 0, "u8": self.each.bytes}]
        if self.patch.attributes:
            layouts.append({"buffer": 1, "stride": self.patch.stride, "step": "per_patch"})
            buffers.append({"binding": 1, "u8": self.patch.bytes})
        attributes = [one.descriptor(0) for one in self.each.attributes]
        attributes += [one.descriptor(1) for one in self.patch.attributes]
        patches = {
            "control_points": self.points,
            "count": 1,
            "factors": {"f16": [self.factor] * (6 if self.quad else 4)},
            "partition": "integer",
            "winding": "clockwise",
            "instances": 1,
        }
        draw = {
            "vertex": {"entry": f"sends_{self.at}", "buffers": [*buffers, {"binding": 5, "u32": [0, 1]}]},
            "fragment": {"entry": f"tells_{self.at}"},
            "vertex_descriptor": {"attributes": attributes, "layouts": layouts},
            "patches": patches,
        }
        formats = enumerate(["rgba32_sint", "rgba32_float"])
        return {
            "case": case,
            "fixture": f"shader_programs/{fixture}",
            "row": f"patch {self.at}",
            "size": [4, 4],
            "render_targets": [{"index": at, "format": held, "clear": CLEAR} for at, held in formats],
            "draws": [draw],
        }


HEAD = """// metal-std: metal4.0
//
// Owned fixture: post-tessellation vertex functions over control points and patch attributes drawn by lot, by
// scripts/drawn-programs/patch_points.py. Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

struct Told {
    int4 a [[color(0)]];
    float4 b [[color(1)]];
};
"""


def functions(seed, count):
    lot = random.Random(seed)
    return [Function(lot, at) for at in range(count)]


def module(seed, count):
    return HEAD + "\n" + "\n\n".join(one.text() for one in functions(seed, count)) + "\n"


def rows(seed, count, case, fixture):
    return [one.row(case, fixture) for one in functions(seed, count)]


def texels(seed, count):
    return [[f"patch {one.at}", one.texels()] for one in functions(seed, count)]


if __name__ == "__main__":
    stage_links.main(sys.modules[__name__], __doc__)
