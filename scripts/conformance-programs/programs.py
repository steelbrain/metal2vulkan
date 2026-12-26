#!/usr/bin/env python3
"""Write crates/metal2vulkan-conformance/programs.tsv: which authored cases over the committed
shader fixtures the conformance suite runs, and why each other one is left out.

An authored case (`crates/metal2vulkan-validation/corpus/cases/`) states every byte one shader reads.
Those whose shader is a committed fixture (`public_source`) are inputs any Metal implementation can
be given, so the suite's `programs` family (`src/cases/programs.rs`) runs them and compares with its own
recordings of Metal. This list is its case set: one line an authored case, in the order of the
fixtures' names.

Columns, tab-separated:
  case      the conformance case the row belongs to, one a fixture
  fixture   the fixture as `Fixture::name` takes it (`engine/x`, or `./x` for one beside `engine/`)
  shard     the corpus shard the authored case stands in
  entry     the shader function
  id        the authored case's `case_id`, the digest of everything it states
  row       the authored case's name, the row's site in the transcript
  state     `runs` (the answer compares exactly), `runs: bounded` (column by column under the
            specifications' bounds, `src/float_columns.rs`), `draws ...` (a vertex or a fragment
            function, which `src/cases/authored_draws.rs` draws with), or the reason the row is
            left out

After `draws` stand the fixture of the generated stage the row draws with (`stages/...`, by
`fixtures/public/stages/cases.tsv`), `layered` where the row's function names a slice of the target,
and `patch:N`, the control points of a post-tessellation vertex function's patch. The case of such a
row is `draws-NAME`.

All but `state` are derived. `state` is `runs` where the family can run what the row states and it was
taken (`--take`); a reason a person wrote (one that does not start with `later: `) is kept.

Usage:
  programs.py            rewrite the list
  programs.py --take P   also take every row that can run and whose fixture matches the glob P
  programs.py --check    fail where the list is not what a plain run writes
"""

import fnmatch
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CASES = ROOT / "crates/metal2vulkan-validation/corpus/cases"
FIXTURES = "crates/metal2vulkan-validation/fixtures/public/"
LIST = ROOT / "crates/metal2vulkan-conformance/programs.tsv"

# The fields that state nothing a run reads.
SILENT = {
    "air_sha256", "case_id", "name", "authored_by", "public_source", "rationale",
    "execution_safety", "creation_bound", "fuel", "no_effect",
}
# The fields the family runs, whatever they hold.
RUN = {
    "entry", "stage", "dispatch", "buffers", "samplers", "function_constants",
    "threadgroup_memory", "kernel_stage_inputs", "argument_buffer_samplers", "texture_arrays",
    "imageblock", "render_targets", "visible_function_tables", "visible_function_references",
}
# The fields a draw runs, whatever they hold; `render_pass_rate_map` too.
DRAWS = {
    "entry", "stage", "draw", "buffers", "textures", "texture_arrays", "samplers",
    "function_constants", "argument_buffer_buffers", "argument_buffer_textures",
    "argument_buffer_samplers", "render_targets", "depth_stencil", "raster_sample_count",
    "vertex_inputs", "vertex_observation", "tessellation", "varying_values",
    "render_pass_rate_map", "output", "compare",
}
LATER = {
    "command_buffers": "draws a kernel encodes",
    "device_buffer_arrays": "an array of buffers",
    "render_pass_rate_map": "a rasterization rate map",
}


# What a program can ask Metal for and the runtime refuses, by the field that states it: no row runs.
REFUSED = {
    "argument_buffer_intersection_function_tables": "ray tracing",
    "pipeline_states": "a pipeline state an argument buffer names",
}


def refused(case):
    """What the runtime refuses of `case`, or None."""
    for field, what in REFUSED.items():
        if case.get(field):
            return what
    for commands in case.get("command_buffers", []):
        draws = commands["descriptor"].get("draws", {})
        if commands["descriptor"]["kind"] == "compute":
            return "compute commands a kernel encodes"
        if draws.get("mesh_threadgroups") or draws.get("mesh_threads"):
            return "mesh draws a kernel encodes"
    return None


def fixture_of(source):
    name = source[len(FIXTURES):].removesuffix(".ll")
    return name if "/" in name else f"./{name}"


def runs(state):
    """Whether a row of `state` runs."""
    return state in ("runs", "runs: bounded") or state.split(" ")[0] == "draws"


def generated():
    """The generated stage each case draws with, by the case's id."""
    path = ROOT / FIXTURES / "stages/cases.tsv"
    lines = [line.split("\t") for line in path.read_text().splitlines() if line[:1] != "#"]
    return {case_id: f"stages/{stage}" for case_id, stage, _ in lines}


def said(text, entry):
    """What the AIR `text` says of the function `entry`: its metadata node and all under it."""
    nodes = dict(re.findall(r"^!(\d+) = (.*)$", text, re.M))
    root = [name for name, node in nodes.items() if re.match(rf"!{{ptr @{re.escape(entry)},", node)]
    seen, work = set(), root
    while work:
        name = work.pop()
        if name not in seen:
            seen.add(name)
            work += re.findall(r"!(\d+)", nodes[name])
    return "\n".join(nodes[name] for name in seen)


def drawn(case, stages):
    """The state of a row that draws, or None."""
    if case["stage"] not in ("vertex", "fragment"):
        return None
    left = [f for f, v in case.items() if f not in SILENT | DRAWS and v not in (None, [], {})]
    kinds = ("render_target", "depth", "stencil", "buffer")
    fixture = ROOT / FIXTURES / fixture_of(case["public_source"])
    text = fixture.with_name(fixture.name + ".air.ll")
    if left or case["output"]["kind"] not in kinds or not text.exists():
        return None
    held = said(fixture.with_name(fixture.name + ".ll").read_text(), case["entry"])
    words = ["draws"]
    if case["case_id"] in stages:
        words.append(stages[case["case_id"]])
    if '"air.render_target_array_index"' in held:
        words.append("layered")
    if case.get("tessellation"):
        points = re.search(r'"air\.patch_control_point", i32 (\d+)', held)
        words.append(f"patch:{points[1]}")
    return " ".join(words)


def later(case):
    """Why the family cannot run `case` yet, or None."""
    if case["stage"] != "kernel":
        return f"{'an' if case['stage'] == 'object' else 'a'} {case['stage']} function"
    for field, value in sorted(case.items()):
        if field in SILENT | RUN or value in (None, [], {}):
            continue
        if field in LATER:
            return LATER[field]
    held = case.get("argument_buffer_textures", [])
    if any(texture.get("sample_count", 1) != 1 for texture in held):
        return "a multisample texture of an argument buffer"
    if case["output"]["kind"] not in ("buffer", "texture", "argument_buffer_texture", "render_target"):
        return f"an output of {case['output']['kind'].replace('_', ' ')}"
    fixture = ROOT / FIXTURES / fixture_of(case["public_source"])
    if not fixture.with_name(fixture.name + ".air.ll").exists():
        return "a fixture without the text Metal's assembler reads"
    return None


def undefined(case):
    """Why Metal has no answer for `case`, or None.

    MSL defines an access outside a texture or a texture buffer (4.1, 2.9.1 and 6.12); it defines none
    outside a buffer, a threadgroup allocation, an array of handles or a thread's array.
    """
    bounds = case.get("out_of_bounds")
    if bounds and (
        bounds.get("reads")
        or any(t["form"] not in ("texture", "texel_buffer") for t in bounds["targets"])
    ):
        return "no-oracle: an access outside a buffer or an array, which Metal leaves undefined"
    return None


def authored():
    for shard in sorted(CASES.glob("shard_*.jsonl")):
        with shard.open() as lines:
            for line in lines:
                if '"public_source":' in line:
                    yield int(shard.stem[-3:]), json.loads(line)


def listed():
    rows = {}
    if LIST.exists():
        for line in LIST.read_text().splitlines():
            if not line.startswith("#"):
                *_, case_id, _, state = line.split("\t")
                rows[case_id] = state
    return rows


def main():
    arguments = sys.argv[1:]
    take = arguments[1] if arguments[:1] == ["--take"] else None
    if arguments not in ([], ["--check"]) and (take is None or len(arguments) != 2):
        sys.exit(__doc__)
    before = listed()
    cases = list(authored())
    names = {fixture_of(case["public_source"]) for _, case in cases}
    stages = generated()
    out = []
    for shard, case in cases:
        fixture = fixture_of(case["public_source"])
        directory, stem = fixture.rsplit("/", 1)
        beside = directory == "." and f"engine/{stem}" in names
        named = f"{stem.replace('_', '-')}{'-beside' if beside else ''}"
        state = before.get(case["case_id"], "later: not recorded")
        reason = undefined(case)
        cannot = later(case)
        if reason:
            state = reason
        elif refused(case):
            state = f"refused: {refused(case)}"
        elif draws := drawn(case, stages):
            if runs(state) or (take and fnmatch.fnmatch(fixture, take)):
                state = draws
            elif state.startswith("later: "):
                state = "later: a draw not recorded"
        elif cannot:
            state = f"later: {cannot}"
        elif state.startswith("later: "):
            state = "later: not recorded"
            if take and fnmatch.fnmatch(fixture, take):
                state = "runs"
        named = f"{'draws' if case['stage'] in ('vertex', 'fragment') else 'program'}-{named}"
        out.append((named, fixture, str(shard), case["entry"], case["case_id"], case["name"], state))
    out.sort(key=lambda row: (row[1], row[0], row[5]))
    head = "# case\tfixture\tshard\tentry\tid\trow\tstate (scripts/conformance-programs/programs.py)\n"
    text = head + "".join("\t".join(row) + "\n" for row in out)
    if arguments == ["--check"]:
        if not LIST.exists() or LIST.read_text() != text:
            sys.exit(f"{LIST.relative_to(ROOT)} is stale: run scripts/conformance-programs/programs.py")
        return
    LIST.write_text(text)
    count = Counter(row[6] for row in out)
    fixtures = {row[1] for row in out if runs(row[6])}
    run = sum(rows for state, rows in count.items() if runs(state))
    print(f"{len(out)} rows on {len(names)} fixtures; {run} run, on {len(fixtures)}")
    count = Counter(state.split(" ")[0] if runs(state) else state for *_, state in out)
    for state, rows in count.most_common():
        print(f"{rows:5}  {state}")


if __name__ == "__main__":
    main()
