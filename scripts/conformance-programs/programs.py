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
  state     `runs`, or the reason the row is left out

All but `state` are derived. `state` is `runs` where the family can run what the row states and it was
taken (`--take`); a reason a person wrote (one that does not start with `later: `) is kept.

Usage:
  programs.py            rewrite the list
  programs.py --take P   also take every row that can run and whose fixture matches the glob P
  programs.py --check    fail where the list is not what a plain run writes
"""

import fnmatch
import json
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
    "threadgroup_memory", "kernel_stage_inputs", "argument_buffer_samplers",
}
LATER = {
    "acceleration_structures": "ray tracing",
    "intersection_function_tables": "ray tracing",
    "argument_buffer_intersection_function_tables": "ray tracing",
    "command_buffers": "commands a kernel encodes",
    "pipeline_states": "commands a kernel encodes",
    "imageblock": "an imageblock of a kernel",
    "texture_arrays": "an array of textures",
    "visible_function_tables": "a visible function table",
    "visible_function_references": "linked functions",
    "device_buffer_arrays": "an array of buffers",
    "render_pass_rate_map": "a rasterization rate map",
}


def fixture_of(source):
    name = source[len(FIXTURES):].removesuffix(".ll")
    return name if "/" in name else f"./{name}"


def later(case):
    """Why the family cannot run `case` yet, or None."""
    if case["stage"] != "kernel":
        return f"{'an' if case['stage'] == 'object' else 'a'} {case['stage']} function"
    for field, value in sorted(case.items()):
        if field in SILENT | RUN or value in (None, [], {}):
            continue
        if field in LATER:
            return LATER[field]
    for texture in case.get("textures", []) + case.get("argument_buffer_textures", []):
        if texture.get("sample_count", 1) != 1:
            return "a multisample input"
        if texture.get("sparse"):
            return "a sparse texture"
    held = case.get("buffers", []) + case.get("argument_buffer_buffers", [])
    if any(buffer.get("rasterization_rate_map") for buffer in held):
        return "a rasterization rate map"
    if case["output"]["kind"] not in ("buffer", "texture"):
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
    out = []
    for shard, case in cases:
        fixture = fixture_of(case["public_source"])
        directory, stem = fixture.rsplit("/", 1)
        beside = directory == "." and f"engine/{stem}" in names
        named = f"program-{stem.replace('_', '-')}{'-beside' if beside else ''}"
        state = before.get(case["case_id"], "later: not recorded")
        reason = undefined(case)
        cannot = later(case)
        if reason:
            state = reason
        elif cannot:
            state = f"later: {cannot}"
        elif state.startswith("later: "):
            state = "later: not recorded"
            if take and fnmatch.fnmatch(fixture, take):
                state = "runs"
        out.append((named, fixture, str(shard), case["entry"], case["case_id"], case["name"], state))
    out.sort(key=lambda row: (row[1], row[5]))
    head = "# case\tfixture\tshard\tentry\tid\trow\tstate (scripts/conformance-programs/programs.py)\n"
    text = head + "".join("\t".join(row) + "\n" for row in out)
    if arguments == ["--check"]:
        if not LIST.exists() or LIST.read_text() != text:
            sys.exit(f"{LIST.relative_to(ROOT)} is stale: run scripts/conformance-programs/programs.py")
        return
    LIST.write_text(text)
    count = Counter("runs" if row[6] == "runs" else row[6] for row in out)
    fixtures = {row[1] for row in out if row[6] == "runs"}
    print(f"{len(out)} rows on {len(names)} fixtures; {count['runs']} run, on {len(fixtures)}")
    for state, rows in count.most_common():
        print(f"{rows:5}  {state}")


if __name__ == "__main__":
    main()
