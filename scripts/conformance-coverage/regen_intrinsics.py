#!/usr/bin/env python3
"""Write metal_intrinsics.tsv: the names of the compiler's library the shading language calls.

Only on a Mac with the Metal toolchain. It reads the toolchain's own headers of the standard
library, makes one small function for each overload they declare and each type it takes, compiles
those with `metal` alone (no GPU), and keeps the name of each `air.` function a compiled one calls,
beside the functions of the language that call it. A candidate the compiler refuses is dropped: a
template is tried with every type, and most take few.

What it does not read: the headers of ray tracing, tensors, imageblocks, mesh functions, commands
encoded by a kernel, function tables and logs, whose functions are members of types a program is
handed. `metal_leg.py` and the suite's families hold those.

About three minutes with four compilers beside each other (`--jobs`). Everything else about the axis
is checked from the committed table, on any machine (`coverage.py --check`). Usage:
  regen_intrinsics.py [--jobs N]
"""

import argparse
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import intrinsics  # noqa: E402  (the table's reader, beside this script)

#: The headers of free functions.
FREE = """metal_atomic metal_common metal_compute metal_extended_vector metal_geometric metal_graphics
metal_integer metal_math metal_matrix metal_numeric metal_pack metal_quadgroup metal_relational
metal_simdgroup metal_simdgroup_matrix metal_tessellation""".split()

SCALARS = "float half int uint short ushort char uchar long ulong bool bfloat".split()
TYPES = [scalar + str(lanes or "") for scalar in SCALARS for lanes in (0, 2, 3, 4)]
ATOMIC_TYPES = ["int", "uint", "float", "bool", "ulong", "long"]
TEXELS = ["float", "half", "int", "uint", "short", "ushort", "ulong", "long"]
COORDINATES = ["uint2", "uint3", "ushort2", "ushort3", "uint", "ushort"]
BLOCKS = ["<4, 4>", "<8, 8>", "<5, 4>", "<12, 12>", "<2, 1>"]

#: What a parameter of these types is given, being a constant of the call.
CONSTANTS = {
    "memory_order": "memory_order_relaxed",
    "mem_flags": "mem_flags::mem_threadgroup",
    "component": "component::y",
    "thread_scope": "thread_scope_simdgroup",
    "memory_scope": "memory_scope_simdgroup",
}
#: What a template parameter that is no type is given.
VALUES = {
    "thread_scope": ["thread_scope_device"],
    "access": ["access::read"],
    "memory_coherence": ["memory_coherence_threadgroup"],
}
QUALIFIERS = set("const volatile thread device constant threadgroup typename unsigned signed".split())
INTEGER = re.compile(r"^(const )?(u?int|u?short|u?char|size_t)([234]?)$")

#: Functions that take a function, which no table of types calls.
CALLED_WITH_A_FUNCTION = [
    (
        "critical_section",
        "void f_%d(device uint *a) "
        "{ metal::critical_section([&] { return a[0] == 0; }, [&] { a[1] += 1; }); }",
    ),
    *(
        (
            "atomic_wait_with_predicate_explicit_simdgroup",
            f"{of} f_%d(const volatile {space} atomic<{of}> *a) "
            "{ return metal::atomic_wait_with_predicate_explicit_simdgroup("
            f"a, [&]({of} held) {{ return held == {of}(1); }}, "
            "memory_order_relaxed, mem_flags::mem_threadgroup); }",
        )
        for of in ("int", "uint", "float", "bool")
        for space in ("thread", "threadgroup", "device")
    ),
]

HEAD = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
CALLED = re.compile(r'@"?((?:air\.|___metal_|__tensorops)[A-Za-z0-9_.]+)')


def without_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text).replace("\\\n", " ")
    return "\n".join("" if line.lstrip().startswith("#") else line for line in text.split("\n"))


def closing(text: str, at: int, opens: str, closes: str) -> int:
    """The index past the bracket that closes the one at `at`."""
    depth = 0
    for end in range(at, len(text)):
        depth += (text[end] == opens) - (text[end] == closes)
        if depth == 0:
            return end + 1
    return len(text)


def split(text: str) -> list[str]:
    """`text` at its commas outside brackets."""
    out, depth, held = [], 0, ""
    for char in text:
        depth += (char in "(<[{") - (char in ")>]}")
        if char == "," and depth == 0:
            out.append(held)
            held = ""
        else:
            held += char
    return [one.strip() for one in [*out, held] if one.strip()]


def signature(head: str) -> tuple[list[str], str, list[str]] | None:
    """The template parameters, the name and the parameters of the function `head` begins."""
    before, after = head.split("METAL_FUNC", 1)
    template = re.search(r"template\s*<", before)
    of = []
    if template:
        end = closing(before, template.end() - 1, "<", ">")
        of = split(before[template.end() : end - 1])
    after = re.sub(r"__attribute__\s*\(\(.*?\)\)", "", after)
    depth = 0
    for at, char in enumerate(after):
        depth += (char == "<") - (char == ">")
        if char == "(" and depth == 0:
            name = re.search(r"([A-Za-z_]\w*)\s*$", after[:at])
            if not name or "operator" in after[:at]:
                return None
            return of, name.group(1), split(after[at + 1 : closing(after, at, "(", ")") - 1])
    return None


def functions(text: str):
    """The scopes, template parameters, name and parameters of each function defined in `text`."""
    at = last = 0
    scopes: list[tuple[str, str]] = []
    while at < len(text):
        if text[at] == ";":
            last = at + 1
        elif text[at] == "}":
            if scopes:
                scopes.pop()
            last = at + 1
        elif text[at] == "{":
            head = text[last:at]
            if "METAL_FUNC" in head:
                if found := signature(head):
                    yield tuple(scopes), *found
                at = last = closing(text, at, "{", "}")
                continue
            plain = re.sub(r"template\s*<.*?>\s*(?=struct|class)", "", head, flags=re.S)
            scope = re.search(r"\b(namespace|struct|class|union)\s+([A-Za-z_]\w*)", plain)
            scopes.append((scope.group(1), scope.group(2)) if scope else ("", ""))
            last = at + 1
        at += 1


def parameter(text: str) -> tuple[str, bool]:
    """The type of a parameter without its name, and whether a call may leave it out."""
    text = re.sub(r"\[\[.*?\]\]", "", text)
    text = re.sub(r"\bMETAL_[A-Z_]+\b(?!\s*\()", "", text)
    text = re.sub(r"\b[A-Z_]{4,}\s*\([^()]*\)", "", text)
    depth, default = 0, False
    for at, char in enumerate(text):
        depth += (char in "<(") - (char in ">)")
        if char == "=" and depth == 0:
            text, default = text[:at], True
            break
    text = text.strip()
    named = re.match(r"^(.*[\s*&>])([A-Za-z_]\w*)$", text, re.S)
    if named and set(re.findall(r"[A-Za-z_]\w*", named.group(1))) - QUALIFIERS:
        text = named.group(1).strip()
    return text, default


def with_names(text: str, held: dict[str, str]) -> str:
    return re.sub(r"\b[A-Za-z_]\w*\b", lambda word: held.get(word.group(0), word.group(0)), text)


def arguments(template: list[str], types: list[str], sizes: list[str]) -> list[dict[str, str]]:
    """Each way `template`'s parameters are given, a default left alone."""
    given: list[dict[str, str]] = [{}]
    named = [
        found.group(2)
        for one in template
        if (found := re.match(r"^(typename|class)\s+([A-Za-z_]\w*)$", one))
    ]
    if named:
        given = [dict.fromkeys(named, one) for one in types]
    for one in template:
        found = re.match(r"^(.*\S)\s+([A-Za-z_]\w*)$", one)
        if found and "=" not in one and found.group(1) not in ("typename", "class"):
            values = VALUES.get(found.group(1), sizes)
            given = [{**held, found.group(2): value} for held in given for value in values]
    return given


class Candidates:
    """The functions to compile, each with the function of the language it calls."""

    def __init__(self) -> None:
        self.held: dict[str, str] = {}

    def add(self, of: str, call: str, types: list[str], constants, object_: str) -> None:
        declared, given = [f"{object_} o"] if object_ else [], []
        for at, (one, constant) in enumerate(zip(types, constants)):
            if constant is None:
                declared.append(f"{one} a{at}")
            given.append(constant or f"a{at}")
        text = f"auto f_%d({', '.join(declared)}) {{ return {call}({', '.join(given)}); }}"
        self.held.setdefault(text, of)

    def forms(self, of: str, call: str, parameters: list[str], object_: str = "") -> None:
        """A call with each number of the defaults, its integers in arguments and as constants."""
        read = [parameter(one) for one in parameters if one != "void"]
        needed = sum(not default for _, default in read)
        for count in range(needed, len(read) + 1):
            types = [one for one, _ in read[:count]]
            if any("(" in one or "..." in one for one in types):
                continue
            constants = [CONSTANTS.get(one.removeprefix("const ")) for one in types]
            self.add(of, call, types, constants, object_)
            written = [
                f"{one.removeprefix('const ')}(1)" if at and not held and INTEGER.match(one) else held
                for at, (one, held) in enumerate(zip(types, constants))
            ]
            self.add(of, call, types, written, object_)


def free_functions(headers: Path, into: Candidates) -> None:
    for header in FREE:
        sizes = ["8", "16"] if header == "metal_simdgroup_matrix" else ["2", "3", "4"]
        types = ATOMIC_TYPES if header == "metal_atomic" else TYPES
        text = without_comments((headers / header).read_text(errors="replace"))
        for scopes, template, name, parameters in functions(text):
            spaces = [one for kind, one in scopes if kind == "namespace" and one != "metal"]
            inner = any(kind in ("struct", "class", "union") for kind, _ in scopes)
            if inner or any(one.startswith("_") for one in [*spaces, name]):
                continue
            of = "::".join([*spaces, name])
            stated = " ".join(parameters)
            for held in arguments(template, types, sizes):
                call = f"metal::{of}"
                if any(not re.search(rf"\b{one}\b", stated) for one in held):
                    # A parameter no argument says is written out, with those before it.
                    named = [one.split()[-1] for one in template if "=" not in one]
                    call += f"<{', '.join(held[one] for one in named if one != 'U')}>"
                given = [
                    with_names(re.sub(r"\b_atomic\s*<\s*(\w+)\s*,\s*\w+\s*>", r"atomic<\1>", one), held)
                    for one in parameters
                ]
                into.forms(of, call, given)


def texture_functions(headers: Path, into: Candidates) -> None:
    for header in sorted((headers / "__bits").iterdir()):
        kind = header.name.removeprefix("metal_")
        if kind == "texture_common":
            continue
        members = {
            (name, tuple(parameters), tuple(template))
            for scopes, template, name, parameters in functions(
                without_comments(header.read_text(errors="replace"))
            )
            if any(one in ("struct", "class") for one, _ in scopes)
            and not name.startswith("_")
            and name != kind
        }
        for name, parameters, template in sorted(members):
            for texel in ["float"] if kind.startswith("depth") else TEXELS:
                for access in ("sample", "read", "write", "read_write"):
                    for held in arguments(list(template), COORDINATES, ["2", "3", "4"]):
                        for block in BLOCKS if "block_read" in name else [""]:
                            into.forms(
                                f"{kind}.{name}",
                                f"o.template {name}{block}" if block else f"o.{name}",
                                [with_names(one, {**held, "T": texel}) for one in parameters],
                                f"{kind}<{texel}, access::{access}>",
                            )


def interpolants(into: Candidates) -> None:
    for of in (scalar + str(lanes or "") for scalar in ("float", "half") for lanes in (0, 2, 3, 4)):
        for bent in ("perspective", "no_perspective"):
            for name, given in (
                ("center", ""),
                ("centroid", ""),
                ("offset", "float2(0.25)"),
                ("sample", "s"),
            ):
                into.held.setdefault(
                    f"auto f_%d(interpolant<{of}, interpolation::{bent}> o, uint s) "
                    f"{{ return o.interpolate_at_{name}({given}); }}",
                    f"interpolant.interpolate_at_{name}",
                )


def compiled(work: Path, name: str, lines: list[str]) -> dict[str, set[str]]:
    """The names each line of `lines` that compiles calls: the compiler says which do not."""
    live, source, out = list(lines), work / f"{name}.metal", work / f"{name}.ll"
    while live:
        source.write_text(HEAD + "".join(line % at + "\n" for at, line in enumerate(live)))
        run = subprocess.run(
            ["nice", "-n", "15", "xcrun", "metal", "-S", "-emit-llvm", "-w", "-ferror-limit=0"]
            + ["-fno-caret-diagnostics", str(source), "-o", str(out)],
            capture_output=True,
            text=True,
        )
        if run.returncode == 0:
            calls: dict[str, set[str]] = {}
            for body in re.finditer(
                r'^define[^@]*@"?(?:_Z\d+)?f_(\d+)[^(]*\((?:.|\n)*?^}', out.read_text(), re.M
            ):
                calls[live[int(body.group(1))]] = set(CALLED.findall(body.group(0)))
            return calls
        first = HEAD.count("\n") + 1
        refused = {
            int(at) - first
            for at in re.findall(
                rf"{re.escape(source.name)}:(\d+)(?::\d+)?: "
                r"(?:(?:fatal )?error:|note: (?:in instantiation|while))",
                run.stderr,
            )
        }
        kept = [line for at, line in enumerate(live) if at not in refused]
        if len(kept) == len(live):
            # The compiler named no line: each half by itself, down to the line that ends it.
            if len(live) == 1:
                return {}
            half = len(live) // 2
            return {
                **compiled(work, f"{name}a", live[:half]),
                **compiled(work, f"{name}b", live[half:]),
            }
        live = kept
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--jobs", type=int, default=4)
    jobs = parser.parse_args().jobs
    tool = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True, check=True)
    root = Path(tool.stdout.strip()).parent.parent
    headers = next(root.glob("metal/*/lib/clang/*/include/metal/metal_integer")).parent
    version = subprocess.run(["xcrun", "metal", "--version"], capture_output=True, text=True).stdout
    made = Candidates()
    free_functions(headers, made)
    texture_functions(headers, made)
    interpolants(made)
    for of, line in CALLED_WITH_A_FUNCTION:
        made.held[line] = of
    lines = list(made.held)
    by_name: dict[str, set[str]] = {}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        parts = [(f"c{at}", lines[at : at + 400]) for at in range(0, len(lines), 400)]
        for calls in pool.map(lambda part: compiled(Path(work), *part), parts):
            for line, names in calls.items():
                for name in names:
                    by_name.setdefault(name, set()).add(made.held[line])
    intrinsics.TABLE.write_text(
        f"# Generated from the headers of the Metal toolchain ({version.splitlines()[0]}).\n"
        "# Regenerate with scripts/conformance-coverage/regen_intrinsics.py; do not edit.\n"
        "# Each `air.` function an overload of the shading language's library calls, and up to four\n"
        "# of the functions that call it.\n"
        "# name\tfunctions\n"
        + "".join(f"{one}\t{' '.join(sorted(by_name[one])[:4])}\n" for one in sorted(by_name))
    )
    print(f"{len(lines)} overloads tried, {len(by_name)} names: wrote {intrinsics.TABLE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
