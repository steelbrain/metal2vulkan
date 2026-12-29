"""The shading language's axis: which functions of the compiler's library a recorded case runs.

A function of the shading language is an overload set, and the compiler gives most overloads a
function of its library of their own: `gather` of a `texture2d<ulong>` is
`air.gather_texture_2d.u.v4i64`, whatever the other thirty-one are. So a language's worth of
functions is held where a case runs every such name, and a case that runs one overload says nothing
of the next.

`metal_intrinsics.tsv` holds the names, which `regen_intrinsics.py` derives from the toolchain's own
headers. What a case runs is read off the fixtures' committed AIR: every name in a function that a
recording's entry reaches by its calls. A recording of Metal's own answer counts, as on the other
axes. A name that neither a case nor a row of `words.tsv` holds stops the generator, so a new SDK's
functions show themselves.

It reads low where a case makes its AIR as it runs, and for the OpenCL C fixtures, whose texts are
not committed.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

from option_space import RAN

HERE = Path(__file__).resolve().parent
TABLE = HERE / "metal_intrinsics.tsv"
FIXTURES = "crates/metal2vulkan-validation/fixtures/public"
RECORDINGS = "crates/metal2vulkan-conformance/recordings"

CALLED = re.compile(r'@"?((?:air\.|___metal_|__tensorops)[A-Za-z0-9_.]+)')
NAMED = re.compile(r'@"?([A-Za-z_$][A-Za-z0-9_.$]*)"?')
BODY = re.compile(r'^define[^@]*@"?([^"(]+)"?\((?:.|\n)*?^}', re.M)


def read_table() -> dict[str, str]:
    """Each name to the functions of the language that call it."""
    rows = (line.split("\t") for line in TABLE.read_text().splitlines() if not line.startswith("#"))
    return {name: functions for name, functions in rows}


def reached(text: str, entries: set[str | None]) -> set[str]:
    """The library's names that `entries` of the module `text` reach, a missing entry being all."""
    bodies = {found.group(1): found.group(0) for found in BODY.finditer(text)}
    todo = [one for one in (bodies if None in entries else entries) if one in bodies]
    seen, names = set(), set()
    while todo:
        one = todo.pop()
        if one in seen:
            continue
        seen.add(one)
        names.update(CALLED.findall(bodies[one]))
        todo += [name for name in NAMED.findall(bodies[one]) if name in bodies]
    return names


def ran(root: Path) -> dict[str, set[str | None]]:
    """The entries of each fixture that a recording of Metal's own answer runs."""
    held: dict[str, set[str | None]] = defaultdict(set)
    for path in sorted((root / RECORDINGS).glob("*.json")):
        recording = json.loads(path.read_text())
        if all(answer.get("provenance") != RAN for answer in recording["answers"]):
            continue
        for shader in recording.get("shaders", []):
            if not shader["fixture"].endswith(".air.ll"):
                # A draw's functions are one entry, joined.
                held[shader["fixture"]].update((shader.get("entry") or "").split("+"))
    return {fixture: {one or None for one in entries} for fixture, entries in held.items()}


def inventory(root: Path, worded: dict[str, tuple[str, str, str]]) -> dict:
    """The names, those a case runs, those with a word in `worded` and those with neither."""
    names = read_table()
    held: set[str] = set()
    for fixture, entries in ran(root).items():
        for folder in ("engine", "."):
            path = root / FIXTURES / folder / fixture
            if path.is_file():
                held |= reached(path.read_text(errors="replace"), entries)
                break
    for name in worded:
        if name not in names:
            raise SystemExit(f"words.tsv names {name}, which metal_intrinsics.tsv does not")
        if name in held:
            raise SystemExit(
                f"words.tsv says no case can hold {name}, but a case runs it -- delete the row"
            )
    return {
        "names": names,
        "held": sorted(held & names.keys()),
        "words": worded,
        "left": sorted(names.keys() - held - worded.keys()),
    }
