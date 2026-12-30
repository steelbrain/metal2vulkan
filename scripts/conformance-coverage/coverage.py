#!/usr/bin/env python3
"""Write docs/CONFORMANCE-COVERAGE.md: which Metal items the conformance suite verifies.

`docs/METAL-COVERAGE.md` records what we **implement**. This records what the suite **compares
against Metal**, which is a different and narrower claim: an item is only verified where a case's
native Metal leg calls it, the case has a committed recording of Metal's answer, and our side's
answer is compared with it.

Three axes, because one of them alone reads as more than it is. The **items** axis is reachability:
one call of a selector is enough, so a selector that takes an enum counts as exercised whatever
value reached it. The **option space** axis (`option_space.py`) is depth: of each Metal enum's and
option set's values, which ones the suite actually compared. The **shading language** axis
(`intrinsics.py`) is the functions the shaders of the cases call, overload by overload.

Nothing here is a maintained list. Every number is derived, at the moment this runs, from what
is already in the tree:

1. `scripts/metal-coverage/coverage.tsv` — the SDK's items and whether we implement each. This
   does not re-derive that; it joins onto it.
2. `scripts/conformance-coverage/objc2_metal.tsv` — the selector each `objc2-metal` binding sends,
   which type declares it and what it answers. `--api` checks it against the crate's own sources
   on a Mac; it is committed so this runs anywhere.
3. `crates/metal2vulkan-conformance/src/` — the suite's own sources. `metal_leg.py` types each
   receiver in the Metal leg and resolves its calls to SDK items, and the reachability walk below
   says which of the suite's own vocabulary reaches each call.
4. `crates/metal2vulkan-conformance/recordings/` — the committed recordings, which are what makes
   a case's Metal answer a recorded fact rather than an intention.
5. `crates/metal2vulkan-conformance/known-gaps-rt.tsv` — the ledger, whose rows of a refusal on
   every venue say which recorded cases our side answers nothing of.
6. `crates/metal2vulkan/src/metal/generated.rs` and the front end's — the SDK's enumerator names
   and ordinals, which `scripts/regen-metal-enums/` extracts from the Metal headers. They are the
   option-space axis's denominator; no value list is written here.
7. `scripts/conformance-coverage/metal_intrinsics.tsv` — the functions of the compiler's library the
   shading language's overloads call, which `regen_intrinsics.py` derives from the toolchain's
   headers on a Mac, and the fixtures' committed AIR, which says what a case's shaders call.

Usage:
  coverage.py            write docs/CONFORMANCE-COVERAGE.md
  coverage.py --check    fail if docs/CONFORMANCE-COVERAGE.md is not what the sources derive
  coverage.py --api      (Mac only) fail if objc2_metal.tsv is not what objc2-metal's sources say
  coverage.py --selftest run the option-space axis over inputs whose answers are known
"""

import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import intrinsics  # noqa: E402  (the shading language's axis, beside this script)
import metal_leg  # noqa: E402  (the resolver, beside this script)
import option_space  # noqa: E402  (the option-space axis, beside this script)

SUITE = ROOT / "crates/metal2vulkan-conformance"
SRC = SUITE / "src"
DOC = ROOT / "docs/CONFORMANCE-COVERAGE.md"
API = HERE / "objc2_metal.tsv"
TABLE = ROOT / "scripts/metal-coverage/coverage.tsv"
LEDGER = SUITE / "known-gaps-rt.tsv"

#: The oracle every committed recording is of, as the suite states it.
ORACLE = "apple-m3-max"

STATUS = {"I": "implemented", "M": "missing", "O": "out of scope"}

#: What closes an unresolved call site, said once because both branches of the bullet say it. The
#: shapes a reader would be sent after have to be the ones that still cost something: a pattern is
#: not one of them, so naming it here sent a reader to rewrite code the derivation already reads.
ADVICE = (
    "spell the receiver's type at the call site — a `let` with a type, rather than a `let` with "
    "none — and this re-derives with the item credited to the case that calls it. A pattern "
    "binding is not one of the shapes that costs a site: a tuple, a `for`, a `match` arm and a "
    "closure parameter are each typed from what made them."
)


# --------------------------------------------------------------------------------------------
# The SDK's items


def sdk_rows() -> list[dict[str, str]]:
    """Every row of the Metal API coverage map."""
    with TABLE.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def item_index(rows) -> dict[tuple[str, str], dict[str, str]]:
    """The rows by `(container, name)`."""
    return {(row["container"], row["name"]): row for row in rows}


def self_named(rows) -> dict[str, tuple[str, str]]:
    """Each container whose own implemented row the map holds, keyed by the container.

    A container's own row — `MTLComputeCommandEncoder`'s `MTLComputeCommandEncoder`, and every
    other `class`, `protocol` and `category` row — names the **type**, not a selector of it.
    `objc2-metal` binds no selector by that name, and the resolution below only ever yields
    selectors, so no call site can resolve to one: left to that resolution every such row reads as
    never exercised however much of the type the suite drives.

    So they are credited by what the row actually claims, which is that we implement the type: the
    suite **messages** it. A call site whose receiver is the container or a subtype of it exercises
    the container's own row, gated and attributed to a family exactly as the selector it sends is.
    A class row and a protocol row are one rule here, because a message to the class
    (`MTLTextureDescriptor::alloc()`) types its receiver to the class the same way an instance send
    types its own.
    """
    return {
        row["container"]: (row["container"], row["name"])
        for row in rows
        if row["status"] == "I" and row["container"] and row["name"] == row["container"]
    }


def free_functions(rows) -> dict[str, tuple[str, str]]:
    """The header's free functions the map holds as implemented, keyed by the function's name.

    These no container declares, so `objc2-metal` binds them as Rust functions rather than as
    selectors and the receiver typing never sees one. The leg calls such a function by its own C
    name, which the resolver records as a plain call — an edge of the reachability graph — so the
    walk reads them there instead. An inline maker of a plain struct (`MTLClearColorMake`) has no
    Rust binding: the leg writes the struct's literal, which the resolver records as that call.
    """
    return {
        row["name"]: (row["container"], row["name"])
        for row in rows
        if row["status"] == "I" and row["kind"] == "function" and not row["container"]
    }


def unbound(rows, index, api: metal_leg.Api) -> list[tuple[str, str]]:
    """The implemented items no case could call, because `objc2-metal` binds no name for them.

    The suite reaches Metal through `objc2-metal` alone. An item the crate binds no selector for
    is not a gap in the **suite**: no case can call what has no binding, so counting it as not
    exercised reads as work that no amount of authoring would close. Reported apart from the gap
    for that reason, and derived rather than listed: every binding the crate declares is resolved
    the same way a call site is, and what no binding lands on is what is left.

    A container's own row and a free function are excluded: neither is reached through a selector,
    and both have their own rule above.
    """
    bindable = set()
    for (ty, rust), selector in api.selector.items():
        found = sdk_item(index, api, ty, selector)
        if found is not None:
            bindable.add(found)
    keys = {(row["container"], row["name"]) for row in rows if row["status"] == "I"}
    other = set(self_named(rows).values()) | set(free_functions(rows).values())
    return sorted(keys - bindable - other)


def sdk_item(index, api: metal_leg.Api, ty: str, selector: str):
    """The coverage map's key for the item a call of `selector` on `ty` exercises, or `None`.

    The map keys an item by the container that **declares** it, so a call on `MTLTexture` of
    `label` is `MTLResource`'s item; and a setter is the property it writes, which the map holds
    once under the property's own name.
    """
    # `objc2` writes an out-parameter error as a trailing `_`, which the header does not.
    selector = selector.removesuffix("_")
    names = [selector]
    if selector.endswith(":") and selector.count(":") == 1 and selector.startswith("set"):
        bare = selector[3:-1]
        names.append(bare[0].lower() + bare[1:])
    # A `BOOL` property's getter is spelled `isFoo` or `areFoos`; the header declares `foo`.
    if ":" not in selector and (getter := re.fullmatch(r"(?:is|are)([A-Z])([A-Za-z0-9]*)", selector)):
        names.append(getter.group(1).lower() + getter.group(2))
    for owner in api.chain(ty):
        for name in names:
            if (owner, name) in index:
                return (owner, name)
    return None


# --------------------------------------------------------------------------------------------
# The suite's vocabulary and what reaches each call


def crate_enums() -> set[str]:
    """Every enum the suite declares."""
    out = set()
    for path in sorted(SRC.rglob("*.rs")):
        text = metal_leg.blanked(path.read_text())
        out.update(re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)", text))
    return out


def gate_enums(enums: set[str]) -> set[str]:
    """The enums a `match` arm in the Metal leg may be gated on.

    Only an enum whose variants a case **names** can gate: the attribution reads a case's
    vocabulary off its own text, so an arm on an enum no case names carries no information about
    which case reaches it, and treating it as a gate would drop the call from every family.
    """
    named: set[str] = set()
    for source in metal_leg.case_modules(SRC).values():
        text = metal_leg.blanked(source)
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)::[A-Za-z_][A-Za-z0-9_]*", text):
            if match.group(1) in enums:
                named.add(match.group(1))
    return named


def leg_files() -> list[str]:
    """The suite's files that reach Metal, by what they import rather than by name.

    A file the crate declares under `#[cfg(test)]` is not among them, whatever it imports: a unit
    test is the suite's own code about the suite, and reading it as the Metal leg credits Metal
    selectors to the suite's own types ([`metal_leg.without_test_modules`] says what that cost).
    """
    excluded = metal_leg.test_module_paths(SRC)
    out = []
    for path in sorted(SRC.rglob("*.rs")):
        if path in excluded:
            continue
        if "objc2_metal" in metal_leg.blanked(path.read_text()):
            out.append(str(path.relative_to(SRC)))
    return out


def side_methods() -> list[str]:
    """Every method of the `Side` trait: the suite's whole vocabulary for reaching a device."""
    text = metal_leg.blanked((SRC / "case.rs").read_text())
    at = text.index("trait Side")
    start, end = metal_leg.block(text, at)
    return sorted(set(re.findall(r"\bfn\s+([a-z_][a-z0-9_]*)", text[start:end])))


def provided_calls(side: list[str]) -> dict[str, set[str]]:
    """Each `Side` method the trait has a body for, to the methods that body calls: a side writes
    none of its own for it, so its Metal is that of those calls."""
    text = metal_leg.blanked((SRC / "case.rs").read_text())
    start, end = metal_leg.block(text, text.index("trait Side"))
    trait = text[start:end]
    out = {}
    for fn in metal_leg.functions(trait, "case.rs"):
        called = re.findall(r"\bself\s*\.\s*([a-z_][a-z0-9_]*)\s*\(", trait[fn.start : fn.end])
        out[fn.name] = {name for name in called if name in side}
    return {name: called for name, called in out.items() if called}


def variant_constructors(enums: set[str]) -> dict[str, set[str]]:
    """Each `Enum::helper` that builds variants, to the variants it builds.

    A case says `RenderStep::triangle(..)` where the vocabulary's own constructor makes a
    `RenderStep::Draw`, so following these is what keeps a case's step set from reading empty.
    """
    out: dict[str, set[str]] = {}
    for path in sorted(SRC.rglob("*.rs")):
        text = metal_leg.blanked(path.read_text())
        for match in re.finditer(r"\bimpl\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", text):
            owner = match.group(1)
            if owner not in enums:
                continue
            start, end = metal_leg.block(text, match.start())
            for fn in metal_leg.functions(text[start:end], str(path)):
                built = {
                    f"{owner}::{name}"
                    for name in re.findall(
                        rf"(?:Self|{owner})::([A-Za-z_][A-Za-z0-9_]*)",
                        text[start:end][fn.start : fn.end],
                    )
                }
                if built:
                    out.setdefault(f"{owner}::{fn.name}", set()).update(built)
    # A constructor that only calls another constructor resolves through it.
    for _ in range(4):
        for name, built in out.items():
            out[name] = {v for b in built for v in out.get(b, {b})}
    return out


# The suite's shared runs: a type a case module names, whose methods call the side for it, and
# whether the module calls those methods by name. A scene's function is the module's own and does;
# the kernels of a `ShaderPrograms` and of a bench of authored programs, and the fixtures of a
# `ReflectionAnswersCase`, run by the type's one `run`.
SHARED_RUNS = (
    ("scene.rs", "Bench", True),
    ("shader_programs.rs", "ShaderPrograms", False),
    ("cases/programs.rs", "Bench", False),
    ("cases/reflection_answers.rs", "ReflectionAnswersCase", False),
    ("cases/fixture_draws.rs", "FixtureDraws", False),
)


class SharedRun:
    """What one shared run asks of the side, for a module that names its type."""

    def __init__(self, text: str, side: list[str], enums: set[str], named: str, by_name: bool):
        self.named, self.by_name = re.compile(named), by_name
        self.calls: dict[str, set[str]] = defaultdict(set)
        self.gates: dict[tuple[str, str], set[frozenset]] = defaultdict(set)
        self.below: dict[str, set[str]] = defaultdict(set)
        found = metal_leg.functions(text, "")
        names = {fn.name for fn in found}
        for fn in found:
            arms = metal_leg.arms_of(text, fn.start, fn.end, enums)
            maybe = optional_spans(text, fn.start, fn.end)
            for call in re.finditer(r"\b(side|self)\s*\.\s*([a-z_][a-z0-9_]*)\s*\(", text[fn.start : fn.end]):
                at = fn.start + call.start()
                if any(start <= at < end for start, end in maybe):
                    continue
                if call.group(1) == "side" and call.group(2) in side:
                    self.calls[fn.name].add(call.group(2))
                    named = {name for start, end, name in arms if start <= at < end}
                    self.gates[fn.name, call.group(2)].add(frozenset(named))
                elif call.group(1) == "self" and call.group(2) in names:
                    self.below[fn.name].add(call.group(2))

    def asked(self, text: str, variants: set[str]) -> set[str]:
        """The side's methods the module of this text calls through the shared run."""
        if not self.named.search(text):
            return set()
        if self.by_name:
            todo = {m for m in re.findall(r"\.\s*([a-z_][a-z0-9_]*)\s*\(", text)}
        else:
            todo = set(self.calls)
        out: set[str] = set()
        seen: set[str] = set()
        while todo:
            fn = todo.pop()
            if fn in seen:
                continue
            seen.add(fn)
            todo |= self.below.get(fn, set())
            for call in self.calls.get(fn, ()):
                if any(not arms or arms & variants for arms in self.gates[fn, call]):
                    out.add(call)
        return out


def optional_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The spans of `text[start:end]` that run only where an `Option` holds something: the arm of a
    `match` whose pattern says `Some(`, and the block of an `if let Some(`. Whether a row of the
    module gives it is no property of the text, so a call there is credited to none."""
    out = []
    for match in re.finditer(r"\bif\s+let\s+Some\b", text[start:end]):
        out.append(metal_leg.block(text, start + match.end()))
    for match in re.finditer(r"\bSome\([^=;{}]*=>", text[start:end]):
        at = start + match.end()
        out.append((at, metal_leg._arm_end(text, at, end)))
    return out


def shared_runs(side: list[str], enums: set[str]) -> list[SharedRun]:
    out = []
    for file, ty, by_name in SHARED_RUNS:
        named = rf"\b{Path(file).stem}::[^;]*\b{ty}\b"
        text = metal_leg.blanked((SRC / file).read_text())
        out.append(SharedRun(text, side, enums, named, by_name))
    return out


def sdk_keyed(leg: metal_leg.Leg, index, api: metal_leg.Api):
    """Each call's SDK item, and the calls whose item the coverage map does not list.

    `objc2-metal` and the coverage map key an item by different containers: `objc2` by the trait
    nearest the receiver, the map by the header that declares it. And the map holds a property
    once, under its getter's name, while a call may be its setter. So the receiver's own supertype
    chain is walked until the map has the item.
    """
    keyed: dict[metal_leg.Call, tuple[str, str]] = {}
    unlisted: list[tuple[str, str]] = []
    for call in leg.calls:
        if not call.item:
            continue
        found = sdk_item(index, api, call.receiver or call.item[0], call.item[1])
        if found is None:
            # A selector the crate binds nowhere and the map does not list is an SPI.
            if api.receivers(call.rust):
                unlisted.append(call.item)
        else:
            keyed[id(call)] = found
    return keyed, sorted(set(unlisted))


def messaged_rows(leg: metal_leg.Leg, api: metal_leg.Api, selves) -> dict[int, set[tuple[str, str]]]:
    """For each call site, the containers' own rows its receiver's type exercises.

    A send to a receiver typed `MTLTexture` messages `MTLTexture`, and through it every container
    `MTLTexture` inherits from, so the row of each of those containers is exercised by that one
    call. The object a call answers is one more: Metal made it and the case holds it, whether it is
    sent a message (`MTLTexture`) or only handed to a call that takes it (`MTLFence`). Keyed by the
    call so the walk gates and attributes it with the selector it sends.
    """
    out: dict[int, set[tuple[str, str]]] = {}
    for call in leg.calls:
        if not call.receiver:
            continue
        met = [*api.chain(call.receiver), *api.chain(api.answered(call.receiver, call.rust))]
        keys = {selves[owner] for owner in met if owner in selves}
        if keys:
            out[id(call)] = keys
    return out


def made_with_the_side(frees) -> set[tuple[str, str]]:
    """The header's free functions the Metal side calls to make itself, before any case's step.

    No `Side` method calls them, so the walk below never meets them; every case Metal ran did.
    """
    text = metal_leg.without_test_modules(metal_leg.blanked((SRC / "metal_side.rs").read_text()))
    makes = [
        text[fn.start : fn.end]
        for fn in metal_leg.functions(text, "metal_side.rs")
        if fn.name == "new" and re.search(r"\bMetalSide\b", fn.impl)
    ]
    if len(makes) != 1:
        raise SystemExit(f"metal_side.rs: {len(makes)} functions make a MetalSide; this reads one")
    return {item for name, item in frees.items() if re.search(rf"\b{name}\s*\(", makes[0])}


def gated_items(leg: metal_leg.Leg, entry_points: set[str], keyed, messaged, frees):
    """For each entry point, the items it reaches and the gates each reaching needs.

    One walk of the leg's own call graph. A call inside `Step::GetBytes =>` is reached only by a
    case that encodes that step, so the gates around a call travel with it; a call under no gate is reached by every
    case that calls the entry point at all. A reaching needs every gate in its set.

    Three things a call reaches, and the same gate over all three: the SDK item its selector
    resolves to (`keyed`), the containers' own rows its receiver messages (`messaged`), and, on an
    edge of the graph rather than a call, a header free function the leg calls by name (`frees`).
    """
    reached: dict[str, dict[tuple[str, str], set[frozenset]]] = {}

    def walk(fn: str, stack: tuple[str, ...]) -> dict[tuple[str, str], set[frozenset]]:
        if fn in reached:
            return reached[fn]
        if fn in stack:
            return {}
        here: dict[tuple[str, str], set[frozenset]] = defaultdict(set)
        for call in leg.calls:
            if call.function != fn:
                continue
            arms = frozenset(call.gates)
            if id(call) in keyed:
                here[keyed[id(call)]].add(arms)
            for item in messaged.get(id(call), ()):
                here[item].add(arms)
        for callee in leg.calls_function.get(fn, ()):
            if callee in frees:
                for arms in leg.function_gates.get((fn, callee), {()}):
                    here[frees[callee]].add(frozenset(arms))
            below = walk(callee, stack + (fn,))
            if not below:
                continue
            for arms in leg.function_gates.get((fn, callee), {()}):
                for item, gates in below.items():
                    for gate in gates:
                        here[item].add(frozenset(gate | set(arms)))
        if fn not in stack:
            reached[fn] = dict(here)
        return dict(here)

    return {fn: walk(fn, ()) for fn in sorted(entry_points)}


# --------------------------------------------------------------------------------------------
# The case set


def case_families(side: list[str], enums: set[str], constructors) -> dict[str, dict]:
    """Each case module, with the vocabulary its cases use and what it loosens.

    A module's cases share one `run`, so the module is the unit a call site can be attributed to
    without running anything: which `Side` methods its text calls, itself or through a shared run it
    names ([`SHARED_RUNS`]), and which variants of the vocabulary its text builds.
    """
    shared = shared_runs(side, enums)
    out: dict[str, dict] = {}
    for module, source in metal_leg.case_modules(SRC).items():
        text = metal_leg.blanked(source)
        # An allowance's site is a string, so it is read from the source as written, with the
        # comments dropped so prose about an allowance is not counted as one.
        written = "\n".join(line.split("//")[0] for line in source.splitlines())
        # `rustfmt` breaks `side.mesh_pass(..)` across lines, so the dot is not always beside the
        # receiver.
        calls = {m for m in re.findall(r"\bside\s*\.\s*([a-z_][a-z0-9_]*)\s*\(", text) if m in side}
        variants: set[str] = set()
        for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)", text):
            name = f"{match.group(1)}::{match.group(2)}"
            if match.group(1) not in enums:
                continue
            variants.update(constructors.get(name, {name}))
        for run in shared:
            calls |= run.asked(text, variants)
        out[module] = {
            "calls": calls,
            "variants": variants,
            # What the module loosens, and what it names as the justification. Comparison is
            # exact by default, so a module with no tolerance compares every measured field.
            #
            # A **notice declaration** and a **tolerance** are both `Allowance`s and are not the
            # same thing: a declaration loosens only the notices our side announces, which Metal
            # has none of, so the case can be read at all on a venue that announces one. It
            # loosens no measured value. A tolerance does, and is the number that matters.
            "declarations": _declarations(written),
            "allowances": _tolerances(written),
            "loosenings": sorted(set(re.findall(r"\bLoosening::([A-Za-z]+)", text))),
            "justifications": sorted(
                {
                    {
                        "notice": "Degradation",
                        "accepted": "AcceptedDifference",
                        "new_runtime_notice": "NewRuntimeNotice",
                        "new_runtime_accepted": "NewRuntimeAccepted",
                    }.get(name, name)
                    for name in re.findall(r"\bJustification::([A-Za-z_]+)", text)
                }
            ),
            # A carried answer record mode must refuse to replace, because its Metal leg is unsafe.
            "carried_only": len(re.findall(r"\bcarried_only\s*\(", text)),
            "cases": [],
            # The cases whose Metal answer record mode took by **running** the native leg. A
            # carried answer, and a call Metal never returned from, run no leg at all, so they
            # exercise nothing however much Metal the module's code names.
            "ran": [],
            # Of those, the cases our side answers nothing of, by the ledger.
            "refused": [],
        }
    return out


def _allowance_paths(text: str) -> list[str]:
    """The site each `Allowance::new` in `text` loosens, as the source writes it."""
    out = []
    for match in re.finditer(r"\bAllowance::new\s*\(", text):
        depth = 1
        i = match.end()
        while i < len(text) and depth:
            if text[i] in "([{":
                depth += 1
            elif text[i] in ")]}":
                depth -= 1
            elif text[i] == "," and depth == 1:
                break
            i += 1
        out.append(text[match.end() : i])
    return out


def _is_declaration(path: str) -> bool:
    """Whether an allowance of this site is a notice declaration rather than a tolerance."""
    return "NOTICES_SITE" in path or "notices" in path


def _declarations(text: str) -> int:
    """How many notice declarations `text` makes."""
    return len(re.findall(r"\bnotice_allowance\s*\(", text)) + sum(
        1 for path in _allowance_paths(text) if _is_declaration(path)
    )


def _tolerances(text: str) -> int:
    """How many measured values `text` loosens."""
    return sum(1 for path in _allowance_paths(text) if not _is_declaration(path))


def _provenance(answer: dict) -> str:
    """Where an answer came from: `metal_run`, or the kind of answer it carries instead."""
    found = answer.get("provenance", "")
    return found if isinstance(found, str) else next(iter(found), "")


def refusals(ledger: str) -> dict[str, set[str]]:
    """Each case to the sites the ledger `ledger` says our side refuses on every venue."""
    out: dict[str, set[str]] = defaultdict(set)
    for line in ledger.splitlines():
        if line and not line.startswith("#"):
            case, venue, expects, site = line.split("\t")[:4]
            if venue == "*" and expects == "refused":
                out[case].add(site)
    return out


#: The sites both sides copy from the case rather than answer.
STATED = {"case/inputs", "case/notices"}


def observed(node: dict, above: str = "") -> list[str]:
    """The sites under `node` that hold something Metal answered, in the transcript's order."""
    site = f"{above}/{node['name']}" if above else node["name"]
    if site in STATED:
        return []
    own = node.get("observed", {})
    held = [site] if own.get("value", "absent") != "absent" or "digest" in own else []
    return held + [at for child in node.get("children") or [] for at in observed(child, site)]


def compares_nothing(root: dict, refused: set[str]) -> bool:
    """Whether our side answers nothing of the transcript `root`, refusing the sites `refused`.

    Either every answer of Metal's lies at or under a refused site, or the case's first step is
    refused, by a site directly under the case: our side's run of it ends there, and each later
    answer has no other side.
    """
    if not refused:
        return False
    steps = [f"{root['name']}/{child['name']}" for child in root.get("children") or []]
    first = next((step for step in steps if step not in STATED), None)
    if first in refused:
        return True
    return all(
        any(site == at or site.startswith(at + "/") for at in refused) for site in observed(root)
    )


def recordings(families: dict[str, dict]) -> list[dict]:
    """Every committed recording, with the case module that declares its case's name.

    A case's name is a literal of its own module, so the recording and the code it came from are
    joined by the name itself rather than by a table saying which is which. The `programs` family's
    names are the first column of its list, `programs.tsv`, and the `fixture_programs` and
    `fixture_draws` families' the `case` of theirs, `fixture-kernels.jsonl` and
    `fixture-draws.jsonl`.
    """
    # The literals of each module, read from the source as written: a case's name is a string, and
    # the blanking the rest of this derivation needs would take exactly the thing being looked up.
    sources = metal_leg.case_modules(SRC)
    literals = {
        module: set(re.findall(r'"([^"\\\n]*)"', sources[module])) for module in families
    }
    if "programs" in literals:
        rows = [line.split("\t") for line in (SUITE / "programs.tsv").read_text().splitlines()]
        literals["programs"] |= {row[0] for row in rows if row[-1] in ("runs", "runs: bounded")}
        drawn = {row[0] for row in rows if row[-1].split(" ")[0] == "draws"}
        literals["authored_draws"] = literals.get("authored_draws", set()) | drawn
    for module, name in (
        ("fixture_programs", "fixture-kernels.jsonl"),
        ("fixture_draws", "fixture-draws.jsonl"),
    ):
        if module in literals:
            lines = (SUITE / name).read_text().splitlines()
            literals[module] |= {json.loads(line)["case"] for line in lines}
    refused = refusals(LEDGER.read_text())
    out = []
    for path in sorted((SUITE / "recordings").glob("*.json")):
        data = json.loads(path.read_text())
        name = data["case"]
        owners = [module for module, names in literals.items() if name in names]
        if len(owners) != 1:
            raise SystemExit(
                f"{path.name}: the case name {name!r} is a literal of {len(owners)} case modules "
                f"({', '.join(owners) or 'none'}); this derivation needs exactly one"
            )
        answers = data.get("answers", [])
        out.append(
            {
                "case": name,
                "module": owners[0],
                "runs": sum(answer.get("runs", 0) for answer in answers),
                "provenance": sorted({_provenance(answer) for answer in answers}),
                "chips": sorted({answer.get("key", {}).get("chip", "") for answer in answers}),
                "outcomes": sum(len(answer.get("outcomes", [])) for answer in answers),
                "shaders": len(data.get("shaders", [])),
            }
        )
        families[owners[0]]["cases"].append(name)
        if "metal_run" in out[-1]["provenance"]:
            families[owners[0]]["ran"].append(name)
            outcomes = [outcome for answer in answers for outcome in answer.get("outcomes", [])]
            if outcomes and all(
                compares_nothing(outcome["transcript"]["root"], refused.get(name, set()))
                for outcome in outcomes
            ):
                families[owners[0]]["refused"].append(name)
    return out


#: A facts type's struct, and one field of it.
STRUCT = re.compile(r"\npub struct (\w+) \{\n(.*?)\n\}", re.S)
FIELD = re.compile(r"^    pub (\w+): (.+),$", re.M)
#: A field a side answers or refuses on its own, `crate::case::Field`.
REFUSABLE = re.compile(r"^(?:crate::case::)?Field<")
#: The leaf a facts type's node records a refusable field at: `Node::leaf("site", field(&self.x`, or
#: `field(&facts.x` where the node is an enum's and names its variant's facts.
FIELD_SITE = re.compile(r'Node::leaf\(\s*"([^"]+)",\s*field\(\s*&(?:self|facts)\.(\w+)')


#: The case, and the site, of a ledger row that states a refusal of the consumer's own once for every
#: object of the suite.
EVERY_CASE = "*"


def unavailable(call: str) -> str:
    """What our side answers, as the ledger writes it, where the runtime has no counterpart of `call`."""
    return f'Err(Unavailable({{call: "{call}"}}))'


def field_facts(families: dict[str, dict]) -> list[dict]:
    """The facts types a side answers field by field: each one's fields, and of them the ones a
    side may refuse on their own (`crate::case::Field`), with the leaf each records at and the
    runtime's ledger rows that refuse it, of the cases whose module calls a `Side` method
    answering the type.

    A facts call answers many getters at once, so its call running says nothing of which of its
    fields were compared: a field the runtime's side refuses is a refusal at its own leaf, and
    is counted here as a field, not covered by the call beside it."""
    rows = []
    for line in LEDGER.read_text().splitlines():
        fields = line.split("\t")
        if line.startswith("#") or len(fields) != 6 or fields[2] != "refused":
            continue
        rows.append(fields)
    side = (SRC / "case.rs").read_text()
    out = []
    for source in sorted(SRC.glob("*.rs")):
        text = source.read_text()
        sites = {name: site for site, name in FIELD_SITE.findall(text)}
        for name, body in STRUCT.findall(text):
            fields = FIELD.findall(body)
            refusable = [field for field, ty in fields if REFUSABLE.match(ty)]
            if not refusable:
                continue
            answering = set(
                re.findall(
                    r"\bfn (\w+)\s*\([^)]*\)\s*->\s*Answer<[\w:]*\b" + name + ">", side
                )
            )
            cases = {
                case
                for family in families.values()
                if family["calls"] & answering
                for case in family["cases"]
            }
            each = []
            for field in refusable:
                site = sites.get(field)
                if site is None:
                    raise SystemExit(
                        f"{source.name}: {name}.{field} is a Field, and its node records it at no "
                        "leaf this can read (`Node::leaf(\"site\", field(&self.{field}, ..))`)"
                    )
                refused = [
                    row for row in rows
                    if row[0] in cases
                    and row[3].rsplit("/", 1)[-1] == site
                    and row[4].startswith('Err(Unavailable({call: ')
                ]
                # A row of every case names the call and no site: it refuses the leaf of that name.
                once = [
                    row for row in rows
                    if row[0] == EVERY_CASE
                    and row[4] in (unavailable(site), unavailable(site.removesuffix("_is_the_cases")))
                ]
                refused += once
                each.append(
                    {
                        "field": field,
                        "site": site,
                        "rows": len(refused),
                        "every_venue": len([row for row in refused if row[1] == "*"]),
                        "cases": len(cases) if once else len({row[0] for row in refused}),
                    }
                )
            out.append(
                {"type": name, "file": source.name, "fields": len(fields), "refusable": each}
            )
    return out


# --------------------------------------------------------------------------------------------
# The join


def uncredited(families: dict[str, dict], credited: set[str]) -> list[str]:
    """The case modules Metal ran cases of that this derivation credits with no item.

    Such a module reaches the side by a way the reading does not follow, so every item it alone
    reaches reads as exercised by nobody. A module says why it has none in its recordings: each of
    its answers is carried from elsewhere, or is of a call Metal never returned from.
    """
    return sorted(module for module, f in families.items() if f["ran"] and module not in credited)


def inventory():
    """Everything the document states, derived."""
    api = metal_leg.Api.read(API)
    rows = sdk_rows()
    index = item_index(rows)
    enums = crate_enums()
    gates = gate_enums(enums)
    files = leg_files()
    leg = metal_leg.read_leg(api, SRC, files, gates)
    if leg.mistyped:
        raise SystemExit(
            "a receiver typed to something that does not bind the selector sent to it, which is a "
            "bug in metal_leg.py rather than a Metal call:\n"
            + "\n".join(f"  {f}::{fn} sent {rust} to {ty}" for f, fn, rust, ty in sorted(set(leg.mistyped)))
        )
    keyed, unlisted = sdk_keyed(leg, index, api)
    listed = {row["name"] for row in rows if row["status"] == "I"}
    credited = {(call.file, call.function, call.rust) for call in leg.calls if id(call) in keyed}
    leg.private = [site for site in leg.private if site[:3] not in credited]
    hidden = sorted({sel for _, _, _, sel in leg.private if sel in listed})
    if hidden:
        raise SystemExit(
            "a hand-sent selector `objc2-metal` binds no name for is an implemented row of the "
            "coverage map, so the suite exercises an item this document can credit to nothing. "
            "Give the receiver a type the crate binds, or the map's row a container this can "
            "resolve:\n" + "\n".join(f"  {sel}" for sel in hidden)
        )
    selves = self_named(rows)
    frees = free_functions(rows)
    messaged = messaged_rows(leg, api, selves)
    side = side_methods()
    for method, called in provided_calls(side).items():
        leg.calls_function.setdefault(method, set()).update(called)
    constructors = variant_constructors(enums)
    families = case_families(side, enums, constructors)
    records = recordings(families)

    # The call graph, from each `Side` method the Metal leg implements.
    entries = {fn for fn in leg.calls_function} | {call.function for call in leg.calls}
    gated = gated_items(leg, entries & set(side), keyed, messaged, frees)

    # An item to the families that reach it, and how.
    by_item: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for module, family in families.items():
        if not family["ran"]:
            # Nothing of this module's Metal is ever executed.
            continue
        for method in family["calls"]:
            for item, gates in gated.get(method, {}).items():
                if any(gate <= family["variants"] for gate in gates):
                    by_item[item][module].add(method)

    for item in made_with_the_side(frees):
        for module, family in families.items():
            # A module the walk credits nothing is the next check's to name.
            if family["ran"] and any(module in modules for modules in by_item.values()):
                by_item[item][module].add("new")

    unseen = uncredited(families, {module for modules in by_item.values() for module in modules})
    if unseen:
        raise SystemExit(
            f"{len(unseen)} case module(s) whose cases Metal ran are credited with no Metal item, so "
            "the reading does not follow how they reach the side. A module that calls it through a "
            "type of the suite's own needs that type in SHARED_RUNS:\n"
            + "\n".join(f"  cases/{module}.rs" for module in unseen)
        )

    # Calls the leg makes that no family was found to reach: a call site this cannot attribute.
    reached = {item for method in gated.values() for item in method}
    called = (
        set(keyed.values())
        | {item for items in messaged.values() for item in items}
        | {frees[callee] for callees in leg.calls_function.values() for callee in callees if callee in frees}
    )
    # The second axis. A module no answer of which Metal ran puts no value to Metal, which is the
    # same gate the items axis applies to a call.
    space = option_space.inventory(
        ROOT, {module for module, family in families.items() if family["ran"]}
    )
    return {
        "rows": rows,
        "index": index,
        "api": api,
        "leg": leg,
        "side": side,
        "families": families,
        "records": records,
        "gated": gated,
        "by_item": by_item,
        "called": sorted(called),
        "unattributed": sorted(called - set(by_item)),
        "unreachable": sorted(called - reached),
        "keyed": keyed,
        "selves": selves,
        "frees": frees,
        "messaged": messaged,
        # One the suite sends by hand all the same is reached.
        "unbound": [key for key in unbound(rows, index, api) if key not in called],
        "unlisted": unlisted,
        "field_facts": field_facts(families),
        "option_space": space,
        "library": intrinsics.inventory(ROOT, space["library"]),
    }


def unheld(data) -> list[str]:
    """Every implemented item, every value and every function of the compiler's library that has
    neither a case nor a word.

    An item needs a case whose Metal leg calls it, a value one that compares it and a function one
    whose shaders call it. Anything else needs a row of `words.tsv`, so an item newly implemented or
    a value or a function of a new SDK cannot sit in the document unread. A value that only a shared source of the suite names needs one too, which
    says whose case it is.
    """
    space = data["option_space"]
    implemented = {
        (row["container"], row["name"]) for row in data["rows"] if row["status"] == "I"
    }
    for container, name in space["items"]:
        if (container, name) not in implemented:
            raise SystemExit(
                f"words.tsv names {name} of {container}, which is neither a value of a type listed "
                "here nor an implemented item"
            )
        if (container, name) in data["by_item"]:
            raise SystemExit(
                f"words.tsv says no case can hold {name} of {container}, but a case calls it -- "
                "delete the row, or correct what the case claims"
            )
    reached = set(data["by_item"]) | set(data["unbound"]) | set(space["items"])
    return [f"{c}: {n}" for c, n in sorted(implemented - reached)] + [
        f"{row['metal']}: {name}"
        for row in space["rows"]
        for name in (*row["missing"], *row["shared"])
    ] + [f"air: {name} ({data['library']['names'][name]})" for name in data["library"]["left"]]


# --------------------------------------------------------------------------------------------
# The document


def _container(name: str) -> str:
    """A container's name as the document prints it; the map leaves a free function's empty."""
    return f"`{name}`" if name else "the header's free functions"


def families_line(modules: dict[str, set[str]]) -> str:
    """The families that reach an item, as the document prints them: every name of up to eight, and
    of more their number and the first four."""
    names = [f"`{module}`" for module in sorted(modules)]
    return ", ".join(names) if len(names) <= 8 else f"{len(names)}: {', '.join(names[:4])}…"


def names_line(names: list[str]) -> str:
    """Enumerator names as the document prints them."""
    return ", ".join(f"`{name}`" for name in names)


def write_words(w, words, spelled, of) -> None:
    """The rows of `words.tsv` in `words`, those of one type, word and reason together: `of` holds
    how many values each type has, where the rows are values."""
    by_reason: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for (metal, name), row in sorted(words.items()):
        by_reason[(metal, *row)].append(name)
    for (metal, word, why, finding), named in sorted(by_reason.items()):
        many = f", {len(named)} of {of[metal]}" if of else ""
        w(f"- **{spelled(metal)}**{many}, `{word}`: {why}." if spelled(metal) else f"- `{word}`: {why}.")
        held = "" if finding == "-" else f" (`{finding}`)"
        w("  " + ", ".join(f"`{name}`" for name in named) + held)
    w("")


def write_option_space(w, space) -> None:
    """The second axis: of each Metal enum's and option set's values, which the suite compared."""
    rows = space["rows"]
    # The Metal types the suite spells through its own enums, which is the count behind the fifth
    # shape read below: a floor nobody can see in a case, so the document says how wide it is.
    spelled = {
        metal
        for held in space["vocabulary"].values()
        for values in held.values()
        for metal, _ in values
    }
    values = sum(len(row["values"]) for row in rows)
    compared = sum(len(row["compared"]) for row in rows)
    settled = sum(len(row["settled"]) for row in rows)
    reachable = values - settled

    w("## By option space, which is depth rather than reach")
    w("")
    w(
        "The axis above counts a Metal **item** as exercised where one call of it ran. A selector "
        "that takes an enum therefore counts whatever value reached it, so that axis says nothing "
        "about how much of an enum the suite ever put to Metal. This one does, over the values "
        "themselves."
    )
    w("")
    w(
        "The denominator is generated, never written here: "
        "`crates/metal2vulkan/src/metal/generated.rs` and the front end's hold every enumerator "
        "name and ordinal `scripts/regen-metal-enums/` extracts from the SDK's Metal headers, and "
        "`scripts/conformance-coverage/metal_enumerators.tsv` holds the same for the Metal types "
        "this tree declares by hand instead, which have no generated Rust. A Metal type neither "
        "covers has **no denominator here** and is listed apart, below."
    )
    w("")
    w("A value is **compared** where either of two things holds, which are different claims:")
    w("")
    w(
        "- **answered** — the enumerator's name is in what a site of a committed recording "
        "**observed**, in an answer Metal **ran**. Metal named the value back at a site the "
        "comparison reads, so the value is in the compared text itself."
    )
    site = sum(len(row["at_a_site"]) for row in rows)
    w(
        f"- **at a site** — the enumerator's name is a committed recording's site **name**, and "
        f"in nothing that site observed: {site} of them. The comparison pairs sites by name, so "
        "the value is in the compared text and the case did put it to Metal — but the name is the "
        "**case's** label for the site, so it is no evidence that Metal said the value. It is its "
        "own column for that reason: read together with *answered* it reads as Metal having "
        "named back values that a case spelled itself, which for `MTLPixelFormat` is most of "
        "them."
    )
    w(
        "- **in effect** — a case module's own text names the value, and that module has at least "
        "one case whose recording is a Metal run. Metal's recorded answer was taken with the "
        "value in effect, so what is compared is Metal's behaviour **under** it, even where no "
        "site reads it back. A blend factor is this and not the first: what the recording holds is "
        "the texels Metal blended with it."
    )
    w("")
    w("What this axis cannot see, measured rather than asserted:")
    w("")
    w(
        "- **A value Metal answers as a bare ordinal.** A transcript holds a `uint`, and nothing "
        "in it says which enum the number belongs to, so only a site that records the enumerator's "
        "**name** is read. The *answered* column is a floor by every site that records an ordinal "
        "instead."
    )
    w(
        "- **A spelling of a value this derivation does not read.** Both numerators read names, "
        "and a name written in a shape the reading does not cover is counted nowhere and looks "
        "exactly like a value no case reaches. Five shapes are read: a variant beside its type, "
        "`objc2`'s own spelling, a renaming `use`, a braced `use` whose variants the module then "
        "writes bare, and a variant of the suite's **own vocabulary** whose declaration names the "
        "Metal enumerator it spells (`Storage::Private` is `MTLStorageModePrivate`). A sixth "
        "shape would be invisible the same way, so every count here is a floor by that unknown — "
        "and all three shapes found so far were caught by someone checking a count against the "
        "code, not by this derivation, so the unknown is not small on the evidence."
    )
    w(
        "- **A value the suite reaches through a shared function that chooses.** The suite's own "
        "enums are read, and so are its **tables**: a shared constant, or a function of no "
        "argument, whose text names values (`heap_query`'s `CACHE_MODES` and `purgeable_pairs()`), "
        "which a case that names it puts to Metal whole. A shared function that takes an argument "
        "chooses among the values it names, so no case is credited with one, and such a value "
        "reads as *shared only* below."
    )
    w(
        "- **A value a case states as a raw ordinal.** A case may hand the Metal leg an enum's "
        "ordinal as a number — a sweep over `0..n` rather than over named variants — and no "
        "reading of the text can say which value a computed number is. So *in effect*, and the "
        "*stated* column of the hand-modelled table below, are floors by every sweep written that "
        "way: a type they report short of its values may in fact be swept exhaustively, and the "
        "case is what says so. Read the case before taking a row of the work list as work."
    )
    w(
        "- **Which case put a value in effect.** The unit is the case module, as it is for the "
        "items axis: a value named anywhere in a module whose cases include a Metal run counts for "
        "that module, even where one of its cases names it and the rest do not."
    )
    w(
        f"- **A value a case holds and its module does not name** — {len(space['by_case'])} of them. "
        "A shared source names it, or Metal answers it as a code; which case holds it is not a "
        "property of the text, so a row of `words.tsv` says it, and it has its own column."
    )
    w(
        "- **The types a shader spells.** A `char3` attribute, a buffer of `packed_half2`s or an "
        "array of depth cubes is no value of an enumeration and in no column. The rows of "
        "`fixture-kernels.jsonl` and `fixture-draws.jsonl` name the shaders that hold them."
    )
    w(
        "- **Combinations.** Every column here is per value. A type whose values are all compared "
        "says nothing about the pairs and triples of them, which is where most of the behaviour "
        "an implementation can get wrong lives."
    )
    w(
        "- **Metal's API validation is excluded.** Its complaints name enumerators, and the suite "
        "records that leg and never compares it, so reading it would count Apple's prose as a "
        "comparison. So are the cost and timing tables: a site name there is what was measured, "
        "not an answer that was compared."
    )
    w(
        "- **A `#[cfg(test)]` item is excluded.** One of the suite's unit tests names four blend "
        "factors to assert that no case uses them; counting those would have this report the "
        "opposite of what the code says."
    )
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| Metal enums and option sets with a generated value list | {len(rows)} |")
    w(f"| their values | {values} |")
    w(f"| of those, no case can hold: each has its word, below | {settled} |")
    w(f"| so reachable by some case | {reachable} |")
    w(f"| values compared | {compared} |")
    w(f"| share of the reachable compared | {100.0 * compared / reachable:.0f}% |")
    w(
        "| of the types above, those the suite also spells through its own vocabulary "
        f"| {len(spelled)} |"
    )
    w(f"| types no value of which is compared | {sum(1 for r in rows if not r['compared'])} |")
    w("")
    largest = sorted(rows, key=lambda r: -len(r["values"]))[:4]
    w(
        "The share is weakly informative on its own: "
        + ", ".join(f"`{row['metal']}`" for row in largest)
        + f" hold {sum(len(row['values']) for row in largest)} of the {values} values between "
        "them, so an aggregate over types this uneven is mostly theirs. The per-type table is the "
        "one to read."
    )
    w("")
    w(
        "### Depth by type"
    )
    w("")
    w(
        "The types with a value no case holds come first. *answered*, *at a site* and *in effect* "
        "overlap; *compared* is their union with *by its row*, the values a case holds and "
        "its module does not name."
    )
    w("")
    w(
        "| Metal type | values | compared | answered | at a site | in effect | by its row | "
        "with a word |"
    )
    w("|---|---|---|---|---|---|---|---|")
    for row in sorted(rows, key=lambda r: (-len(r["settled"]), r["metal"])):
        w(
            f"| `{row['metal']}` | {len(row['values'])} | {len(row['compared'])} | "
            f"{len(row['answered'])} | {len(row['at_a_site'])} | {len(row['in_effect'])} | "
            f"{len(row['by_case'])} | {len(row['settled'])} |"
        )
    w("")
    if settled:
        w("### The values no case can hold")
        w("")
        w(
            "Counted apart from the gap above, because a gap is work and these are not. Each has a "
            "row in `scripts/conformance-coverage/words.tsv`, with why and the case module that "
            "holds the finding, and one of five words:"
        )
        w("")
        for word, said in option_space.WHY.items():
            w(f"- `{word}`: {said}.")
        w("")
        w(
            "This document is not written while a value has neither a case nor a row, nor while a "
            "row names a value some case compared or its type does not have. So a value of a new "
            "SDK stops the generator until it has one or the other."
        )
        w("")
        write_words(
            w,
            space["unreachable"],
            lambda metal: f"`{metal}`",
            {row["metal"]: len(row["values"]) for row in rows},
        )
    unreadable = [row for row in rows if row["named_no_value"]]
    if unreadable:
        w("### Types a case is about, whose values this axis cannot read")
        w("")
        w(
            "The raw-ordinal limit above as a work list rather than a sentence. Each row is a type "
            "whose name a recorded case module uses and **none of whose values that module states "
            "by name**: a sweep written `for bits in 0..8` reads exactly this way, and so does a "
            "module that only mentions the type in passing. So a row is a question for the case, "
            "never a verdict on it -- the module may put every value of the type to Metal, and "
            "this axis would still count none of them."
        )
        w("")
        w(
            "It names the type and the module, and no value: which value a computed number is is "
            "not a property of the text, and a rule that answered it would be inventing the "
            "answer. Closing a row means the case stating its values by name, or a transcript site "
            "recording the enumerator beside the ordinal it already stores."
        )
        w("")
        w("| Metal type | values | compared | modules naming it that state no value |")
        w("|---|---|---|---|")
        for row in sorted(
            unreadable, key=lambda r: (len(r["compared"]), -len(r["values"]), r["metal"])
        ):
            modules = ", ".join(f"`{m}`" for m in row["named_no_value"])
            w(
                f"| `{row['metal']}` | {len(row['values'])} | {len(row['compared'])} | "
                f"{modules} |"
            )
        w("")

    if space["by_case"]:
        w("### The values a case holds and its module does not name")
        w("")
        w(
            "No case module names them, so no reading of the text finds whose they are: a row of "
            "`words.tsv` with the word `case` names the module."
        )
        w("")
        write_words(
            w,
            space["by_case"],
            lambda metal: f"`{metal}`",
            {row["metal"]: len(row["values"]) for row in rows},
        )
    w("### Metal types with no generated value list")
    w("")
    w(
        "These the tree models by hand: a Rust item whose own doc comment opens by naming a Metal "
        "type, and whose shape is a closed enum or a newtype over one integer. The tree declares "
        "them itself because the compile-and-plan layer never reads them, and that stays — but a "
        "declaration measured against itself is no measurement, so "
        "`scripts/regen-metal-enums/`'s `TABLE_ONLY` list generates "
        "`scripts/conformance-coverage/metal_enumerators.tsv`, the SDK's own values for them, and "
        "every type it covers is in the per-type table above with a real denominator. What is left "
        "here is what the table does not cover."
    )
    w("")
    w(
        "For a row here **this axis has no denominator**: *declared* is our own sources' variant "
        "count rather than the SDK's — a newtype option set declares none — and there is no "
        "*answered* column, because a recording names a value by its Metal enumerator and this has "
        "no list of those names to match against."
    )
    w("")
    w(
        f"{len(space['by_hand'])} are left, and the list is a floor: a type the tree models "
        "without saying so on the item lands in neither table, and so is nowhere in this axis at "
        "all."
    )
    w("")
    w("| Metal type | the tree's type | declared | stated by a recorded case | shared only |")
    w("|---|---|---|---|---|")
    for row in space["by_hand"]:
        w(
            f"| `{row['metal']}` | `{row['rust']}` | {len(row['declared']) or '— a bit set'} | "
            f"{len(row['stated'])} | {len(row['shared'])} |"
        )
    w("")


def write_library(w, library) -> None:
    """The third axis: of the functions the shading language's overloads call, which a case runs."""
    names, held, words = library["names"], library["held"], library["words"]
    w("## The shading language's functions")
    w("")
    w(
        "The compiler gives most overloads of a function a function of its library of their own: "
        "`gather` of a `texture2d<ulong>` is `air.gather_texture_2d.u.v4i64`, whatever the others "
        "are, and a case that runs one overload says nothing of the next. So this axis counts those "
        "names. `scripts/conformance-coverage/metal_intrinsics.tsv` holds every name an overload in "
        "the toolchain's headers of the standard library calls, and a case holds the names its "
        "shaders reach in the fixtures' committed AIR. It leaves out ray tracing, tensors, "
        "imageblocks, mesh functions, commands a kernel encodes, function tables and logs, and "
        "cases whose shaders are made as they run or are OpenCL C."
    )
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| functions the overloads call | {len(names)} |")
    w(f"| of those, run by a case that Metal ran | {len(held)} |")
    w(f"| of those, held by no case: each has its word, below | {len(words)} |")
    w("")
    fences = [n for n in held if n.startswith(("air.atomic.fence", "air.fence_texture"))]
    w(
        f"{len(fences)} of those run are the fences, `air.atomic.fence` and `air.fence_texture_*`: a "
        "case that runs one shows that it translates and runs, and no more. A fence only orders what "
        "threads see of each other's memory, and the cases' answers on llvmpipe are the same with "
        "each fence left out."
    )
    w("")
    if words:
        w(
            "Each of these has a row in `scripts/conformance-coverage/words.tsv`: one of the five "
            "words above, or `gap`, for one the translator refuses by its name. This document is not "
            "written while a name has neither a case nor a row, nor while a row names one a case "
            "runs, so the functions of a new SDK show themselves."
        )
        w("")
        write_words(
            w,
            {(option_space.LIBRARY, name): row for name, row in words.items()},
            lambda _: "",
            None,
        )


def write(data) -> str:
    """The document's text."""
    rows, index, api, leg = data["rows"], data["index"], data["api"], data["leg"]
    families, records, by_item = data["families"], data["records"], data["by_item"]
    # One row per `(container, name)`, not one per row of the map: it holds
    # `MTLRasterizationRateLayerDescriptor` twice, once as a class and once as a category on it,
    # and every number here is over keys. Counting the rows instead states a denominator the
    # numerator cannot reach, and `item_index` resolves a call to the later row anyway.
    implemented = list(
        {
            (row["container"], row["name"]): row for row in rows if row["status"] == "I"
        }.values()
    )
    keys = {(row["container"], row["name"]) for row in implemented}
    worded = data["option_space"]["items"]
    unreachable = set(data["unbound"]) | set(worded)
    exercised = {key for key in by_item if key in keys}
    # Reached only by families our side answers nothing of: Metal's answer is recorded and nothing is
    # compared with it.
    silent = {
        module
        for module, family in families.items()
        if family["ran"] and len(family["refused"]) == len(family["ran"])
    }
    refused = {key for key in exercised if by_item[key].keys() <= silent}
    cases_of = defaultdict(list)
    for record in records:
        cases_of[record["module"]].append(record)

    out: list[str] = []
    w = out.append
    w("# Metal conformance coverage")
    w("")
    w(
        "Generated by `scripts/conformance-coverage/coverage.py` from the suite's own sources and "
        "its committed recordings. Do not edit this file; change the sources or the suite and run "
        "the script."
    )
    w("")
    w(
        "This is not [METAL-COVERAGE.md](METAL-COVERAGE.md), which says what we **implement**. "
        "This says what the conformance suite **compares against Metal**. An item counts as "
        "*exercised* here only where a case's native Metal leg calls it; a case's Metal answer is "
        "a recorded fact only where the recording is committed. The two claims are different "
        "sizes, and only the second is conformance."
    )
    w("")
    w(
        "It says it along **two axes**, because either one alone reads as more than it is. The "
        "**items** axis is reach: one call of a selector is enough, so a selector that takes an "
        "enum counts as exercised whatever value reached it. The **option space** axis is depth: "
        "of each Metal enum's and option set's values, which ones the suite compared. A high "
        "number on the first and a low one on the second is what a suite that touches everything "
        "shallowly looks like."
    )
    w("")
    w(
        "Both are **per value**, which is the limit the suite's own blind spot sits in: a side can "
        "be right about every value of two types alone and wrong about a cell of the two together. "
        "No number here is about interactions."
    )
    w("")

    w("## What this measures, and what it cannot")
    w("")
    w(
        "The suite reaches Metal through `objc2-metal`, whose Rust name for a binding is the "
        "selector with each `:` written `_`. So a call site names its selector outright, and the "
        "derivation resolves the **receiver's type** by following what made it — a class's "
        "constructor, a getter whose answer `objc2_metal.tsv` records, a field of the side's own "
        "struct, a parameter's declared type — and then walks that type's supertypes to the "
        "container the SDK declares the item on. A message to a class, written "
        "`MTLType::selector(..)`, names its own receiver and needs no typing."
    )
    w("")
    w("Its limits, measured rather than asserted:")
    w("")
    sites = len(leg.calls)
    typed = len(data["keyed"])
    w(
        f"- **{typed} of {sites} call sites** in the Metal leg resolve to an item of the SDK. "
        f"{len(leg.by_uniqueness)} of those resolve because only one type in `objc2-metal` binds "
        "the name at all, so no typing was needed."
    )
    w(
        f"- **{len(leg.foreign)} call sites send a selector `objc2-metal` binds on no Metal type "
        "at all**, so they are an item of no Metal container and there is no count for them to "
        "cost: " + ", ".join(f"`{rust}`" for rust in sorted({r for _, _, r, _ in leg.foreign}))
        + ", which are `NSObject`'s."
    )
    w(
        f"- **{len(leg.private)} call sites send a selector by hand that `objc2-metal` binds no "
        "name for**, which is why they are sent with `msg_send!` rather than called. The crate "
        "names no container for such a selector, so no receiver typing can reach one and no item "
        "here is credited: "
        + ", ".join(f"`{sel}`" for sel in sorted({s for _, _, _, s in leg.private}))
        + ". None of them is an implemented row of the coverage map — the generator fails rather "
        "than writing this document if one is, because that would be an item the suite exercises "
        "and nothing counts."
    )
    # The sites that DO cost something, stated in items rather than selector names. Listing the
    # selector names alone -- which this did until 2026-10-24 -- hides exactly what a reader wants:
    # eight items of one family read as uncalled while the leg demonstrably called them, and the
    # document said only that some selectors were ambiguous.
    #
    # The careful part is the bound. An untyped site sent its selector to ONE receiver, so one of
    # the items binding that name is exercised -- but where another call site already credits one
    # of them, that may be the one, and the site proves nothing. What proves something is a
    # selector NONE of whose candidates anything else credits: then whichever type received it,
    # an item that reads here as uncalled was called. Candidates of different selectors are
    # disjoint, so each such selector contributes at least one.
    credited = set(data["called"])
    candidates: dict[str, set[tuple[str, str]]] = {}
    for _, _, rust, _ in leg.unresolved:
        if rust not in candidates:
            candidates[rust] = {
                item
                for ty in api.receivers(rust)
                if (item := api.binds(ty, rust)) and item in keys
            }
    blind = {rust: items for rust, items in candidates.items() if items and not items & credited}
    hidden = sorted({item for items in blind.values() for item in items})
    head = (
        f"- **{len(leg.unresolved)} call sites resolve to no item although some Metal type binds "
        "the selector**: an instance send whose receiver this could not type, a message to a "
        "class that does not bind the name sent to it, or a selector sent by hand to a receiver "
        "whose Rust type is a **supertype** of the one that binds it — which is often why it is "
        "sent by hand, since `objc2` casts between two protocol objects nowhere. Each sent its "
        "selector to exactly one receiver, so each exercised one item; which one is what the "
        "typing could not say."
    )
    if blind:
        w(
            head + f" {len(blind)} of the selectors they send are bound only by items **nothing "
            "else credits**, so whichever type received those calls, an item that reads below as "
            f"not exercised was exercised: at least {len(blind)} of the {len(hidden)} candidates "
            "listed here, and at most all of them."
        )
        for item in hidden:
            w(f"  - `{item[0]}`'s `{item[1]}`")
        w(
            "  So every per-item count below is a **floor**, by at least these. To close one, "
            + ADVICE
        )
    else:
        w(
            head + " **Every one of their selectors is bound by at least one item some other call "
            "site credits**, so none of these sites proves an item is missing from the count. That "
            "is not a proof that the count is complete: such a site may have sent its selector to "
            "a type other than the credited one, and this cannot tell. To rule it out, " + ADVICE
        )
    w(
        "- **0 call sites typed to a receiver that does not bind the selector sent to it.** The "
        "generator fails rather than writing this document if any does, which is what keeps the "
        "typing from quietly counting the wrong item."
    )
    selves, frees = data["selves"], data["frees"]
    w(
        f"- **{len(selves)} of the map's implemented rows are a container's own**: the `class`, "
        "`protocol` and `category` rows, whose name is the container's and not a selector's. No "
        "call site can resolve to one, because `objc2-metal` binds no selector by that name, so "
        "these are credited by the suite **messaging** the type instead — a call whose receiver is "
        "the container or a subtype of it — under the same gate and the same family attribution as "
        "the selector it sends."
    )
    w(
        f"- **{len(frees)} are the header's free functions**, which no container declares. "
        "`objc2-metal` binds these as Rust functions, so the receiver typing never sees one; the "
        "leg calls such a function by its own C name and the walk reads it as an edge of the call "
        "graph. An inline maker of a plain struct (`MTLClearColorMake`) it does not bind: the leg "
        "writes the struct's literal, which is all the maker does, and that is read as the call."
    )
    unreach = data["unbound"]
    w(
        f"- **{len(unreach)} implemented items `objc2-metal` binds no name for at all**, so no "
        "case can call them whatever it is authored to do. They are counted apart from the gap "
        "below rather than folded into it, because a gap is work and these are not:"
    )
    for container, name in unreach:
        w(f"  - {_container(container)}'s `{name}`")
    w(
        "- The unit a call is attributed to is the **case module**, not the case: a module's cases "
        "share one `run`, so which of them encodes which step is not a property of the text. "
        "Where a module holds one case the two are the same."
    )
    w(
        "- **No verdict is recorded here.** A verdict is what a replay on one venue measured, and "
        "a number like that in a generated document is a journal entry that rots. What is durable, "
        "and is here, is whether a case compares **exactly**: the allowances a module declares, "
        "and the rows of the suite's ledger."
    )
    w("")

    w("## The headline")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| implemented Metal items | {len(implemented)} |")
    w(f"| of those, unreachable: `objc2-metal` binds no name for them | {len(data['unbound'])} |")
    w(f"| of those, no case can hold: each has its word, below | {len(worded)} |")
    w(f"| so reachable by some case | {len(keys) - len(unreachable)} |")
    w(f"| of the reachable, exercised by the suite's Metal leg | {len(exercised)} |")
    w(f"| of the reachable, not exercised | {len(keys) - len(unreachable) - len(exercised)} |")
    share = 100.0 * len(exercised) / (len(keys) - len(unreachable))
    w(f"| share of the reachable exercised | {share:.0f}% |")
    w(
        f"| of those exercised, compared: our side answers some case of a family that reaches it | "
        f"{len(exercised) - len(refused)} |"
    )
    w(
        f"| of those exercised, recorded and refused by our side in every such case | "
        f"{len(refused)} |"
    )
    loose = {
        key
        for key in exercised
        if any(families[module]["allowances"] for module in by_item[key])
    }
    w(f"| of those exercised, no case reaching it loosens anything | {len(exercised) - len(loose)} |")
    w(f"| of those exercised, a case reaching it loosens some site | {len(loose)} |")
    w(f"| case modules | {len(families)} |")
    w(f"| committed recordings | {len(records)} |")
    w(
        f"| of those, our side answers nothing of the case on any venue | "
        f"{sum(len(family['refused']) for family in families.values())} |"
    )
    w(
        f"| distinct SDK items the Metal leg reaches, of any status | {len(data['called'])} |"
    )
    w(
        f"| of those, reached only where this cannot name the family | "
        f"{len(data['unattributed'])} |"
    )
    w("")
    w(
        "A tolerance names a **site of a transcript**, not an item, so the two rows of cases that "
        "loosen nothing and something are read as written: a case that loosens one site of its own "
        "transcript may compare every other field of it exactly, and this derivation cannot tell "
        "which of a case's fields came from which Metal call. Where the distinction matters, read "
        "the case."
    )
    w("")
    w(
        "*Exercised* and *recorded* are one number here, not two, and deliberately: a case is "
        "credited with exercising an item only through its cases whose answer record mode took by "
        "**running** Metal, and such a case has a committed recording by construction. A case that "
        "carries an answer, or whose call Metal never returned from, runs no native leg and "
        "exercises nothing, however much Metal its code names."
    )
    w("")
    w(
        "*Exercised* and *compared* are two numbers. A case whose first step our side refuses on "
        "every venue, or of which it refuses every site that holds an answer of Metal's, holds "
        "Metal's answer and compares nothing with it: the ledger "
        "(`crates/metal2vulkan-conformance/known-gaps-rt.tsv`) names the refusal. A case refused "
        "at a later step counts as compared, for the steps before it."
    )
    w("")
    w("## Exercised, and refused by our side")
    w("")
    w(
        "The items every case that reaches them records and our side answers nothing of. Metal's "
        "answer is in the tree for the day the runtime answers the call."
    )
    w("")
    w("| container | items | families |")
    w("|---|---|---|")
    for container in sorted({key[0] for key in refused}):
        here = sorted(key for key in refused if key[0] == container)
        reach = {module: set() for key in here for module in by_item[key]}
        names = ", ".join(f"`{name}`" for _, name in here)
        w(f"| {_container(container)} | {names} | {families_line(reach)} |")
    w("")

    if worded:
        w("## The items no case can hold")
        w("")
        w(
            "Each has a row in `scripts/conformance-coverage/words.tsv`, with one of the five words "
            "listed under the values below. This document is not written while an implemented item "
            "has neither a case nor a row, nor while a row names an item a case calls."
        )
        w("")
        write_words(w, worded, _container, None)

    write_option_space(w, data["option_space"])
    write_library(w, data["library"])

    w("## By container")
    w("")
    w(
        "Every container with an implemented item, by how much of it the suite reaches. *held "
        "out* is the container's share of the items above that no binding names or that have a word, out of "
        "*unexercised* so each ratio reads as what authoring could close."
    )
    w("")
    w("| container | implemented | held out | exercised | unexercised | families |")
    w("|---|---|---|---|---|---|")
    by_container: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in implemented:
        by_container[row["container"]].append(row)
    def container_left(container: str) -> int:
        return sum(
            1
            for row in by_container[container]
            if (row["container"], row["name"]) not in exercised
            and (row["container"], row["name"]) not in unreachable
        )
    order = sorted(by_container, key=lambda c: (-container_left(c), c))
    for container in order:
        rows_here = by_container[container]
        hit = {key for key in exercised if key[0] == container}
        blocked = sum(1 for key in unreachable if key[0] == container)
        modules = sorted({m for key in hit for m in by_item[key]})
        w(
            f"| {_container(container)} | {len(rows_here)} | {blocked} | {len(hit)} | "
            f"{container_left(container)} | "
            + (", ".join(f"`{m}`" for m in modules[:4]) + ("…" if len(modules) > 4 else ""))
            + " |"
        )
    w("")

    w("## By header, which is the family of behaviour")
    w("")
    w(
        "A container is one Objective-C type; the SDK header it sits in is the family of Metal "
        "behaviour. This is the table to pick a batch from: a header with nothing exercised is a "
        "family the suite says nothing about, and the rest are ordered by how much of each is left."
    )
    w("")
    w("| header | implemented | exercised | unexercised |")
    w("|---|---|---|---|")
    by_header: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in implemented:
        by_header[row["header"]].append(row)
    def left(header: str) -> int:
        return sum(
            1
            for row in by_header[header]
            if (row["container"], row["name"]) not in exercised
            and (row["container"], row["name"]) not in unreachable
        )
    for header in sorted(by_header, key=lambda h: (-left(h), h)):
        hit = len(by_header[header]) - left(header)
        w(f"| `{header}` | {len(by_header[header])} | {hit} | {left(header)} |")
    w("")
    empty = [h for h in sorted(by_header) if left(h) == len(by_header[h])]
    w(
        f"{len(empty)} of {len(by_header)} headers have no exercised item at all, "
        f"{sum(len(by_header[h]) for h in empty)} implemented items between them: "
        + ", ".join(f"`{h}`" for h in empty)
        + "."
    )
    w("")

    w("## Containers with no case at all")
    w("")
    w(
        "An implemented container no case's Metal leg touches. These are the families of Metal "
        "behaviour the suite says nothing about."
    )
    w("")
    w("| container | implemented items | header |")
    w("|---|---|---|")
    untouched = [c for c in sorted(by_container) if not any(k[0] == c for k in exercised)]
    for container in untouched:
        header = by_container[container][0]["header"]
        w(f"| {_container(container)} | {len(by_container[container])} | `{header}` |")
    w("")
    w(f"{len(untouched)} containers, {sum(len(by_container[c]) for c in untouched)} implemented items.")
    w("")

    w("## The suite's shape")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| case modules | {len(families)} |")
    w(f"| committed recordings | {len(records)} |")
    runs = sorted(record["runs"] for record in records)
    w(f"| recorded runs behind a case, median | {runs[len(runs) // 2]} |")
    w(f"| recorded runs, least and most | {runs[0]} and {runs[-1]} |")
    w(f"| cases whose recording holds more than one outcome | {sum(1 for r in records if r['outcomes'] > 1)} |")
    w(f"| cases running a committed shader fixture | {sum(1 for r in records if r['shaders'])} |")
    provenance = Counter(kind for record in records for kind in record["provenance"])
    for kind, count in provenance.most_common():
        w(f"| cases whose Metal answer is `{kind}` | {count} |")
    w(f"| modules that loosen a measured value | {sum(1 for f in families.values() if f['allowances'])} |")
    w(f"| tolerances in all | {sum(f['allowances'] for f in families.values())} |")
    w(f"| modules declaring a notice (loosening no value) | {sum(1 for f in families.values() if f['declarations'])} |")
    loosenings = Counter(k for f in families.values() for k in f["loosenings"])
    w(f"| loosenings used | {', '.join(f'`{k}`' for k, _ in loosenings.most_common()) or 'none'} |")
    justs = Counter(k for f in families.values() for k in f["justifications"])
    w(f"| justifications named | {', '.join(f'`{k}`' for k, _ in justs.most_common()) or 'none'} |")
    carried = sorted(module for module, f in families.items() if f["cases"] and not f["ran"])
    w(
        f"| modules credited with no item, as no answer of theirs is a run of the suite's | "
        f"{names_line(carried) or 'none'} |"
    )
    w(f"| modules forbidding a re-record | {sum(1 for f in families.values() if f['carried_only'])} |")
    w(f"| `Side` methods (the suite's whole device vocabulary) | {len(data['side'])} |")
    w(f"| `Side` methods the Metal leg reaches an SDK item through | {sum(1 for m in data['gated'] if data['gated'][m])} |")
    per_case = sorted(
        len({key for key in by_item if module in by_item[key]})
        for record in records
        for module in [record["module"]]
    )
    w(f"| SDK items a case's Metal leg reaches, median | {per_case[len(per_case) // 2]} |")
    w(f"| the same, least and most | {per_case[0]} and {per_case[-1]} |")
    w(f"| Metal call sites in the leg | {len(leg.calls)} |")
    w(f"| distinct selectors the leg sends | {len({c.rust for c in leg.calls})} |")
    w(f"| of those, resolved to an item of the coverage map | {len({c.rust for c in leg.calls if id(c) in data['keyed']})} |")
    chips = Counter(chip for record in records for chip in record["chips"])
    w(f"| oracles the recordings name | {', '.join(f'`{c}` ×{n}' for c, n in chips.most_common())} |")
    w("")

    w("## By family")
    w("")
    w(
        "Each case module: the cases it holds, the `Side` methods it calls, and how many "
        "implemented items its Metal leg reaches through them."
    )
    w("")
    w("| family | cases | Metal ran | our side refuses whole | compared | items reached |")
    w("|---|---|---|---|---|---|")
    for module in sorted(families):
        family = families[module]
        here = {key for key in exercised if module in by_item[key]}
        exact = (
            "every field"
            if not family["allowances"]
            else f"{family['allowances']} tolerance(s): "
            + ", ".join(f"`{k}`" for k in family["justifications"])
        )
        w(
            f"| `{module}` | {len(family['cases'])} | {len(family['ran'])} | "
            f"{len(family['refused'])} | {'nothing' if module in silent else exact} | "
            f"{len(here)} |"
        )
    w("")

    w("## Every implemented item")
    w("")
    w(
        "One row per implemented item of the SDK, in the coverage map's order. *exercised* is "
        "whether a case's native Metal leg calls it; *families* are the case modules that reach "
        "it, past eight their number and the first four; the last column is how many of their cases record an answer Metal actually ran."
    )
    w("")
    for container in sorted(by_container):
        w(f"### {_container(container)}")
        w("")
        w("| item | exercised | families | cases Metal ran |")
        w("|---|---|---|---|")
        for row in by_container[container]:
            key = (container, row["name"])
            modules = by_item.get(key, {})
            count = sum(len(families[module]["ran"]) for module in modules)
            w(
                f"| `{row['name']}` | {'yes' if key in exercised else 'no'} | "
                f"{families_line(modules) or '—'} | {count or '—'} |"
            )
        w("")

    w("## Exercised, but not ours")
    w("")
    w(
        "An item the suite's Metal leg calls whose coverage-map status is not implemented. Read "
        "each one before concluding anything: a call the leg makes to **set its own Metal up** is "
        "not a behaviour under test, and our side need not have it. A call the case's answer "
        "depends on is the other thing, and would be a case that can only be exact by accident."
    )
    w("")
    w("| item | status | note | families |")
    w("|---|---|---|---|")
    for key in sorted(by_item):
        row = index.get(key)
        if row is None or row["status"] == "I":
            continue
        w(
            f"| `{key[0]}` `{key[1]}` | {STATUS[row['status']]} | {row['note'] or '—'} | "
            f"{families_line(by_item[key])} |"
        )
    w("")

    w("## Called, attributed to no family")
    w("")
    w(
        "An item the Metal leg calls that no case module was found to reach: a `Side` method no "
        "case calls, a step of the vocabulary no case encodes, or a call the leg makes outside "
        "every `Side` method — the side's own constructor, which runs for every case and which "
        "this walk has no family to attribute, because a family is read off which `Side` methods "
        "a case's text calls. The first two are suite code that no case runs; the third is "
        "measured and named here rather than counted as exercised."
    )
    w("")
    if data["unattributed"]:
        w("| item | status |")
        w("|---|---|")
        for key in data["unattributed"]:
            row = index.get(key)
            w(
                f"| {_container(key[0])} `{key[1]}` | "
                f"{STATUS[row['status']] if row else 'not in the map'} |"
            )
    else:
        w("None: every item the leg calls is reached by a case module.")
    w("")

    if data["unlisted"]:
        w("## Called, not in the coverage map")
        w("")
        w(
            "The Metal leg sends these selectors to a receiver this typed, and "
            "`scripts/metal-coverage/coverage.tsv` holds no row for the item. Either the selector "
            "is `NSObject`'s, which `objc2-metal` generates on every class it binds and no Metal "
            "header declares, or the map is short of the SDK, or the name is spelled differently "
            "there; the last two are worth a look."
        )
        w("")
        w("| receiver | selector |")
        w("|---|---|")
        for ty, selector in data["unlisted"]:
            w(f"| `{ty}` | `{selector}` |")
        w("")

    w("## Facts answered field by field")
    w("")
    w(
        "A facts call answers many getters at once, and a side answers or refuses each of them on "
        "its own (`Field` in the suite's `case.rs`): a field it cannot answer is a refusal at its "
        "own leaf, held to the ledger as a call's refusal is, and the fields beside it still "
        "compare. So the call running says nothing of which fields were compared, and these "
        "types are counted by field: each one's fields, the ones a side may refuse, and the "
        "runtime's ledger rows (`known-gaps-rt.tsv`) that refuse each at its leaf."
    )
    w("")
    if data["field_facts"]:
        w("| type | fields | refusable | refusable field: its leaf, the runtime's refusal rows (every venue), cases |")
        w("|---|---|---|---|")
        for facts in data["field_facts"]:
            each = "; ".join(
                f"`{field['field']}`: `{field['site']}`, {field['rows']} ({field['every_venue']}), "
                f"{field['cases']}"
                for field in facts["refusable"]
            )
            w(f"| `{facts['type']}` | {facts['fields']} | {len(facts['refusable'])} | {each} |")
    else:
        w("No facts type answers field by field.")
    w("")

    w("## The ledger")
    w("")
    w(
        "A case whose difference from Metal is recorded rather than compared away has a row in "
        "[known-gaps-rt.tsv](../crates/metal2vulkan-conformance/known-gaps-rt.tsv). The ledger "
        "fails a run in both directions, so a row that no longer holds is a report of its own."
    )
    w("")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------
# Entry points


def check_api() -> int:
    """Hold `objc2_metal.tsv` to what `objc2-metal`'s own sources say."""
    found = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--manifest-path", str(SUITE / "Cargo.toml")],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(found.stdout)
    roots = [
        Path(package["manifest_path"]).parent / "src"
        for package in meta["packages"]
        if package["name"] == "objc2-metal"
    ]
    if not roots:
        print("objc2-metal is not in this workspace's dependency graph")
        return 1
    import objc2_items

    types, calls = objc2_items.rows(roots[0])
    want = "# type\tkind\tsupertypes\n" + "\n".join(types) + "\n# type\tselector\trust\tanswers\n"
    want += "\n".join(calls) + "\n"
    if API.read_text() != want:
        print(
            f"{API.relative_to(ROOT)} is not what objc2-metal's sources say: run\n"
            f"  python3 -I scripts/conformance-coverage/objc2_items.py {roots[0]} > "
            f"{API.relative_to(ROOT)}"
        )
        return 1
    print(f"{API.relative_to(ROOT)}: {len(calls)} bindings, as objc2-metal declares them")
    return 0


def selftest() -> int:
    """Run the derivations over inputs whose answers are known.

    Four modules: the option-space axis, the shading language's, the Metal leg's call graph, which is
    what attributes a call to a case module, and the cases our side answers nothing of. Each is a derivation that
    fails by quietly matching nothing, so each builds its own input where the answer is known by
    construction.
    """
    import unittest

    import test_intrinsics
    import test_metal_leg
    import test_option_space
    import test_refusals

    loader = unittest.TestLoader()
    loaded = unittest.TestSuite(
        loader.loadTestsFromModule(module)
        for module in (test_option_space, test_intrinsics, test_metal_leg, test_refusals)
    )
    found = unittest.TextTestRunner(verbosity=2).run(loaded)
    return 0 if found.wasSuccessful() else 1


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        return selftest()
    if "--api" in argv:
        return check_api()
    data = inventory()
    if left := unheld(data):
        print(
            "no case holds these and no row of scripts/conformance-coverage/words.tsv says why. "
            "Write a case that compares each with Metal, or a row with its word:"
        )
        print("\n".join(f"  {one}" for one in left))
        return 1
    text = write(data)
    if "--check" in argv:
        if not DOC.exists() or DOC.read_text() != text:
            print(
                f"{DOC.relative_to(ROOT)} is not what the suite's sources and recordings derive: "
                "run\n  python3 -I scripts/conformance-coverage/coverage.py"
            )
            return 1
        print(f"{DOC.relative_to(ROOT)}: as derived")
        return 0
    DOC.write_text(text)
    print(f"wrote {DOC.relative_to(ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
