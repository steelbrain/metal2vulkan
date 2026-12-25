#!/usr/bin/env python3
"""Which conformance case meets each refusal a Metal program can reach, or why none can.

`held.tsv`, beside this script, holds a line for each refusal of `docs/REFUSALS.md` that a Metal
program can reach and Metal itself does not refuse:

    section<TAB>refusal<TAB>held[<TAB>why]

`refusal` is the variant, and the kind it names behind a colon where its text prints one
(`RenderPass:ResolveUsage`): each kind is a refusal of its own. `held` is one of

- `case NAME`: the conformance case that meets it. The case must have a refused row in
  `known-gaps-rt.tsv` with this refusal's own text, so a name cannot stand here by belief;
- `lacks NAME`, of a `feature`: the conformance case that needs a device feature which a test device
  does not have, and which that device answers with this refusal. The suite reports such a case as
  one its venue cannot run, so no ledger row holds it; the case must have a recording;
- a word, where no case can: one of WORDS below. `WORD ?` is the same, read once and not yet checked;
- `owed`: a program can reach it, and nobody has written the case.

`why` is the evidence of a checked word, where the refusal's own doc comment does not hold it.

A refusal of reach `none`, and one Metal makes too (basis `metal-measured` or `metal-documented`),
needs no line. `--check` fails on a refusal without a line, on a line without a refusal, on a case
whose rows do not hold the refusal's text, and on a word or `owed` where a case's row does hold it.
It ends with the count of `owed`, which the conformance crate's test
`every_reachable_refusal_has_its_case_or_its_word` holds: it only goes down.

    scripts/refusal-surface/held.py            # each cause's counts, and the owed
    scripts/refusal-surface/held.py --check    # the check above
    scripts/refusal-surface/held.py --selftest # the check over rows written here

It reads source text only (no build).
"""
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refusal_surface as surface  # noqa: E402

HELD = HERE / "held.tsv"
RECORDINGS = surface.CRATES / "metal2vulkan-conformance" / "recordings"
LEDGER = surface.CRATES / "metal2vulkan-conformance" / "known-gaps-rt.tsv"

WORDS = OrderedDict(
    [
        ("host", "it needs a device, a driver or a machine that no test machine is"),
        ("no-oracle", "Metal's answer is undefined there, or no program can read it"),
        ("native", "the answer is the device's own"),
        ("driver", "a driver's fault"),
        ("race", "timing that no deterministic program gives"),
        ("consumer", "only the program that uses the runtime can cause it, by a call Metal does not have"),
        ("none", "no program reaches this kind of a refusal whose other kinds one does, or meets it by this name"),
        ("cost", "it takes a program of millions of instructions, or seconds of translation at each replay"),
        ("metal", "Metal refuses this kind too, of a refusal whose other kinds it takes"),
    ]
)

# The field of a refusal that names its kind.
KIND = re.compile(r"\{(?:kind|cause|case|site)(?::\?)?\}")
# The kinds whose own cause is a refusal of its own: each is another program's draw.
NESTED = {"AttachmentRead": "AttachmentReadCause"}


def variants(text, enum):
    """(variant, its fields' text) of `enum`, in order."""
    m = re.search(rf"\bpub enum {enum}\b[^{{]*\{{", text)
    if not m:
        return []
    body = text[m.end() - 1 : surface.close_of(text, m.end() - 1, "{", "}")][1:]
    body = re.sub(r"(?m)^\s*//.*$", "", body)
    body = re.sub(r"#\[[^\]]*\]", "", body)
    out, depth, cur = [], 0, ""
    for ch in body + ",":
        depth += {"{": 1, "(": 1, "}": -1, ")": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            if cur.strip():
                out.append((re.match(r"\w+", cur.strip()).group(), cur))
            cur = ""
        else:
            cur += ch
    return out


def texts(text, enum):
    """Each variant's strings in `enum`'s `Display`, as a program of the runtime reads them."""
    m = re.search(rf"impl fmt::Display for {enum} \{{", text)
    if not m:
        return {}
    body = text[m.end() - 1 : surface.close_of(text, m.end() - 1, "{", "}")]
    body = re.sub(r"(?m)^\s*//.*$", "", body)
    at = [(a.start(), a.group(1)) for a in re.finditer(rf"(?m)^            (?:\| )?{enum}::(\w+)", body)]
    out, pending = defaultdict(list), []
    for k, (start, name) in enumerate(at):
        arm = body[start : at[k + 1][0] if k + 1 < len(at) else len(body)]
        pending.append(name)
        if "=>" not in arm:
            continue
        found = [re.sub(r"\\\n\s*", "", s) for s in re.findall(r'"((?:[^"\\]|\\.)*)"', arm, re.S)]
        for n in pending:
            out[n] += [s for s in found if len(re.sub(r"\{[^}]*\}", "", s)) > 6]
        pending = []
    return out


def digits(text):
    return re.sub(r"\d+", "0", text)


def pattern(text, kind=None):
    """The text as a ledger row holds it: a number is any number, a field anything, the kind `kind`."""
    out = ""
    for part in re.split(r"(\{\{|\}\}|\{[^{}]*\})", text):
        if part in ("{{", "}}"):
            out += re.escape(part[0])
        elif kind and KIND.fullmatch(part):
            outer, _, inner = kind.partition("/")
            out += rf"\b{outer}\b" + (rf" \{{ cause: {inner}\b" if inner else "") + ".*?"
        elif part.startswith("{"):
            out += ".*?"
        else:
            out += re.escape(digits(part))
    return re.compile(out)


def units(tables, error):
    """(section, refusal, the patterns of its text) of each refusal that needs a line."""
    out = []
    for section, (_, rows) in tables.items():
        if section == "floor":
            continue
        enum = section.removeprefix("rt:")
        said = texts(error, enum) if section.startswith("rt:") else {}
        fields = dict(variants(error, enum)) if section.startswith("rt:") else {}
        for row in rows:
            name = row["name"]
            if row["reach"] == "none" or row["basis"] in ("metal-measured", "metal-documented"):
                continue
            if section == "feature":
                out.append((section, name, [re.compile(rf"unsupported: {name}\b")]))
                continue
            if not section.startswith("rt:"):
                out.append((section, name, [re.compile(rf"\b{name}\b")]))
                continue
            field = re.search(r"\b(?:kind|cause|case|site): (\w+)", fields.get(name, ""))
            kinds = [k for k, _ in variants(error, field.group(1))] if field else []
            printed = [t for t in said.get(name, []) if KIND.search(t)]
            if not kinds or not printed:
                out.append((section, name, [pattern(t) for t in said.get(name, [])]))
                continue
            named = [k + "/" + c for k in kinds if k in NESTED for c, _ in variants(error, NESTED[k])]
            for kind in [k for k in kinds if k not in NESTED] + named:
                # A kind with an arm of its own prints its name as text.
                own = [pattern(t) for t in said[name] if not KIND.search(t) and re.search(rf"\b{kind}\b", t)]
                out.append((section, f"{name}:{kind}", [pattern(t, kind) for t in printed] + own))
    return out


def ledger(text):
    """{a refused row's answer: the cases that give it}."""
    out = defaultdict(set)
    for line in text.split("\n"):
        f = line.split("\t")
        if len(f) > 4 and not line.startswith("#") and f[2] == "refused":
            out[digits(f[4].replace('\\"', '"'))].add(f[0])
    return out


def read(text):
    out = OrderedDict()
    for line in text.split("\n"):
        if line.strip() and not line.startswith("#"):
            section, name, how = line.split("\t")[:3]
            out[(section, name)] = how
    return out


def faults(wanted, held, rows, recorded):
    """What is wrong with `held`, a line each, and how many refusals are owed."""
    out, owed = [], 0
    for section, name, patterns in wanted:
        how = held.get((section, name))
        meets = sorted({c for answer, cases in rows.items() if any(p.search(answer) for p in patterns) for c in cases})
        at = f"{section}\t{name}"
        if how is None:
            out.append(f"{at}: a Metal program can reach it: name the case that meets it, or the word why none can")
        elif how.startswith("case "):
            if how[5:] not in meets:
                out.append(f"{at}: `{how[5:]}` has no refused row with its text" + (f"; {meets[0]} has" if meets else ""))
        elif how.startswith("lacks ") and section == "feature":
            if how[6:] not in recorded:
                out.append(f"{at}: `{how[6:]}` has no recording")
            if meets:
                out.append(f"{at}: `{how}`, and {meets[0]} meets it: write `case {meets[0]}`")
        elif how == "owed" or how.removesuffix(" ?") in WORDS:
            owed += how == "owed"
            if meets:
                out.append(f"{at}: `{how}`, and {meets[0]} meets it: write `case {meets[0]}`")
        else:
            out.append(f"{at}: `{how}` is no case, no word of {', '.join(WORDS)}, and not `owed`")
    known = {(s, n) for s, n, _ in wanted}
    out += [f"{s}\t{n}: no refusal that needs a line" for s, n in held if (s, n) not in known]
    return out, owed


def selftest():
    error = """
pub enum Gap {
    /// Its kind is printed.
    Pass { kind: PassKind },
    Copy { size: u32 },
}
pub enum PassKind { Clear, Resolve { from: u32 }, AttachmentRead { cause: AttachmentReadCause } }
pub enum AttachmentReadCause { Depth, Mesh }
impl fmt::Display for Gap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Gap::Pass { kind } => write!(f, "a render pass with {kind:?} is not built"),
            Gap::Copy { size } => write!(
                f,
                "a copy of {size} bytes \\
                 is refused"
            ),
        }
    }
}
"""
    row = lambda name, reach="-", basis="ours": {"name": name, "reach": reach, "basis": basis}
    tables = {
        "feature": ("", [row("Bicubic", "rare"), row("Quads"), row("Junk", "none"), row("Metals", "app", "metal-measured")]),
        "rt:Gap": ("", [row("Pass"), row("Copy")]),
    }
    wanted = units(tables, error)
    names = [n for _, n, _ in wanted]
    want = ["Bicubic", "Quads", "Pass:Clear", "Pass:Resolve", "Pass:AttachmentRead/Depth", "Pass:AttachmentRead/Mesh", "Copy"]
    bad = [] if names == want else [f"units read {names}"]
    said = lambda case, text: f"{case}\t*\trefused\tcase/work\tErr({text})\twhy"
    rows = ledger(
        "\n".join(
            [
                said("a", 'Error::Unsupported("a render pass with Clear is not built")'),
                said("b", 'Error::Unsupported("a render pass with AttachmentRead { cause: Mesh } is not built")'),
                said("c", 'Error::Refused("a copy of 4000 bytes is refused")'),
            ]
        )
    )
    line = lambda name, how: (("feature" if name in ("Bicubic", "Quads") else "rt:Gap", name), how)
    good = OrderedDict(
        [
            line("Bicubic", "host ?"),
            line("Quads", "lacks a"),
            line("Pass:Clear", "case a"),
            line("Pass:Resolve", "owed"),
            line("Pass:AttachmentRead/Depth", "owed"),
            line("Pass:AttachmentRead/Mesh", "case b"),
            line("Copy", "case c"),
        ]
    )
    if faults(wanted, good, rows, {"a"}) != ([], 2):
        bad.append(f"a good list: {faults(wanted, good, rows, {"a"})}")
    for name, how, what in [
        ("Copy", None, "no line"),
        ("Copy", "case a", "a case whose rows do not hold the text"),
        ("Copy", "owed", "an owed one that a case meets"),
        ("Copy", "no-oracle", "a word where a case meets it"),
        ("Bicubic", "rare", "a word outside the list"),
        ("Quads", "lacks b", "a case without a recording"),
        ("Copy", "lacks a", "a refusal that names no device feature"),
        ("Pass:Store", "owed", "a refusal that is none"),
    ]:
        held = OrderedDict(good)
        key = line(name, how)[0]
        if how is None:
            del held[key]
        else:
            held[key] = how
        if len(faults(wanted, held, rows, {"a"})[0]) != 1:
            bad.append(f"{what}: {faults(wanted, held, rows, {"a"})[0]}")
    for b in bad:
        print("selftest:", b, file=sys.stderr)
    return 1 if bad else 0


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    tables, _, _ = surface.build(surface.rt_refusal_enums())
    wanted = units(tables, surface.RT_ERROR_RS.read_text())
    held = read(HELD.read_text())
    wrong, owed = faults(wanted, held, ledger(LEDGER.read_text()), {f.stem for f in RECORDINGS.glob("*.json")})
    for w in wrong:
        print(w, file=sys.stderr)
    if sys.argv[1:] == ["--check"]:
        print(f"owed {owed}")
        return 1 if wrong else 0
    count = Counter((s, h.split(" ")[0] + (" ?" if h.endswith(" ?") else "")) for (s, _), h in held.items())
    for (section, how), n in sorted(count.items()):
        print(f"{section}\t{how}\t{n}")
    for (section, name), how in held.items():
        if how == "owed":
            print(f"owed\t{section}\t{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
