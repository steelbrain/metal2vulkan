#!/usr/bin/env python3
"""The sources the translator's output comes from and those that encode it, against the versions
they stand under: `SEMANTICS_VERSION` and `ARTIFACT_FORMAT_VERSION`.

    semantics_sources.py --check                     # compare with the table; what moved
    semantics_sources.py --bless                     # write the table, after a raised version
    semantics_sources.py --bless --output-unchanged  # write it where no output can change
    semantics_sources.py --selftest                  # the reading, over texts whose answer is known

`crates/metal2vulkan/tests/semantics_sources.tsv` is the table: the two versions, then each source
file with the first 64 bits of a SHA-256 over its code.
`crates/metal2vulkan/tests/semantics_sources.rs` says why, and runs `--check` and `--selftest`.

A file's code is its tokens without comments, white space, a comma before a closing bracket and the
items under `#[cfg(test)]`, so a comment, a test and what the formatter does to a line move nothing.
The sources are read as text: no build, no toolchain. `--root DIR` names another tree.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

CRATES = ["crates/metal2vulkan-air/src", "crates/metal2vulkan/src"]
TABLE = "crates/metal2vulkan/tests/semantics_sources.tsv"
VERSION = "crates/metal2vulkan/src/cache/mod.rs"

# The files that turn an output into an artifact's bytes and back: they stand under the format's
# version, and under `SEMANTICS_VERSION` too, as each of the two makes every kept artifact a miss.
ENCODING = {f"crates/metal2vulkan/src/cache/{name}.rs"
            for name in ("artifacts", "checksum", "codec", "envelope")}

OWN = "crates/metal2vulkan/src/pipeline/own"
# The files of the modules for a consumer's own work, which no artifact holds: `uncached` holds that.
OWN_ALONE = {f"{OWN}/{name}.rs" for name in
             ("astc", "clears", "dispatches", "etc", "levels", "stencils", "visibility")}
# The files that may name what those hold: the calls that make the modules, and the crate's surface.
OWN_MAKERS = {f"{OWN}.rs", "crates/metal2vulkan/src/pipeline/mod.rs"}
RUNTIME = "crates/metal2vulkan-runtime/src"
# The runtime's caller of those calls.
OWN_CALLER = f"{RUNTIME}/own.rs"

# What no output comes from, by path under the repository, a directory with its `/`.
APART = {
    "crates/metal2vulkan/src/ash_interop/": "conversions between plain values and `ash`'s",
    "crates/metal2vulkan/src/cache/": "the versions themselves, the keys, and `ENCODING`",
    "crates/metal2vulkan/src/env_vars.rs": "the tools' variables, which no translation reads",
    "crates/metal2vulkan/src/main.rs": "the command line",
    **{path: "modules for a consumer's own work: made anew for each device, and in no artifact"
       for path in sorted(OWN_ALONE)},
    "crates/metal2vulkan/src/repro.rs": "the command line's repro bundles",
    "crates/metal2vulkan/src/spirv_binary/": "the tests' parser",
}

HEADER = """\
# The code metal2vulkan's output comes from and is encoded by, and the cache::SEMANTICS_VERSION and
# cache::ARTIFACT_FORMAT_VERSION it stands under, written by
# scripts/semantics-sources/semantics_sources.py --bless; crates/metal2vulkan/tests/semantics_sources.rs
# says when. One line a file: its path, and the first 64 bits of a SHA-256 over its code.
"""

LITERAL = re.compile(
    r'(?:b|c)?r(?P<h>#*)".*?"(?P=h)'         # a raw string
    r'|(?:b|c)?"(?:\\.|[^"\\])*"'            # a string
    r"|b?'(?:\\.[^']*|[^\\'])'",             # a character, and no lifetime
    re.S)
WORD = re.compile(r"\w+")
ITEM = {"async", "const", "enum", "extern", "fn", "impl", "let", "macro_rules", "mod", "static", "struct",
        "trait", "type", "union", "unsafe", "use"}
OPEN, CLOSE = "([{", ")]}"


def tokens(text):
    """The tokens of a Rust source, each comment left out and each literal one token."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        else:
            m = LITERAL.match(text, i) or WORD.match(text, i)
            out.append(m.group(0) if m else c)
            i = m.end() if m else i + 1
    return out


def closing(toks, i):
    """The index past the bracket that closes the one at `i`."""
    depth = 0
    while i < len(toks):
        depth += (toks[i] in OPEN) - (toks[i] in CLOSE)
        i += 1
        if depth == 0:
            break
    return i


def without_tests(toks):
    """`toks` without the items under `#[cfg(test)]` or `#[cfg(all(test, ..))]`.

    An item ends at its `;` or the brace that closes it; a field, a variant, an arm or an argument
    ends at its comma or before the bracket around it.
    """
    out, i = [], 0
    while i < len(toks):
        gate = toks[i:i + 7]
        if gate[:5] != ["#", "[", "cfg", "(", "test"] and \
                gate != ["#", "[", "cfg", "(", "all", "(", "test"]:
            out.append(toks[i])
            i += 1
            continue
        while toks[i:i + 2] == ["#", "["]:
            i = closing(toks, i + 1)
        first = i + (toks[i:i + 1] == ["pub"])
        if first > i and toks[first:first + 1] == ["("]:
            first = closing(toks, first)
        item = toks[first:first + 1] != [] and toks[first] in ITEM
        while i < len(toks) and toks[i] not in CLOSE:
            if toks[i] in OPEN:
                brace, i = toks[i] == "{", closing(toks, i)
                if brace:
                    break
                continue
            i += 1
            if toks[i - 1] == ";" or (toks[i - 1] == "," and not item):
                break
    return out


def code(text):
    """The text a file's hash is of."""
    toks = without_tests(tokens(text))
    return "\n".join(t for t, after in zip(toks, toks[1:] + [""])
                     if not (t == "," and after in list(CLOSE) + [">"]))


def tests_file(path):
    parts = path.split("/")
    return ("tests" in parts or parts[-1] in ("tests.rs", "testing.rs")
            or parts[-1].endswith("_tests.rs"))


def output_source(path):
    """Whether `path`, under the repository, is a source an output comes from."""
    return (path.endswith(".rs")
            and any(path.startswith(c + "/") for c in CRATES)
            and not tests_file(path)
            and not any(path == a or (a.endswith("/") and path.startswith(a)) for a in APART))


def derive(paths, read):
    """{path: hash} of the sources among `paths`, each read by `read`."""
    return {p: hashlib.sha256(code(read(p)).encode()).hexdigest()[:16]
            for p in sorted(paths) if output_source(p) or p in ENCODING}


def public(toks):
    """{name: (kind, whether the crate's users see it)} of the items a file shows outside itself:
    `pub` in any form, at its top level."""
    out, i = {}, 0
    while i < len(toks):
        if toks[i] in OPEN:
            i = closing(toks, i)
            continue
        if toks[i] == "pub":
            i += 1
            scoped = toks[i] == "("
            if scoped:
                i = closing(toks, i)
            while toks[i] in ("async", "unsafe") or (toks[i] == "const" and toks[i + 1] == "fn"):
                i += 1
            if toks[i] in ITEM and toks[i] != "use":
                out[toks[i + 1]] = (toks[i], not scoped)
        i += 1
    return out


def uncached(sources):
    """Where `OWN_ALONE`'s files no longer stand alone, a line each, over `sources`, {path: text} of
    the translator's and the runtime's: no source an output comes from names what they hold, the
    runtime's one caller makes them, and that caller takes nothing of its cache but `Key`, which
    picks a part of the driver's own pipeline cache.
    """
    toks = {p: without_tests(tokens(t)) for p, t in sources.items()}
    held, lines = {}, [f"{p} is not there" for p in sorted(OWN_ALONE) if p not in toks]
    for p in sorted(OWN_ALONE & toks.keys()):
        held.update(dict.fromkeys(public(toks[p]), p))
    makers = {name for p in OWN_ALONE | {f"{OWN}.rs"} for name, seen in public(toks.get(p, [])).items()
              if seen == ("fn", True)}
    for p, of in sorted(toks.items()):
        if output_source(p) and p not in OWN_MAKERS:
            lines += [f"{p} names `{n}` of {held[n]}" for n in sorted(held.keys() & set(of))]
        if p.startswith(RUNTIME + "/") and p != OWN_CALLER:
            lines += [f"{p} calls `{n}`" for n in sorted(makers & set(of))]
    of = toks.get(OWN_CALLER, [])
    lines += [f"{OWN_CALLER} takes `{' '.join(of[i:i + 4])}` of the cache" for i, t in enumerate(of)
              if t == "caches" or (t == "cache" and of[i + 1:i + 3] == [":", ":"] and of[i + 3] != "Key")]
    return lines


def version(text):
    """(SEMANTICS_VERSION, ARTIFACT_FORMAT_VERSION) as `text` states them."""
    return tuple(int(re.search(rf"^pub const {name}: u32 = (\d+);", text, re.M).group(1))
                 for name in ("SEMANTICS_VERSION", "ARTIFACT_FORMAT_VERSION"))


def table(versions, files):
    """The table's text."""
    heads = zip(("semantics", "format"), versions)
    return HEADER + "".join(f"{p}\t{h}\n" for p, h in [*heads, *files.items()])


def parse(text):
    """(versions, {path: hash}) of a table."""
    rows = dict(l.split("\t") for l in text.splitlines() if l and not l.startswith("#"))
    return (int(rows.pop("semantics")), int(rows.pop("format"))), rows


def asked(was, now):
    """What `now` still owes, (versions, {path: hash}) both: "semantics" where a source an output
    comes from moved under an unchanged `SEMANTICS_VERSION`, "format" where one that encodes it did
    under two unchanged versions.
    """
    (at, pinned), (versions, files) = was, now
    gone = {p for p in pinned.keys() | files.keys() if pinned.get(p) != files.get(p)}
    owed = []
    if versions[0] == at[0]:
        owed += ["semantics"] * bool(gone - ENCODING)
        owed += ["format"] * bool(gone & ENCODING and versions[1] == at[1])
    return owed


def moved(was, now):
    """What moved between two {path: hash}, a line each."""
    return ([f"changed: {p}" for p in now if p in was and was[p] != now[p]]
            + [f"new: {p}" for p in now if p not in was]
            + [f"gone: {p}" for p in was if p not in now])


def tree(root):
    """(versions, {path: hash}) of the tree at `root`."""
    paths = [f.relative_to(root).as_posix() for c in CRATES for f in (root / c).rglob("*.rs")]
    read = lambda p: (root / p).read_text(encoding="utf-8")
    return version(read(VERSION)), derive(paths, read)


def all_sources(root):
    """{path: text} of the translator's and the runtime's sources without their tests."""
    dirs = ["crates/metal2vulkan/src", RUNTIME]
    paths = [f.relative_to(root).as_posix() for d in dirs for f in (root / d).rglob("*.rs")]
    return {p: (root / p).read_text(encoding="utf-8") for p in paths if not tests_file(p)}


def check(root):
    alone = uncached(all_sources(root))
    if alone:
        return False, "\n".join(alone + [
            "", "A file of `OWN_ALONE` is left out of the table because no artifact holds its modules. Where",
            "that is no longer so, take it out of `OWN_ALONE`, raise cache::SEMANTICS_VERSION and --bless."])
    now = versions, files = tree(root)
    was = at, pinned = parse((root / TABLE).read_text(encoding="utf-8"))
    if was == now:
        return True, f"{len(files)} sources under SEMANTICS_VERSION {versions[0]}, format {versions[1]}"
    bless = "python3 scripts/semantics-sources/semantics_sources.py --bless"
    out = [f"{TABLE} is of SEMANTICS_VERSION {at[0]} and ARTIFACT_FORMAT_VERSION {at[1]}, the tree "
           f"has {versions[0]} and {versions[1]}"] + moved(pinned, files)
    owed = asked(was, now)
    if "semantics" in owed:
        out += ["",
                "The code the translator's output comes from changed under an unchanged version. Where the",
                "output of any input may change (words, a refusal, a reflection, a note), a cached artifact",
                f"is now served for it: raise cache::SEMANTICS_VERSION ({VERSION}), then",
                f"    {bless}",
                "Where no output can change (a name, a move, speed), write the table alone, and the commit",
                "says why in a line `Semantics: unchanged: why`:",
                f"    {bless} --output-unchanged"]
    if "format" in owed:
        out += ["",
                "The code that encodes an artifact changed under unchanged versions. Where the bytes of any",
                "artifact may change, or what is read from them, one kept before is now read by it: raise",
                f"cache::ARTIFACT_FORMAT_VERSION ({VERSION}), then bless as above. Where neither",
                "can, `--output-unchanged` and the same line in the commit."]
    if not owed:
        out += ["", f"Write the table: {bless}"]
    return False, "\n".join(out)


def bless(root, unchanged):
    now = versions, files = tree(root)
    path = root / TABLE
    was = at, pinned = parse(path.read_text(encoding="utf-8")) if path.exists() else ((0, 0), {})
    lines = moved(pinned, files)
    if versions[0] < at[0] or versions[1] < at[1]:
        return False, f"the versions {versions} are under the table's {at}"
    owed = [] if unchanged else asked(was, now)
    if owed:
        names = {"semantics": "SEMANTICS_VERSION", "format": "ARTIFACT_FORMAT_VERSION"}
        return False, "\n".join(lines + [
            "", f"Still the table's: {', '.join(names[o] for o in owed)}. Raise it, or, where nothing it",
            "stands for can change, say so with --output-unchanged and in the commit."])
    path.write_text(table(versions, files), encoding="utf-8")
    return True, "\n".join(lines + [f"wrote {TABLE}: {len(files)} sources under {versions}"])


# ---------------------------------------------------------------- the self test

BASE = "fn f(a: &'a str) -> char {\n    g(a, 1); // one\n    'x'\n}\n"
# (what differs, one text, the other, whether their code is the same)
CASES = [
    ("a comment, a doc comment and a nested one", BASE,
     "/// Says more.\nfn f(a: &'a str) -> char { /* a /* b */ c */ g(a, 1); 'x' }", True),
    ("lines and the comma they bring", BASE,
     "fn f(\n    a: &'a str,\n) -> char {\n    g(\n        a,\n        1,\n    );\n    'x'\n}", True),
    ("a number", BASE, BASE.replace("1", "2"), False),
    ("a character", BASE, BASE.replace("'x'", "'y'"), False),
    ("a word that two became", "let a = b c;", "let a = bc;", False),
    ("white space in a string", 'f("a b");', 'f("a  b");', False),
    ("a comment's marks in a string", 'f("// a");', 'f("// b");', False),
    ("a comment's marks in a raw string", 'f(r#"a " /* "#, 1);', 'f(r#"a " /* "#, 2);', False),
    ("what follows an escaped quote", r"m('\'', 1);", r"m('\'', 2);", False),
    ("what follows a quoted quote", "m('\"', 1);", "m('\"', 2);", False),
    ("a test's module", "fn f() {}\n#[cfg(test)]\nmod tests {\n    fn t() { a(1) }\n}\nfn g() {}",
     "fn f() {}\n#[cfg(test)]\nmod tests {\n    fn t() { a(2) }\n}\nfn g() {}", True),
    ("what follows a test's module", "#[cfg(test)]\nmod tests {}\nfn g() { 1 }",
     "#[cfg(test)]\nmod tests {}\nfn g() { 2 }", False),
    ("a test's function of two parameters", "#[cfg(test)]\nfn t<A, B>(a: A, b: B) { 1 }\nfn g() {}",
     "fn g() {}", True),
    ("a test's gated function and its attribute",
     "#[cfg(all(test, unix))]\n#[inline]\npub(crate) fn t() {}\nfn g() {}", "fn g() {}", True),
    ("a test's field", "struct S { #[cfg(test)] a: [u8; 2], b: u8 }", "struct S { b: u8 }", True),
    ("the field after a test's", "struct S { #[cfg(test)] a: u8, b: u8 }",
     "struct S { #[cfg(test)] a: u8, b: u16 }", False),
    ("the field after a test's public one", "struct S { #[cfg(test)] pub(crate) a: u8, b: u8 }",
     "struct S { #[cfg(test)] pub(crate) a: u8, b: u16 }", False),
    ("a test's last field", "struct S { b: u8, #[cfg(test)] a: u8 }", "struct S { b: u8 }", True),
    ("a test's statement", "fn f() { #[cfg(test)] let a = [1; 2]; b(); }", "fn f() { b(); }", True),
    ("code of every build but a test's", "#[cfg(not(test))]\nfn f() { 1 }",
     "#[cfg(not(test))]\nfn f() { 2 }", False),
]
PATHS = {
    "crates/metal2vulkan/src/lower/mod.rs": True,
    "crates/metal2vulkan-air/src/abi/mod.rs": True,
    "crates/metal2vulkan/src/bind/mod.rs": True,
    "crates/metal2vulkan/src/cache/mod.rs": False,
    "crates/metal2vulkan/src/main.rs": False,
    "crates/metal2vulkan/src/pipeline/own/astc.rs": False,
    "crates/metal2vulkan/src/pipeline/own/converted.rs": True,
    "crates/metal2vulkan/src/pipeline/own/a_new_one.rs": True,
    "crates/metal2vulkan/src/tests/golden_hashes.rs": False,
    "crates/metal2vulkan-air/src/canon/link_tests.rs": False,
    "crates/metal2vulkan-runtime/src/lib.rs": False,
}

# A tree whose own modules stand alone, and what breaks that: (what, the path, its text).
ALONE = {**dict.fromkeys(OWN_ALONE, "pub(super) fn held() { g(1) }\nimpl S { pub fn of() {} }"),
         f"{OWN}.rs": "mod astc;\npub fn own_kernel() { astc::held() }",
         "crates/metal2vulkan/src/lower/mod.rs": "fn of() { \"held\" } // held",
         OWN_CALLER: "use crate::cache::Key;\nfn made() { own_kernel() }",
         f"{RUNTIME}/pipeline.rs": "fn made() { crate::cache::keep_translation() }"}
BROKEN = [
    ("a function's code takes one's", "crates/metal2vulkan/src/lower/mod.rs", "fn of() { held() }"),
    ("another caller makes one", f"{RUNTIME}/pipeline.rs", "fn made() { own_kernel() }"),
    ("the caller keeps one", OWN_CALLER, "fn made() { crate::cache::keep_translation(own_kernel()) }"),
    ("the caller reaches the store", OWN_CALLER, "fn made() { core.caches.put(own_kernel()) }"),
]


def selftest():
    bad = [f"{name}: read as {'another' if same else 'the same'}"
           for name, a, b, same in CASES if (code(a) == code(b)) != same]
    bad += [f"{p}: taken {'out' if want else 'in'}" for p, want in PATHS.items()
            if output_source(p) != want]
    bad += [f"own modules that stand alone: {line}" for line in uncached(ALONE)]
    bad += [f"{name}: not seen" for name, p, text in BROKEN if not uncached({**ALONE, p: text})]
    files = {"a.rs": "0" * 16, "b.rs": "1" * 16}
    if parse(table((7, 5), files)) != ((7, 5), files):
        bad.append("a table does not read back")
    if moved(files, {"a.rs": "2" * 16, "c.rs": "1" * 16}) != ["changed: a.rs", "new: c.rs", "gone: b.rs"]:
        bad.append("what moved is not named")
    codec = "crates/metal2vulkan/src/cache/codec.rs"
    for name, versions, moves, want in [
            ("nothing", (7, 5), {}, []),
            ("a source", (7, 5), {"a.rs": "2"}, ["semantics"]),
            ("a source, the version raised", (8, 5), {"a.rs": "2"}, []),
            ("a source, the format raised alone", (7, 6), {"a.rs": "2"}, ["semantics"]),
            ("the encoding", (7, 5), {codec: "2"}, ["format"]),
            ("the encoding, the format raised", (7, 6), {codec: "2"}, []),
            ("the encoding, the semantics raised", (8, 5), {codec: "2"}, []),
            ("both", (7, 5), {"a.rs": "2", codec: "2"}, ["semantics", "format"])]:
        was = {"a.rs": "1", codec: "1"}
        if asked(((7, 5), was), (versions, {**was, **moves})) != want:
            bad.append(f"{name} moved under {versions}: not {want}")
    return not bad, "\n".join(bad) or f"{len(CASES) + len(PATHS) + len(BROKEN) + 11} cases hold"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    verb = ap.add_mutually_exclusive_group(required=True)
    for v in ("check", "bless", "selftest"):
        verb.add_argument(f"--{v}", action="store_true")
    ap.add_argument("--output-unchanged", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    ok, text = (selftest() if args.selftest else check(root) if args.check
                else bless(root, args.output_unchanged))
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
