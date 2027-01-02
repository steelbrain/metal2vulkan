#!/usr/bin/env python3
"""The C header, and what is derived beside it, from the sources of `crates/metal2vulkan-capi`.

    header.py --check     # derive all four files and compare; the difference, and a bad status
    header.py --bless     # write them

`crates/metal2vulkan-capi/include/metal2vulkan.h`
    the exported functions, the `#[repr(C)]` structures, the handles and the enumerations, with
    their doc comments
`crates/metal2vulkan-capi/src/tests/layouts.rs`
    the structures' members by name, for the test that compares the header's layout, as a C compiler
    sees it, with Rust's
`crates/metal2vulkan-capi/tests/c/nulls.c`
    a program that calls every function with nothing but `NULL` and 0
`docs/C-API-COVERAGE.md`
    the public items of the translator with no counterpart in C

It reads source text only, which `cargo fmt` keeps regular: no build and no toolchain. What it does
not know it refuses, so that nothing is left out of the header in silence.

In a doc comment a line `Metal: ...` names Metal's counterpart and stays in the header. A line
`Rust: ...` names the translator's items the C one stands for, by module, and is what the coverage
is counted by: of a structure it also stands for that type's fields of the same names.
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = "crates/metal2vulkan-capi"
# In the header's order; each module's structures come before its functions.
MODULES = [
    ("version", "The library's version"),
    ("border", "Text"),
    ("error", "Errors"),
    ("budget", "Budgets"),
    ("library", "Libraries and functions"),
    ("device", "Devices"),
    ("compute", "Compute pipelines"),
    ("pipeline", "Pipelines"),
    ("render", "Render pipelines"),
    ("artifact", "Stored pipelines"),
]
SCALARS = {
    "u8": "uint8_t",
    "u32": "uint32_t",
    "i32": "int32_t",
    "u64": "uint64_t",
    "i64": "int64_t",
    "usize": "size_t",
    "f32": "float",
    "bool": "bool",
    "c_void": "void",
    "c_char": "char",
}
# A word of an enumerator C writes in capitals.
CAPITALS = {"OK"}


def refuse(words):
    sys.exit(f"header.py: {words}")


def title(name):
    """`NOT_FOUND` as `NotFound`."""
    return "".join(w if w in CAPITALS else w.capitalize() for w in name.split("_"))


class Sources:
    """What the crate's sources declare."""

    def __init__(self, root):
        self.root = root
        src = root / CRATE / "src"
        self.version = re.search(r'^version = "([^"]+)"', (root / CRATE / "Cargo.toml").read_text(), re.M)[1]
        self.handles, self.enums, self.consts, self.types = [], [], [], []
        self.structs, self.functions, self.texts = {}, {}, {}
        declared = set(re.findall(r"^mod (\w+);", (src / "lib.rs").read_text(), re.M))
        known = {name for name, _ in MODULES} | {"numbers", "extensions", "tests"}
        if declared != known:
            refuse(f"lib.rs and MODULES differ in {sorted(declared ^ known)}")
        self.numbers((src / "numbers.rs").read_text())
        self.whole()
        for name, _ in MODULES:
            self.module(name, (src / f"{name}.rs").read_text())
        self.names = (
            {name for name, *_ in self.enums}
            | {name for name, *_ in self.handles}
            | {name for name, *_ in self.types}
            | {name for all_ in self.structs.values() for name, *_ in all_}
        )

    def numbers(self, text):
        block = re.compile(
            r"^numbers! \{\n(?P<doc>(?:    ///[^\n]*\n)*)    (?P<name>\w+),\s*\w+,\s*(?P<named>\w+): "
            r"(?:open|closed) (?P<of>\w+) \{\n(?P<body>.*?)^    \}\n\}",
            re.M | re.S,
        )
        for m in block.finditer(text):
            values, doc = [("Other", 0, "")], []
            for line in m["body"].splitlines():
                line = line.strip()
                if line.startswith("///"):
                    doc.append(line[3:].strip())
                elif v := re.fullmatch(r"(\w+) = (\d+),", line):
                    values.append((v[1], int(v[2]), "\n".join(doc)))
                    doc = []
                elif line:
                    refuse(f"{m['name']}: {line}")
            numbers = [number for _, number, _ in values]
            if numbers != list(range(len(numbers))):
                refuse(f"{m['name']}'s numbers are not 0, 1, 2 and on")
            self.enums.append((m["name"], "uint32_t", self.doc(m["doc"]), values, m["named"], m["of"]))
        if len(re.findall(r"^numbers! \{", text, re.M)) != len(self.enums):
            refuse("a `numbers!` block it cannot read")
        metal = re.search(r"^metal_numbers! \{\n(.*?)^\}", text, re.M | re.S)[1]
        generated = "".join(
            (self.root / crate / "src/metal/generated.rs").read_text()
            for crate in ("crates/metal2vulkan-air", "crates/metal2vulkan")
        )
        doc = []
        for line in metal.splitlines():
            line = line.strip()
            if line.startswith("///"):
                doc.append(line[3:].strip())
                continue
            m = re.fullmatch(r"(\w+) = (\w+),", line) or refuse(f"metal_numbers!: {line}")
            at = re.search(
                rf'^    {m[2]} = "MTL{m[2]}" \{{\n(.*?)^    \}}', generated, re.M | re.S
            ) or refuse(f"no MTL{m[2]} in metal/generated.rs")
            values = [
                (name, int(number, 0), "")
                for number, name in re.findall(rf'= (\w+), "MTL{m[2]}(\w+)";', at[1])
            ]
            if not values or len(values) != at[1].count(";"):
                refuse(f"MTL{m[2]}'s enumerators")
            self.enums.append((m[1], "uint32_t", "\n".join(doc), values, None, m[2]))
            doc = []
        self.plain("numbers", text)

    def whole(self):
        """Refuses an enumeration that misses a variant of the translator's: it would be `Other`."""
        table = (self.root / "crates/metal2vulkan/tests/api_signatures.tsv").read_text()
        for name, _, _, values, named, of in self.enums:
            if not named:
                continue
            variants = set(re.findall(rf"^variant\tmetal2vulkan::\w+::{of}::(\w+)\t", table, re.M))
            if missing := variants - {value for value, *_ in values}:
                refuse(f"{name} has no number for {sorted(missing)}: append them in numbers.rs")

    def plain(self, module, text):
        """The type aliases and constants of `text`."""
        pattern = re.compile(
            r"^(?P<doc>(?:///[^\n]*\n)+)pub (?P<kind>type|const) (?P<name>\w+)(?:: (?P<of>\w+))? = (?P<is>.*?);$",
            re.M | re.S,
        )
        for m in pattern.finditer(text):
            doc = self.doc(m["doc"])
            if m["kind"] == "type":
                if m["is"] in ("u32", "i32"):
                    self.enums.append((m["name"], SCALARS[m["is"]], doc, [], None, None))
                else:
                    self.types.append((m["name"], m["is"], doc, module))
                continue
            for name, _, _, values, *_ in self.enums:
                if name == m["of"]:
                    prefix = "M2V_" + re.sub(r"(?<!^)(?=[A-Z])", "_", name[3:]).upper() + "_"
                    if not m["name"].startswith(prefix):
                        refuse(f"{m['name']} is no {name}")
                    values.append((title(m["name"][len(prefix):]), int(m["is"]), doc))
                    break
            else:
                if (m["of"], m["is"]) != ("u32", "u32::MAX"):
                    refuse(f"the constant {m['name']}")
                self.consts.append((m["name"], "UINT32_MAX", doc))

    def module(self, module, text):
        self.texts[module] = text
        if module != "numbers":
            self.plain(module, text)
        structs = self.structs.setdefault(module, [])
        for m in re.finditer(
            r"^(?P<doc>(?:///[^\n]*\n)+)(?P<attrs>(?:#\[[^\n]*\]\n)*)pub struct (?P<name>M2V\w+) \{\n(?P<body>.*?)^\}",
            text,
            re.M | re.S,
        ):
            doc = self.doc(m["doc"])
            if "#[repr(C)]" not in m["attrs"]:
                self.handles.append((m["name"], doc))
                continue
            fields, told = [], []
            for line in m["body"].splitlines():
                line = line.strip()
                if line.startswith("///"):
                    told.append(line[3:].strip())
                elif f := re.fullmatch(r"pub (\w+): (.*),", line):
                    fields.append((f[1], f[2], "\n".join(told)))
                    told = []
                else:
                    refuse(f"{m['name']}: {line}")
            structs.append((m["name"], fields, doc))
        if len(re.findall(r"^pub struct M2V", text, re.M)) != len(structs) + sum(
            f"pub struct {name} " in text for name, _ in self.handles
        ):
            refuse(f"a public structure of {module}.rs without a doc comment")
        functions = self.functions.setdefault(module, [])
        for m in re.finditer(
            r'^(?P<doc>(?:///[^\n]*\n)+)#\[no_mangle\]\npub (?:unsafe )?extern "C" fn (?P<name>m2v_\w+)\((?P<args>.*?)\)'
            r"(?: -> (?P<gives>[^{]+?))? \{$",
            text,
            re.M | re.S,
        ):
            args = [a.strip() for a in re.split(r",\s*", m["args"].strip()) if a.strip()]
            args = [tuple(a.split(": ", 1)) for a in args]
            functions.append((m["name"], args, m["gives"], self.doc(m["doc"])))
        if text.count("#[no_mangle]") != len(functions):
            refuse(f"an exported function of {module}.rs it cannot read")

    @staticmethod
    def doc(lines):
        return "\n".join(line.strip()[3:].removeprefix(" ") for line in lines.splitlines())


def paragraphs(doc):
    """`doc` in C's words, and the `Rust:` items it names."""
    doc = re.sub(r"\[(`[^`]+`)\](?:\([^)]*\))?", r"\1", doc)
    kept, rust, in_rust = [], [], False
    for line in doc.splitlines():
        if line.startswith("Rust: ") or (in_rust and line.startswith("`")):
            in_rust = True
            rust += re.findall(r"`([^`]+)`", line)
        else:
            in_rust = False
            kept.append(line)
    return "\n".join(kept).strip(), rust


def comment(doc, indent=""):
    lines = doc.splitlines()
    if not lines:
        return ""
    if len(lines) == 1:
        return f"{indent}/* {lines[0]} */\n"
    body = "".join(f"{indent} * {line}".rstrip() + "\n" for line in lines)
    return f"{indent}/*\n{body}{indent} */\n"


def name_of(name):
    return name.rstrip("_")


class Header:
    def __init__(self, sources):
        self.of = sources

    def declare(self, rust, name):
        """`name` declared with the type `rust`."""
        if m := re.fullmatch(r"\[(\w+); (\d+)\]", rust):
            return f"{self.scalar(m[1])} {name}[{m[2]}]"
        stars = ""
        while m := re.fullmatch(r"\*(mut|const) (.*)", rust, re.S):
            rust = m[2]
            stars += "*"
            constant = m[1] == "const"
        if stars:
            # `*const T` is `const T *`; a pointer to a pointer is the library's `T **out` alone.
            if constant and len(stars) > 1:
                refuse(f"the type of {name}")
            return f"{'const ' if constant else ''}{self.scalar(rust)} {stars}{name}"
        return f"{self.scalar(rust)} {name}"

    def scalar(self, rust):
        if rust in SCALARS:
            return SCALARS[rust]
        if rust not in self.of.names:
            refuse(f"no C type for `{rust}`")
        return rust

    def function_type(self, name, rust):
        """A pointer to a function: `Option<unsafe extern "system" fn(..) -> ..>`."""
        m = re.fullmatch(
            r'Option<\s*unsafe extern "system" fn\((?P<args>.*?)\)(?: -> (?P<gives>\w+))?,?\s*>', rust, re.S
        ) or refuse(f"the type {name}")
        args = [a.strip().split(": ", 1) for a in m["args"].split(",") if a.strip()]
        args = ", ".join(self.declare(t, n) for n, t in args) or "void"
        return f"typedef {self.scalar(m['gives']) if m['gives'] else 'void'} (*{name})({args});\n"

    def owns(self, args):
        """What the signature says of ownership and threads, the same words for the same shape."""
        said = []
        handles = {name for name, _ in self.of.handles}
        for name, rust in args:
            if (m := re.fullmatch(r"\*mut \*mut (\w+)", rust)) and name == "out":
                said.append(f"The caller destroys `*out` with `{self.destroyer(m[1])}`.")
        if any(name == "error" and rust.startswith("*mut *mut") for name, rust in args):
            said.append("`error` may be `NULL`; what a failure writes there the caller destroys with `m2v_error_destroy`.")
        changed = [n for n, t in args if (m := re.fullmatch(r"\*mut (\w+)", t)) and m[1] in handles]
        if changed:
            said.append(f"Threads: no other call may use `{changed[0]}` meanwhile.")
        elif any((m := re.fullmatch(r"\*const (\w+)", t)) and m[1] in handles for _, t in args):
            said.append("Threads: any, at once.")
        return said

    def destroyer(self, handle):
        for all_ in self.of.functions.values():
            for name, args, *_ in all_:
                if name.endswith("_destroy") and args[0][1] == f"*mut {handle}":
                    return name
        return refuse(f"nothing destroys {handle}")

    def function(self, name, args, gives, doc):
        said, _ = paragraphs(doc)
        owns = [] if name.endswith("_destroy") else self.owns(args)
        owns += ["Threads: the last use of it."] if name.endswith("_destroy") else []
        if owns:
            said += "\n\n" + "\n".join(owns)
        listed = [self.declare(rust, name_of(n)) for n, rust in args] or ["void"]
        gives = self.declare(gives, "").rstrip() if gives else "void"
        head = f"{gives}{'' if gives.endswith('*') else ' '}{name}("
        line = f"{head}{', '.join(listed)});"
        if len(line) > 100:
            line = head.rstrip() + "\n    " + ",\n    ".join(listed) + ");"
        return comment(said) + line + "\n\n"

    def enum(self, name, of, doc, values):
        doc, _ = paragraphs(doc)
        out = comment(doc) + f"typedef {of} {name};\nenum {{\n"
        for value, number, told in values:
            told, _ = paragraphs(told)
            out += comment(told, "    ") + f"    {name}{value} = {number},\n"
        # C99 takes the last comma; C++98 does not.
        return out.removesuffix(",\n") + "\n};\n\n"

    def text(self):
        of = self.of
        major, minor, patch = of.version.split(".")
        out = [INTRO]
        out.append(
            "/* The header's version; `m2v_version` is the library's. */\n"
            f"#define M2V_VERSION_MAJOR {major}\n#define M2V_VERSION_MINOR {minor}\n"
            f"#define M2V_VERSION_PATCH {patch}\n"
            "#define M2V_VERSION \\\n"
            "    (((uint32_t)M2V_VERSION_MAJOR << 22) | ((uint32_t)M2V_VERSION_MINOR << 12) | \\\n"
            "     (uint32_t)M2V_VERSION_PATCH)\n\n"
        )
        for name, value, doc in of.consts:
            out.append(comment(paragraphs(doc)[0]) + f"#define {name} {value}\n\n")
        out.append(section("Handles"))
        for name, doc in of.handles:
            out.append(comment(paragraphs(doc)[0]) + f"typedef struct {name} {name};\n\n")
        out.append(section("Enumerations"))
        for name, kind, doc, values, _, _ in of.enums:
            out.append(self.enum(name, kind, doc, values))
        for module, words in MODULES:
            out.append(section(words))
            for name, rust, doc, where in of.types:
                if where == module:
                    out.append(comment(paragraphs(doc)[0]) + self.function_type(name, rust) + "\n")
            for name, fields, doc in of.structs[module]:
                out.append(comment(paragraphs(doc)[0]) + f"typedef struct {name} {{\n")
                for field, rust, told in fields:
                    if field == "struct_size":
                        told = told or f"`sizeof({name})`, set before every call (`M2V_INIT`)."
                    out.append(comment(paragraphs(told)[0], "    ") + f"    {self.declare(rust, name_of(field))};\n")
                out.append(f"}} {name};\n\n")
            if module == "border":
                out.append(TEXT)
            for name, args, gives, doc in of.functions[module]:
                out.append(self.function(name, args, gives, doc))
        out.append(section("The names of the enumerations' values"))
        out.append(
            comment(
                "The name of a value, such as `Vertex` of `M2VStageVertex`, and `Other` of a number with none.\n"
                "It lasts as long as the library is loaded. Threads: any, at once."
            )
        )
        for name, _, _, _, named, _ in of.enums:
            if named:
                out.append(f"M2VString {named}({name} value);\n")
        out.append(OUTRO)
        return "".join(out)


def section(words):
    return f"/* ---- {words} {'-' * max(3, 88 - len(words))} */\n\n"


INTRO = """\
/*
 * metal2vulkan: Metal shaders on Vulkan.
 *
 * Written from the sources of crates/metal2vulkan-capi by scripts/capi-header/header.py; do not
 * edit. The guide is docs/C-API.md in https://github.com/steelbrain/metal2vulkan.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
 *
 * What holds of every function:
 *
 * - A function that can fail returns an `M2VStatus`, `M2VStatusOK` for success. It writes what it
 *   makes at its last pointers, and a failure leaves those as they were.
 * - A function with `create` in its name gives a handle, which the caller destroys once, with the
 *   handle's own function; `NULL` is nothing to destroy. No handle keeps another alive or needs one
 *   alive, so they are destroyed in any order.
 * - Memory the library points to belongs to the handle it was asked of and lasts as long as that
 *   one. Memory the caller points to is read during the call alone.
 * - A handle that is not one the library gave, or is destroyed already, is undefined behaviour, as a
 *   pointer to nothing is. A `NULL` where the function wants an object is
 *   `M2VStatusInvalidArgument`, and of a function that returns a value its empty one: 0, `NULL` or
 *   no text.
 * - An enumeration's 0, `...Other`, is a value this version has no number for.
 * - A structure's first member is its size, which the caller sets (`M2V_INIT`): a library that is
 *   newer than the program then reads and writes no more than the program knows.
 */
#ifndef METAL2VULKAN_H
#define METAL2VULKAN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Makes the structure `*of` zeros, which are its defaults, and states its size. */
#define M2V_INIT(of) (memset((of), 0, sizeof(*(of))), (of)->struct_size = (uint32_t)sizeof(*(of)))

"""

TEXT = """\
/* The text of a NUL-terminated string, which `M2VString` names and does not copy. */
static inline M2VString m2v_string(const char *text) {
    M2VString of;
    of.data = text;
    of.size = text ? strlen(text) : 0;
    return of;
}

"""

OUTRO = """
#ifdef __cplusplus
}
#endif

#endif
"""


def layouts(sources):
    out = (
        "// Written by scripts/capi-header/header.py; do not edit.\n"
        "// The header's structures, member by member.\n\n"
        "layouts! {\n"
    )
    for module, _ in MODULES:
        for name, fields, _ in sources.structs[module]:
            out += f"    {module}::{name} {{\n"
            out += "".join(f"        {field} \"{name_of(field)}\",\n" for field, *_ in fields)
            out += "    }\n"
    return out + "}\n"


def nulls(header):
    """The program that gives every function `NULL`."""
    of = header.of
    out = (
        "/* Written by scripts/capi-header/header.py; do not edit.\n"
        " *\n"
        " * Every function with NULL for every pointer and 0 for every number: the ones that answer a status\n"
        " * say M2VStatusInvalidArgument, and the others their empty value. */\n"
        "#include <metal2vulkan.h>\n\n#include <stdio.h>\n\n"
        "static int wrong = 0;\n\n"
        "static void expect(int holds, const char *function) {\n"
        "    if (!holds) {\n        printf(\"%s\\n\", function);\n        wrong = 1;\n    }\n}\n\n"
        "int main(void) {\n    M2VString none = {NULL, 0};\n"
    )
    count = 0
    for module, _ in MODULES:
        for name, args, gives, _ in of.functions[module]:
            if not any(rust.startswith("*") for _, rust in args):
                continue
            count += 1
            given = ", ".join(nothing(rust, of) for _, rust in args)
            call = f"{name}({given})"
            if gives == "M2VStatus":
                out += f"    expect({call} == M2VStatusInvalidArgument,\n           \"{name}\");\n"
            elif gives == "M2VString":
                out += f"    expect({call}.size == 0, \"{name}\");\n"
            elif gives:
                # A function with a value of its own for "none" states it in its `border::read`.
                body = re.search(rf"fn {name}\(.*?\n}}\n", of.texts[module], re.S).group()
                none = re.search(r"\bread\(\w+, (M2V_NONE|-1),", body)
                holds = f"{call} == {none.group(1)}" if none else f"!{call}"
                out += f"    expect({holds}, \"{name}\");\n"
            else:
                out += f"    {call};\n"
    return out + f"    return wrong;\n}}\n/* {count} functions. */\n"


def nothing(rust, of):
    if rust == "M2VString":
        return "none"
    if rust.startswith("*") or rust in {name for name, *_ in of.types}:
        return "NULL"
    return "false" if rust == "bool" else "0"


def coverage(sources):
    """The translator's public items no C item stands for."""
    stands, whole = set(), set()
    docs = [doc for _, doc in sources.handles] + [doc for _, _, doc, *_ in sources.enums]
    for all_ in sources.functions.values():
        docs += [doc for *_, doc in all_]
    for all_ in sources.structs.values():
        for _, fields, doc in all_:
            docs += [doc] + [told for *_, told in fields]
            for item in paragraphs(doc)[1]:
                stands |= {f"{item}.{name_of(field)}" for field, *_ in fields}
    for doc in docs:
        stands |= set(paragraphs(doc)[1])
    for name, _, _, _, _, of in sources.enums:
        if of:
            whole.add(of)
    known, types, missing = set(), {}, {}
    table = (sources.root / "crates/metal2vulkan/tests/api_signatures.tsv").read_text()
    for line in table.splitlines():
        if line.startswith("#"):
            continue
        kind, key, _ = line.split("\t")
        crate, _, key = key.partition("::")
        # Metal's enumerations and Vulkan's are numbers in C, and one name there.
        if crate != "metal2vulkan" or key.startswith(("metal::", "vk::")):
            continue
        known.add(key)
        if kind in ("struct", "enum", "trait"):
            types[key] = kind
        elif kind in ("fn", "const"):
            missing.setdefault("", []).append(key) if key not in stands else None
        elif kind in ("method", "field", "trait-item", "assoc-const"):
            owner = re.match(r"(.*?)(?:::|\.)[^:.]+$", key)[1]
            if key not in stands:
                missing.setdefault(owner, []).append(key[len(owner):].lstrip(":."))
    if unknown := sorted(item for item in stands if item not in known and "." not in item):
        refuse(f"a `Rust:` line names what the translator has not: {unknown}")
    fields = {item for item in stands if "." in item and item not in known}
    same = {f"{item}.{name_of(f)}" for all_ in sources.structs.values() for _, fs, doc in all_ for item in paragraphs(doc)[1] for f, *_ in fs}
    if unknown := sorted(fields - same):
        refuse(f"a `Rust:` line names what the translator has not: {unknown}")
    lines, count = [], 0
    for key in sorted(types):
        name = key.split("::")[-1]
        members = sorted(set(missing.pop(key, [])))
        touched = key in stands or name in whole or any(item.startswith((f"{key}::", f"{key}.")) for item in stands)
        if touched:
            # A structure's members stand for the functions that only set them.
            members = [m for m in members if m != "new" and not m.startswith("with_")]
        if not touched:
            lines.append(f"- `{key}`")
            count += 1 + len(members)
        elif members and name not in whole:
            lines.append(f"- `{key}`: " + ", ".join(f"`{m}`" for m in members))
            count += len(members)
    loose = sorted(missing.pop("", []))
    count += len(loose)
    lines += [f"- `{key}`" for key in loose]
    if missing:
        refuse(f"members of types the table has not: {sorted(missing)}")
    return COVERAGE.format(count=count) + "\n".join(lines) + "\n"


COVERAGE = """\
# What the C interface does not reach

Written by `scripts/capi-header/header.py`; do not edit. These are the public items of the
translator ([API.md](API.md)) that nothing of [the C interface](C-API.md) stands for, by module: a
type alone with all its members, or the members of a type C has in part. Metal's and Vulkan's
enumerations are numbers in C and are not counted, nor are the `new` and `with_...` of a type C has,
whose members C sets.

{count} items, the members of a type alone among them.

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verb = parser.add_mutually_exclusive_group(required=True)
    verb.add_argument("--check", action="store_true")
    verb.add_argument("--bless", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    sources = Sources(args.root)
    header = Header(sources)
    derived = {
        f"{CRATE}/include/metal2vulkan.h": header.text(),
        f"{CRATE}/tests/c/nulls.c": nulls(header),
        f"{CRATE}/src/tests/layouts.rs": layouts(sources),
        "docs/C-API-COVERAGE.md": coverage(sources),
    }
    bad = False
    for path, text in derived.items():
        file = args.root / path
        old = file.read_text() if file.exists() else ""
        if old == text:
            continue
        if args.bless:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
            print(f"wrote {path}")
        else:
            bad = True
            sys.stdout.writelines(
                difflib.unified_diff(old.splitlines(True), text.splitlines(True), path, "derived")
            )
    if bad:
        sys.exit("header.py: not as the sources say; run scripts/capi-header/header.py --bless")


if __name__ == "__main__":
    main()
