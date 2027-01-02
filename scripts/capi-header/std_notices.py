#!/usr/bin/env python3
"""The notices of the crates Rust's standard library puts into the C library.

    std_notices.py      # write crates/metal2vulkan-capi/src/bin/capi_install/std-notices.txt

It reads the toolchain's own sources (`rustup component add rust-src`), which no build needs: the
file is committed, says which toolchain it is of, and a test compares that with `rust-toolchain.toml`
and its crates with those the toolchain's standard library holds. Run it when the toolchain moves.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/metal2vulkan-capi/src/bin/capi_install/std-notices.txt"
# Vendored for targets or uses the C library has none of are the others of `vendor/`.
VENDORED = [
    "addr2line", "adler2", "cfg-if", "gimli", "hashbrown", "libc", "memchr", "miniz_oxide", "object",
    "rustc-demangle",
]
# The library's own, by the files that state their terms.
OWN = [
    ("std, core, alloc, unwind, panic_unwind and panic_abort", "MIT", "stdarch/LICENSE-MIT"),
    ("std's backtrace", "MIT", "backtrace/LICENSE-MIT"),
    ("core's portable-simd", "MIT", "portable-simd/LICENSE-MIT"),
    ("compiler_builtins", "MIT AND Apache-2.0 WITH LLVM-exception", "compiler-builtins/LICENSE.txt"),
]


def taken(expression, where):
    """The license of an expression's alternatives these notices take."""
    choices = [c.strip() for c in re.split(r" OR |/", expression)]
    for license in ("MIT", "0BSD", "Zlib", "Unlicense"):
        if license in choices:
            return license
    raise SystemExit(f"{where}: {expression}")


def main():
    channel = re.search(r'channel = "([^"]+)"', (ROOT / "rust-toolchain.toml").read_text())[1]
    sysroot = subprocess.run(
        ["rustc", f"+{channel}", "--print", "sysroot"], check=True, capture_output=True, text=True
    ).stdout.strip()
    library = Path(sysroot) / "lib/rustlib/src/rust/library"
    lines, texts = [], {}
    for name, license, file in OWN:
        lines.append(f"{name}: {license}")
        texts.setdefault((library / file).read_text().strip(), []).append(name)
    for name in VENDORED:
        (crate,) = [d for d in (library / "vendor").iterdir() if re.fullmatch(rf"{name}-\d[^-]*", d.name)]
        version = crate.name[len(name) + 1:]
        expression = re.search(r'^license = "([^"]+)"', (crate / "Cargo.toml").read_text(), re.M)[1]
        license = taken(expression, crate)
        files = [
            f
            for f in sorted(crate.iterdir())
            if re.fullmatch(rf"(LICENSE-{license}|COPYING|NOTICE)(\.\w+)?", f.name, re.I)
        ]
        if not any("LICENSE" in f.name for f in files):
            raise SystemExit(f"{crate}: no text of {license}")
        lines.append(f"{name} {version}: {license}")
        for file in files:
            texts.setdefault(file.read_text().strip(), []).append(name)
    rule = "-" * 80
    out = f"Rust's standard library, {channel}:\n\n" + "".join(f"  {line}\n" for line in lines)
    for text, names in texts.items():
        out += f"\n{rule}\n{', '.join(names)}:\n\n{text}\n"
    OUT.write_text(out)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(lines)} crates, {len(texts)} texts")


if __name__ == "__main__":
    main()
