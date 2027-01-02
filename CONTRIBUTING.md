# Contributing

How to build, test and change metal2vulkan. [AGENTS.md](AGENTS.md) holds the project's rules;
they bind people too.

## Prerequisites

- rustup. `rust-toolchain.toml` pins the nightly this tree builds with (rustup installs it on first
  use); the published crates promise the stable `rust-version` in their manifests (1.98).
- [cargo-nextest](https://nexte.st): `cargo install cargo-nextest --locked`.
- The external tools the tests and validation use (the libraries run none):
  - `llvm-as` (LLVM 21 or newer) for the `.ll` fixtures, and `llvm-dis` for validation's harvest
    and fixture tooling;
  - `spirv-val` and `spirv-as` from SPIRV-Tools;
  - `xcrun metal-as` on macOS, for the `.air.ll` fixtures (tests that need it skip elsewhere);
  - `spirv-cross`, for the checks of the MSL MoltenVK would write. Without it they print `SKIPPED`;
    `METAL2VULKAN_TEST_REQUIRE_SPIRV_CROSS=1` makes its absence a failure.

  Each is found on `PATH` or through `METAL2VULKAN_<TOOL>` (`METAL2VULKAN_LLVM_AS`,
  `METAL2VULKAN_SPIRV_VAL`, ...). With Homebrew on macOS, LLVM is keg-only:
  `PATH=/opt/homebrew/opt/llvm/bin:$PATH`.
- A Vulkan driver or a Mac with Metal only for the device tests and authored-case runs
  ([docs/VALIDATION.md](docs/VALIDATION.md)).

## Layout

```text
.
├── crates/
│   ├── metal2vulkan/             # the translator library and the CLI (feature `cli`)
│   │   ├── src/                  #   src/tests/: tests that reach internal items
│   │   ├── tests/                #   integration tests through the public API, golden tables
│   │   └── examples/             #   the code README.md and docs/API.md quote
│   ├── metal2vulkan-air/         # the AIR front end
│   ├── metal2vulkan-runtime/     # the runtime, the Metal API on Vulkan (examples/: its README quotes it)
│   ├── metal2vulkan-validation/  # unpublished: cases, executors, corpus tools
│   │   ├── fixtures/public/      #   our own synthetic fixtures (.ll, .air.ll, .metal, .spvasm)
│   │   ├── profiles/             #   committed Khronos device profiles
│   │   └── corpus/               #   authored cases and observations (local/ is private, ignored)
│   ├── metal2vulkan-conformance/ # unpublished: the Metal conformance suite
│   ├── metal2vulkan-devtools/    # unpublished: tool runner, fixture assemblers
│   └── metal2vulkan-harness/     # unpublished: the runtime's compute harness (crate docs)
├── docs/                         # guides and generated references (docs/README.md lists them)
├── scripts/                      # developer utilities and generators
├── Cargo.toml                    # the virtual workspace
├── LICENSE                       # the notice: GPL-2.0-or-later OR LGPL-3.0-or-later
└── LICENSE-*                     # the texts it names: GPL v2, LGPL v3, and GPL v3
```

## The loop

```sh
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps
scripts/api-docs   # the translator's API reference; fails on a link to a hidden item or a job id
cargo nextest run -p metal2vulkan -p metal2vulkan-air -p metal2vulkan-runtime -p metal2vulkan-devtools -p metal2vulkan-harness --all-features
cargo nextest run -p metal2vulkan-validation --all-features
cargo nextest run -p metal2vulkan-conformance --all-features
cargo test --workspace --all-features --doc
```

A change that mends what a Metal program observes, or builds what was refused, brings its case for
the conformance suite, with Metal's answer recorded on a Mac
([its README](crates/metal2vulkan-conformance/README.md)). Without a Mac, open the pull request with
the case unrecorded and say so: the recording is made here. Commits that change a published crate's
`src/` carry a line `Conformance: CASE ...`, `Conformance: none, WORD: why` or
`Conformance: unchanged` (AGENTS.md, "Validation coverage").

None of these opens a device. Device tests compile only under `--cfg m2v_gpu` or
`--cfg m2v_cpu_icd`, asked for as `CARGO_PROFILE_DEV_RUSTFLAGS='--cfg m2v_gpu'`
(`CARGO_PROFILE_RELEASE_RUSTFLAGS` for an optimised build), and on a GPU the tests that fault it,
hold it for long or allocate toward its limits only with `--cfg m2v_gpu_hazards` too
([docs/VALIDATION.md](docs/VALIDATION.md)).
`metal2vulkan-runtime`'s device tests run under the Khronos validation layer and fail without it: point
`VK_LAYER_PATH` at the layer's directory (`scripts/validation-layer`; docs/VALIDATION.md, "The
validation layer under `metal2vulkan-runtime`'s device tests"). On a machine that has no layer,
`METAL2VULKAN_TEST_UNVALIDATED=1` runs them without it, and the run says so.

The runtime's instruction budgets, the device tests that hold a count of CPU instructions to a bar
(`crates/metal2vulkan-runtime/src/tests/budget.rs` names the rule; `scripts/instruction-budgets`
lists them), are optimised-build figures. In an unoptimised build each prints
`INSTRUCTIONS-NOT-MEASURED <device>: unoptimised build` and passes, measuring nothing. The
counters are Linux's, so the budgets are measured on Linux alone, with the script, which builds the
tests with `--release` and fails unless each one measured. On a Linux card:

```sh
CARGO_PROFILE_RELEASE_RUSTFLAGS='--cfg m2v_gpu' scripts/instruction-budgets
```

On lavapipe the bars are counts of the lavapipe image's packages (below) on an AMD Zen 4 CPU, so
the script runs there, on such a CPU alone, over an archive of the `budgets` profile's build
(docs/VALIDATION.md, "The instruction budgets"):

```sh
CARGO_PROFILE_RELEASE_RUSTFLAGS='--cfg m2v_cpu_icd' cargo nextest archive \
  --cargo-profile budgets -p metal2vulkan-runtime --lib --test draw_budget --all-features \
  --archive-file target/budgets.tar.zst
scripts/lavapipe-image/lavapipe-image ensure
scripts/lavapipe-image/lavapipe-image budgets target/budgets.tar.zst
```

CI runs the device tests, the conformance replay and public case qualification on lavapipe in the
container image `scripts/lavapipe-image` builds from one Arch Linux Archive date and the later
packages `scripts/lavapipe-image/pin` names, and re-recording the conformance ledger's llvmpipe rows
on another lavapipe moves that pin and the ledger's `# llvmpipe:` line in the same commit. There a
device test that nextest terminates at its slow-timeout (`.config/nextest.toml`) prints every
thread's stack before it ends, in the log with the test's output
(`scripts/lavapipe-image/runner.py`).

To build the command:

```sh
cargo build --release -p metal2vulkan --features cli
```

A debugger session that needs variables builds with `--profile debugger` (full debug info for the
workspace and its dependencies). Dev builds keep only line tables.

### Many trees on one machine

Parallel worktrees and one-shot builds write a lot to disk. Three scripts keep that down:

- `scripts/lean-tree worktree PATH BRANCH START` adds a full worktree whose
  `crates/metal2vulkan-validation/corpus/observations` (1.5 GiB of the 1.6 GiB tracked tree) are
  copy-on-write clones of the main worktree's; git rewrites only the files that differ at `START`.
  `scripts/lean-tree snapshot REV DIR` extracts a tree without the observations (pass
  `--with-observations` for one that runs validation).
- `scripts/seed-target new TARGET SEED WORKTREE` starts a target directory as a copy-on-write clone
  of a seed, so only the workspace's crates compile. `scripts/seed-target save TARGET SEED WORKTREE`
  makes the seed from an idle warm target. Keep one seed per set of `RUSTFLAGS`; the device cfgs,
  which are not in them, need no seed of their own.
- `scripts/xctrace-run TRACE ARGS...` records with Instruments and removes the raw
  `instruments*.ktrace` files a recording leaves in the temp dir, an aborted one included.

Builds are incremental. Every compile goes through `scripts/rustc-wrapper`, which hands it to
[kache](https://github.com/kunobi-ninja/kache) when kache is on `PATH` (outside CI) and to rustc
otherwise; kache restores matching compiles from its local store and imports incremental state
between worktrees. `RUSTC_WRAPPER=` (empty) builds without it.

Keep each worktree's target directory inside it: Cargo's default `target/` holds the plain build and
each device cfg's side by side, and what no device cfg reaches (`.cargo/config.toml`: the crates.io
crates, the translator, the AIR front end and devtools) once for all of them. A cfg in `RUSTFLAGS`
reaches every crate instead, and compiles them all once more. kache imports incremental state only
between targets inside their worktrees; a `CARGO_TARGET_DIR` outside the worktree neither gives nor
takes it. `seed-target new` takes such a path too (`scripts/seed-target new WORKTREE/target SEED
WORKTREE`).

## Where tests go

- A test that names an internal item is a unit test of its crate: under `src/tests/` (or its
  module's own `tests`), naming items through `crate::`. Run one file with
  `cargo nextest run -p metal2vulkan --all-features --lib -E 'test(/^tests::<file>::/)'`.
- `crates/metal2vulkan/tests/` holds integration tests through the public API only.
- `crates/metal2vulkan/tests/api_surface.rs` pins every public name of the translator. A new public
  item gets its row there.
- Fixtures are synthetic and ours, under `crates/metal2vulkan-validation/fixtures/public/`. A new
  fixture's modules are validated on every committed profile (`src/tests/public_fixtures_engine.rs`),
  and its rows in the golden table are blessed (below). The commit that adds it, or changes what the
  front end decodes, also records its printout's hash in `crates/metal2vulkan/tests/air_printouts.txt`:
  `every_public_fixture_decodes_as_recorded` prints the new printout and the line to record. For the
  earlier printout, take the fixture's line out at the earlier commit and run the test there.
- The manifests set `autobins = false`: a new binary needs its own `[[bin]]` table.

## Golden output hashes and `SEMANTICS_VERSION`

`src/tests/golden_hashes.rs` pins a hash of the final SPIR-V (or the refusal class) of every public
fixture entry point on every committed profile, in `crates/metal2vulkan/tests/golden_hashes.tsv`.
`cache::SEMANTICS_VERSION` is part of every cache key, so a change that moves a cell while its
fixture and profile are unchanged must bump `SEMANTICS_VERSION`
(`crates/metal2vulkan/src/cache/mod.rs`) in the same change. New, removed or edited fixtures and
profiles need only the bless. The table records `SEMANTICS_VERSION` as it was at its bless (its
`semantics` line), which a bump alone leaves unchanged. A cell that moved under an unchanged fixture
and profile while `SEMANTICS_VERSION` is still the table's fails the check as a missing bump, and
the bless on `development` refuses it; once `SEMANTICS_VERSION` is above the table's, the same cell
is a bless due.

`crates/metal2vulkan/tests/semantics_sources.tsv` asks the same of the code itself, with no compile:
a hash of each source file an output comes from, without its comments and tests, under the
`SEMANTICS_VERSION` it stands for. A change that moves one raises the version and runs
`python3 scripts/semantics-sources/semantics_sources.py --bless`; one that can change no output runs
it with `--output-unchanged` too, and its commit says why in a line `Semantics: unchanged: why`.
The files that encode an artifact ask the same of `ARTIFACT_FORMAT_VERSION`; a commit that raises
that one alone has the line too. This table moves in the change itself, and where a
rebase conflicts on it, `--bless` writes it again.

The golden tables are re-blessed only at named pins, on `development` (AGENTS.md, Git workflow), not
in a change.
One command blesses both (on macOS, which has `xcrun metal-as`):

```sh
PATH=/opt/homebrew/opt/llvm/bin:$PATH cargo nextest run -p metal2vulkan --all-features \
  --run-ignored ignored-only -E 'test(bless_golden_hashes)'
```

Never resolve a golden table by hand: where a rebase onto `development` conflicts on one, take
`development`'s table, and the next named pin blesses it. The other versions move the same way
when their behavior changes: `ARTIFACT_FORMAT_VERSION` (the artifact encoding) and
`RUNTIME_VERSION` (what the runtime does with an unchanged artifact).

## Generated docs

Edit the source, then regenerate:

| Doc | Generator | Source |
|---|---|---|
| `docs/REFUSALS.md`, `crates/metal2vulkan-runtime/src/error/basis.rs` | `python3 scripts/refusal-surface/refusal_surface.py` (`--check` to verify, which names each variant without a basis or a reach mark, `--selftest` for the basis parse's and the generator's own cases) | the code's refusal types, the `Basis:` line each refusal's doc comment ends with; `reach.tsv` beside the script |
| `docs/METAL-COVERAGE.md` | `python3 scripts/metal-coverage/coverage.py` (`--check` to verify) | `scripts/metal-coverage/coverage.tsv` |
| `docs/CONFORMANCE-COVERAGE.md` | `python3 scripts/conformance-coverage/coverage.py` (`--check` to verify, `--selftest` for the axes' own tests; it stops at a value, an item or a function that has neither a case nor a row of `words.tsv`) | the suite's sources, its committed recordings, `scripts/metal-coverage/coverage.tsv`, `objc2_metal.tsv`, the generated Metal enum tables, `words.tsv`, and `metal_intrinsics.tsv`, which `regen_intrinsics.py` beside it derives on a Mac |
| `crates/metal2vulkan/src/spv.rs`, `crates/metal2vulkan/src/spirv_binary/table.rs` | `scripts/regen-spirv-grammar/regen-spirv-grammar.sh` | Khronos SPIRV-Headers' grammar JSON, and `items.txt` beside the script |
| `crates/metal2vulkan-validation/profiles/*.json` | `scripts/regen-device-profiles/` | gpuinfo reports and local captures |

The validation suite runs the profiles' lint, the suites of the `scripts/regen-*` generators that
have one and the conformance coverage's suite and `--check`
(`tests/integration/generator_scripts.rs`), so it needs a `python3`.

`crates/metal2vulkan/tests/api_signatures.tsv` is written the same way: the signature-level public
surface of the three published crates, by
`python3 scripts/api-signatures/signatures.py --bless` (`--check` to verify, `--selftest` for the
derivation's own tests), from those crates' sources alone.
`crates/metal2vulkan/tests/api_signatures.rs` says what it pins, what it cannot see, and what
blessing it asserts; a removed or changed line is a breaking change of a published crate.

The contents of these docs are checked by tests. `docs/REFUSALS.md` must be the surface the sources state, and
every variant of the runtime's refusal enums must end its doc comment with a `Basis:` line that says
where the belief that Metal refuses that input comes from and cites its evidence
(`crates/metal2vulkan/tests/refusal_surface.rs`, which says what it cannot see; a basis that is
not settled is `Basis: unknown (why)`, never nothing); `docs/PRECISION-NOTES.md` must list every
degrade code with its category, and `docs/API.md` quote `examples/api_preview.rs` verbatim in its
`rust` blocks; and `docs/METAL-COVERAGE.md` must be what the coverage table writes.

The two READMEs show no code of their own: their `rust` blocks are quoted from
`crates/metal2vulkan/examples/compile_kernel.rs` and
`crates/metal2vulkan-runtime/examples/add_arrays.rs`, which tests run, and a test runs each `cargo
run -p metal2vulkan --features cli` command of README.md with the arguments it stands there with.

Every Markdown file is checked too (`crates/metal2vulkan-validation/src/case/tests/documents.rs`):
each link and anchor into the repository leads somewhere, a page somebody writes holds at most
200 KiB and a generated one 400 KiB, [docs/README.md](docs/README.md) lists every page under
`docs/`, and every `docs/` page a source names exists. Give each subject one page, and link to it
from elsewhere.

A refusal that a Metal program can reach also needs a line in `scripts/refusal-surface/held.tsv`:
`case NAME`, the conformance case whose recorded refusal is its text; `lacks NAME`, the case that
needs the device feature it names, which a test device lacks; a word why no case can hold it (`host`,
`no-oracle`, `native`, `driver`, `race`, `consumer`, `none`, `cost`, `metal`, each defined in
`held.py`); or `owed`. `crates/metal2vulkan-conformance/tests/refusals_held.rs` checks the list and holds the count
of the owed, which only goes down: `python3 scripts/refusal-surface/held.py` prints them.

## Changes

- Follow [AGENTS.md](AGENTS.md): structure over names, honest refusals, one form per Vulkan
  capability, tests for every fixed bug class.
- One concern per commit when practical; run `cargo fmt --all` first.
- Update the docs a consumer reads when what they describe changes: `docs/API.md` and
  `examples/api_preview.rs` for the translator's API, the pages of `docs/runtime/` and rustdoc for
  the runtime, `docs/PRECISION-NOTES.md` and `docs/ACCEPTED-DIFFERENCES.md` for both, `docs/HOWTO.md` for integration, `docs/ARCHITECTURE.md` for the translator's stages,
  `docs/COMMAND-LINE.md` for the command line.
- `CHANGELOG.md` lists the crates' Cargo versions in a few lines each; add to the top, unreleased
  version.

## Releases

`.github/workflows/release.yml` runs every Monday at 08:00 UTC on master's head. It tags that
commit with its project version, `YYYY-MM-DD.abcdef0` (`scripts/project-version`: the commit's
committer date in UTC and the first seven characters of its sha), and makes a GitHub release of the
tag whose notes GitHub generates from the previous weekly tag, the latest tag of that form
reachable from the head's parent. A head that already has its release gets nothing. The workflow
builds no binary, publishes nothing to a registry and leaves the crates' Cargo versions as they
are. A push that changes the workflow or the version script runs it without publishing: it prints
master's head, its version, the notes' range and the release command it would run, and creates
nothing.

## License

metal2vulkan is dual-licensed, `GPL-2.0-or-later OR LGPL-3.0-or-later`, at the recipient's choice
([LICENSE](LICENSE)). Contributions are accepted under the same dual license: a change you submit
can be redistributed and modified under either.

The license files sit at the root and, because cargo packages each crate from its own directory,
as copies in every published crate (`crates/metal2vulkan`, `crates/metal2vulkan-air` and
`crates/metal2vulkan-runtime`). Change them at the root and copy them over; a validation test (`published_crates`) holds every copy equal
to the root's file
and the notice's SPDX line equal to the manifests' `license`.
