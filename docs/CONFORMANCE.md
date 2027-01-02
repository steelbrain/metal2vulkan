# The conformance suite

## Does it answer the same thing twice?

```sh
conformance replay --runs 3                   # three passes, one process, one device
```

Every other reading the suite takes is of one run, so a reading that moves run to run is
indistinguishable from one that moved because the implementation changed — and a one-shot gate gives
the second answer, because it is the only one it has. `--runs N` replays the selection N times in
the one process and flags every verdict and every transcript site that is not the same in all N, naming the case, the reading and what each run read, in order. A time is deliberately
not a reading: it moves on every host under every load.

It is off by default, and it has its own line of the exit status.

```sh
conformance replay --cpu --alone CASE         # our side of a case, with no recording
```

A new case runs on lavapipe this way before a Mac records it. A shader that does not end holds a
Mac's GPU, which draws the desktop too, and shows on lavapipe first. Each case's answers are
printed, and whether it ended, ended with a refused call, or stopped at one; what a stopped case
would have done after that call has not run. `undeclared CASE: CODE` names a note the run announced
and the case does not declare: beside a recording it is a difference.

`layer CASE: CALL: KIND: PLACE` names a word Metal's validation layer would say of the case's first
call that earns one: a state set to the value it has, a slot set and not used, a pass's own stored
attachment bound to the draw that writes it, and the other kinds the last lines list. They are read
from what the case tells its encoders, on any device, so that a case can be mended before a Mac is
asked. `layer CASE: CALL is not followed` names a call that makes encoders of its own, which are not
read. No line says that a case is clean: the last one names the kinds of word that are not known, and
the validation layer's own run on the Mac decides.

```sh
conformance vary --cpu render 37              # one row of option-pairs-render.tsv
```

The `option_pairs` cases hold rows that set two dozen options each. Where a row differs between two
devices, or from Metal, `vary` runs that row and then the row with each of its values set back to
the first of its dimension, one at a time: the runs that agree name the values the difference needs.

```sh
conformance repeat                            # each case against itself, on devices seconds old
```

A driver can answer wrongly for a fraction of a second while a device is young, and a replay passes
that moment with one case in hand. `repeat` takes the cases that draw or work on a texture, a few
on each device, and repeats them until the device is 10 seconds old, eight devices at once. An
answer that is not the case's first on that device fails the command and is printed with its site
and the device's age. It compares with no recording, so a case that answers wrongly every time is
the replay's to find, and it leaves out the sites whose known-gaps row lists several answers for
the venue or says that the driver reads bytes nothing wrote, the values a case leaves unchecked, and
the cases whose answers vary by design (`Case::answers_vary`).

Where a `loses` row of the known gaps names the case and the device (below), an answer that differs in one
or two words of a look is printed as `lost colour write`, counted, and does not fail the command. More than
one such answer in ten (than two of fewer than thirty) does.

## What does another Metal answer?

```sh
conformance check                             # this Mac's default Metal device
conformance check --device "Radeon" CASE      # the one device whose name or class holds the word
conformance check --go-on --limit 120         # on behind a case that ends the process, too
```

`check` runs the cases on this Mac's own Metal and compares them with the recordings: how another
chip, another macOS release or another Metal driver answers. The GPU it runs on may draw your desktop
too, and a driver under test can fault or hang it. Two drivers may offer one card under one name;
their classes tell them apart. Where no device or several hold the word, the command lists them all.

Each case prints `checking CASE` on the standard error stream before its first call and
`checked CASE VERDICT` on the standard output once it answered, with the differences below it. A
case that record mode must not run on Metal is `skipped`. `check` writes no recording and reads no
ledger, and it exits 0 only where every case it ran is compliant. The recordings are an M3 Max's, so
where another device's own arithmetic answers otherwise the case reads `divergent`: a difference to
look at and not yet a bug.

`--go-on` runs the cases in children of the command. A case that ends its child reads `GPU fault`, or
`ended` with the child's status, and the next child starts behind it. A case that gives no answer
within the limit (180 seconds where none is named) stops the run, because its work may still hold the
GPU, and so does a child that does not end once it is killed: the command then leaves that process
behind and names it. The last lines count each verdict and say why a run stopped, and the same
command with `--from CASE` goes on from the case they name.

A driver whose methods have other argument types than Apple's can end a debug build in objc2's own
check of a message's types, which a build with `CARGO_PROFILE_DEV_DEBUG_ASSERTIONS=false` leaves out.

### Without Xcode

The Metal side runs `metal-as`, `metallib` and `metal` through `xcrun`. `METAL2VULKAN_METAL_AS`,
`METAL2VULKAN_METALLIB` and `METAL2VULKAN_METAL` each name a program to run in its place, and
`scripts/metal-stand-ins` holds the first two, for a Mac without Xcode. They are scripts over the
`llvm-as`, `llvm-dis` and `opt` of LLVM 14, whose bitcode AIR is, and `metallib` needs Python 3:

```sh
export LLVM14_BIN=/path/to/llvm-14/bin
export METAL2VULKAN_METAL_AS=$PWD/scripts/metal-stand-ins/metal-as
export METAL2VULKAN_METALLIB=$PWD/scripts/metal-stand-ins/metallib
conformance check
```

There is none for `metal`, so a case that links a dynamic library or compiles Metal source with it
answers a `MetalToolFailed` error there. `record` refuses while one of the three is set: a recording
is taken with Apple's own tools. `tests/metal_stand_ins.rs` compares the function tags `metallib`
writes for the reflection fixtures with those Apple's linker wrote, on the host's LLVM, and on LLVM 14
where `LLVM14_BIN` is set; it runs no Metal.

## Does it answer the same with its work cut?

The runtime may be asked for the same work in other pieces than a case makes: a consumer goes on with
an open render pass in another command buffer (`RenderCommandEncoder::continue_in`), a program encodes
on another thread, the memory of a virtual machine's buffers moves between imports, and a second
process starts from the first one's cache. Metal's answer is the same,
so these tests replay every recorded case so and compare it with the same recordings and the same
ledger. They compile under `--cfg m2v_cpu_icd` or `--cfg m2v_gpu`:

```sh
RUSTFLAGS='--cfg m2v_cpu_icd' cargo nextest run -p metal2vulkan-conformance --all-features \
    -E 'test(cut_work::) | test(moved_blocks::) | test(second_process::)'
```

| Way | What is cut |
|---|---|
| Ahead of each draw | Each render pass, once behind the last state call before each draw |
| Ahead of each step | Each render pass, ahead of every call in it and of its end |
| Encoders | The command buffer, so that each encoder has one of its own |
| Elsewhere | Each render pass ahead of each draw, each list of commands encoded on a thread of its own |
| Moved memory | Nothing: the Shared buffers' blocks move ahead of each commit (`Device::move_blocks`), on Linux with `/dev/udmabuf` |
| A second process | Nothing: the case runs again in another process, over the cache directory of the first |

A test names each case it cut and how often, and each it kept whole and why (`KeptWhole`). One that
cut nothing, moved nothing, or read nothing from the directory fails.

A new case is replayed so ahead of all: `M2V_CONFORMANCE_CASES=NAME,NAME` has these tests replay those
cases alone, in every way. A name no case has fails them, and CI's step refuses to run with it set: such
a run says nothing of the other cases.

CI runs the way ahead of each draw, on lavapipe. The others are run by hand or in a full round, on
lavapipe and on real cards (`--cfg m2v_gpu`).

## The known-gaps ledger

`known-gaps-rt.tsv` holds the gaps we have written down as open. Each row is an **open bug with a todo
behind it** — not an accepted difference, not permission for anything. It exists so that one case
holding a known gap visible does not make every run red, because a report that is always red is a
report nobody reads, and that would cost us the next real gap.

It changes the **exit status** and nothing else. Every row is still printed as a `Refused` or
`Divergent` row, with our answer and Metal's, with Metal's own words where its API validation
refuses the call too, and still counted in the suite's own numbers.

A row names the verdict it expects:

- **`refused`** — a call plain Metal answered and we returned a typed error for;
- **`divergent`** — a field that differs with nothing we announced to justify it.

Both are bugs of ours by the owner's standing rule, both have to stay visible, and both need the
same discipline, so they share one file and one mechanism.

A third word stands for no verdict. **`ends`** is a case in which the venue's driver ends the
process, so that no case after it would run: `replay` does not run it there, and counts it with the
cases the venue lacks a feature for. Its answer is the driver's last words, and its venue names the
driver's version, so the next version runs the case again.

Nothing else is ever written down: an
unrecorded case and a stale recording must fail loudly, and a venue that honestly lacks a feature
the case needs is not a gap of ours at all — that is its own verdict, per site.

A third word is no verdict: **`loses`** names a case, a device and a driver version where the driver
loses a colour write now and then (RADV on RDNA3; the runtime's [Known gaps of textures](runtime/TEXTURE-GAPS.md)). Where
such a case differs there in one or two words of a look and in no other way, `replay` runs it up to four times
more. Where at least two of those answer as Metal and each other one differs in the same small way, at words
no replay before it differed at, it prints `lost colour write`, the case, at how many places of its pictures
and in how many looks at them, and the words, and does not fail for it. A word that differs twice, or a
difference of another shape, is a gap at once, and `replay` prints what each run answered. A third such case in one replay fails all three, and so does the case on any other venue. A picture's word
is a sum over a tile, so nothing here judges which colour its texels held; `lost_writes` says what that
could hide. The replay's last line on such a venue is the count, 0 included, and a venue whose driver is of
another version than the rows' is named above it, so that somebody looks again. The tests that replay the
cases another way (`cut_work`, `moved_blocks`, `second_process`) judge the same, each its part of the cases,
by replays of the same way (`part`).

One answer is the host's and no verdict: the translator's deadline, 20 seconds of wall time, met by a
thread the host held up (an error of `Retry::Later`, which the runtime keeps nowhere). `replay` runs such a
case once more, whose answer is then the row, and its last lines name the case, the wall time and its
thread's CPU time, and count such cases. A first run of more than 5 seconds of CPU time is not run again
and fails, as do more than two such cases in one replay (`late`).

A wait for a command buffer ends after 60 seconds of wall time, and the case then answers that it never
returned. A CPU device compiles and runs the work in `replay`'s own process, which a busy host holds up:
while the process still gets CPU time the wait goes on, until it had 150 seconds of it. So a device that
hangs ends the wait after its 60 seconds, a shader that never ends after its 150, and a busy host neither.

A row may also name the **venue** it is expected on, because a gap can be one venue's and not
another's: a pipeline the runtime refuses on MoltenVK for a structural reason can translate on
lavapipe, and a global row would then fail the lavapipe run for existing. The field is held, without
case, against the venue's own description — its device name, for a CPU implementation the host's
widest vector instruction set (`llvmpipe (LLVM 23.1.4, 256 bits) on x86-64 AVX-512`, which its
compiler targets), then its driver and API version — so a row can name one
device (`Apple M3 Max`), one implementation (`llvmpipe`), one host's (`on x86-64 AVX2`) or a family
of them, and a venue that joins later needs no new vocabulary. `*` means every venue, and it is the
**stronger** claim rather than the looser one: the row is then held on every venue the run selected
its case on, so widening a row's scope makes it harder to satisfy. That is what stops a
venue-scoped row from becoming a way to silence a venue. A venue pattern that matches nothing holds
the row nowhere, so its gap reads as unlisted and the run fails — a typo is loud. Two
properties of a venue stand with ` & ` between them, and `!` before a property covers the venues
without it: `llvmpipe & !without 16-bit floats` is lavapipe where it computes at 16 bits.

It is an expectation, not an allowlist, and `replay` holds it in **both** directions, per venue:

- a refusal or a divergence the ledger does not list fails the run — a new gap appeared;
- a row the ledger lists that the run no longer holds **also** fails the run, saying the gap looks
  fixed and the row must go.

That second direction is the point: closing a gap forces the ledger edit, so a row cannot outlive
the bug it stands for and the file cannot rot into a silencer. It has already earned its keep twice
in this round — a product fix landed and the replay named four stale rows before anybody reasoned
about the fix. A row is held only against the cases a run selected and the venues it ran on, so
replaying one case does not read every other row as fixed, and a run on one venue does not read
another venue's rows as fixed.

One kind of row speaks for the whole suite. No object of the runtime keeps a label, most keep no
device, and its texture descriptor states no `cpuCacheMode`, `hazardTrackingMode` or
`allowGPUOptimizedContents`, so a row of the consumer's own may name `*` as its case and `*` as its site: it covers every
site that answers exactly its error, which names the call, and nothing else. It is always a refusal on
every venue, a row of one case that says the same again does not parse, and a replay of the whole
suite in which nothing answers so reads it as fixed.

A row's identity is its case, the verdict it expects, the site and the answer there, so a gap that
changed into another gap at the same site is a new gap and not the old one. Where the hosts a venue
covers answer a site differently by a property the venue does not state, the row lists each answer
recorded there with ` | ` between them, and its gap names the run each came from: llvmpipe of one
Mesa and LLVM stores the `x3` sites of `fetch-ordered-*-srgb` at 6304 elements on one x86-64
AVX-512 host and at 6496 on others. Such a row covers each answer it lists and no other, and is
held while the run answers any of them.

For a divergence the answer says **how much** moved — how many of the site's leaves differ, and the
largest difference where the values are numbers — and never where the walk first noticed. Two
reasons, and the second is the worse one. A bound read off the first mismatch is not a bound: of
twelve rotated-target divergences measured in this round every one differs by a single code at its
first mismatch and four reach **two** codes well past it, one of them at row 1, byte 905. And a walk
position is a property of the data rather than of the bug, so it would rename the row whenever an
earlier leaf moved, for no change in the gap. The report prints the first differing leaf on the line
below, where it helps a reader and binds nothing. The shape degrades cleanly across every kind of
difference, because a count of differing leaves always exists and only the largest difference is
numbers-only.

`replay` also emits, under one heading, a ready-to-paste row for each unlisted gap, so nobody
reconstructs a site or an answer by hand or with a parser — the step where one stream in this round
nearly committed a row for a site that does not exist.

Under the gaps the ledger does not expect, `replay` prints what it holds of each such divergent case
beyond its transcript (`diagnosis::divergent`): when the case ran after the device opened, the
device's submissions and command buffers since then, the visibility counters, idle frees and
occlusion pools across the case, every other counter and gauge that moved across it, and the case's
own lines (`Case::diverged`; the visibility family's lines name each word's modes and draws, and
when and after what status the case read the words). A case that asks for it (`Case::diagnostic`:
`visibility-counting-offsets` alone) prints its own lines and every counter and gauge that moved
across it on every run, each line under `diagnosis`: when it read its words, and a hash of each colour
target it names (`Case::diagnostic_targets`), which the replay reads back after the case, so the
case's own calls are those its Metal leg makes. None of it is compared, and none of it changes the
exit status.

Where the difference **is** a notice — our side announces a degrade code the case does not declare
and the suite's native set does not hold, Metal announces nothing, every other field bit-exact — the
row's answer names what each side announced, because that is the whole difference and a row that
did not name it would record a gap without saying what it waits on. A case that both diverges and refuses holds its refused sites in the `Divergent` verdict alongside
the differences, so neither row can go unchecked behind the other: a divergence never launders a
refusal.

## Replaying off the host that recorded

A replay needs no Metal, so it runs on any Vulkan device. One of its inputs is the venue's, which is
the point of replaying elsewhere; none of them is the recording host's any more, and the one that
was is worth saying how it was fixed.

**A case's input fingerprint covers the committed fixture's `.ll` and `.air.ll` text, never the
bitcode `llvm-as` assembles from the `.ll`.** That output is a function of the text *and the
assembler's release*: the same `fixtures/public/fragment_constant_color.ll` assembles to
`1a4cc972040870f8` under Homebrew's LLVM 23.1.4 and to `38d752a345c98db2` under 23.1.1. Nine cases
once fingerprinted it — `binary-archive-*` (six), `library-from-data` and the two
`dynamic-library-*` — and read `unrecorded: the inputs this run fed are not the recording's: air
differs` on every host but the Mac that recorded them. A fingerprint exists to say the run fed the
recording's inputs, and the committed text is the input a case states; the assembler has no part in
it, which is why no case needs `llvm-as` to state its fingerprint at all.
`tests::every_air_input_is_a_committed_fixture_texts_digest` holds that over the whole case set, and
`tests::every_cases_inputs_are_the_ones_its_recording_was_taken_from` checks every committed
recording against it with no tool and no device.

**The consequence was sharper than nine skips, and it is the reason this section exists: a run off
the recording host reported a ledger row whose case never compared as one that looks fixed.** Two
rows did exactly that (`binary-archive-mesh-adder` at `case/program`, `binary-archive-sources` at
`case/program/from-a-metallib/refused`). Neither was fixed.

So the rule stands, and is now mechanical as well: **a `known-gaps-rt.tsv` row is never retired on the
strength of a run whose case did not compare** — a run made off the recording host retires nothing
unless the fingerprint covers the difference between the two hosts. An `Unrecorded` case holds no
verdict, so `replay` reads no row of it in either direction: it reports the case as one the ledger
cannot carry, and says nothing about the rows. The row's own verdict is read where the case
compares. A case that lacks a feature on a card is read the same way: a row that names a driver covers
every card of it, and one without the feature says nothing about the row.

The venue is the other input, and it needs no warning: a notice a case does not declare is a real
difference on that driver, and a row scoped to a venue holds only there.

## A site the venue honestly lacks

A device's honest gap must never read as a refusal of ours. Where a typed error names capabilities
a device could enable, or a driver measured to run the thing wrong, the site is the **venue's** gap
and not ours: it is never a refusal, never a ledger row, and the rest of the case still compares,
so a divergence anywhere else in the same case still fails. The case's verdict is then
`lacks-feature`, which is neither a pass nor a failure and is never counted as coverage.

Two shapes reach that verdict: the case **stopping** at such a call, and a case carrying on past
one, which is recorded per site. The second matters because until it existed a case that did not
have to stop could not say the venue lacked anything, and the site read as a gap of ours.

A bound of our own is not a device's gap: a function past the private memory we let a thread hold
reads `refused`, though the typed error names a limit, since no Vulkan property states it.

Such a site compares nothing and stays compliant, so a change that turned a compared site into one
would go unseen. On one venue it does not: `lacked-features-llvmpipe.tsv` lists each site the
lavapipe of the ledger's `# llvmpipe:` line lacks something at, with what, and a replay there fails
where a site is new or a listed one lacks nothing any more, and prints the row to add or take out.

## Two Metal oracles

Each recording holds **two** Metal facts, and never collapses them.

**Plain Metal is the behavioural oracle**, because that is how a consumer runs the runtime: its
transcript is what comparison uses, and matching it is what the suite asks for.

**The same case under Metal's own API validation layer is a second recorded fact**
(`Validated::{Ran, Stopped, NotRun}`). It is never compared with our behaviour.

**A validated stop is not Metal refusing the call.** Where plain Metal answers and we return a
typed error, that is a gap of ours whatever its validation layer thinks, so the row is `Refused`
and is not compliant. The validated fact may **document** such a refusal
(`Justification::MetalValidation`) — a refusal Metal's own validation also refuses reads
differently from one Metal is happy with, and the first is the better bug report — and it is held
to its evidence: the case names the words Metal's validation used, and the claim holds only where
the recording's message contains them. An unexercised leg documents nothing. So the claim buys an
explanation in the report, never a pass, and it cannot be made at all unless the validated leg
really ran.

**A case makes a call Metal's validation refuses only where that call is its question.** What plain
Metal does after such a call is not documented, so an answer recorded behind it says nothing a
program may count on. `validated-refusals.txt` names the cases that ask for the refusal itself, and
`tests/validated_refusals.rs` fails where a recording holds a refusal and its case is not named, or
a named case's recording holds none. Validation's advice (a redundant call, an unused binding) is
no refusal.

**A case that faults the GPU ends the command.** The first command buffer of the native side that
ends in a timeout, a page fault, a revoked queue or another fault of the GPU stops the process,
which names the case and the row it was in, and exits 86 (`src/gpu_fault.rs`): no second run of the
case, no other leg of it and no case after it, so one mistake hangs the oracle's GPU once at most.
An error a case asks for, such as a copy of a memoryless texture, is recorded as before.

**A shader without an end is no fault to Metal.** Its command buffer never completes, and the GPU,
which draws the desktop too, stays with it until the process is killed, so run `record` under a
bound that kills it. `record`, and a `replay` of one case, print `row ROW` as the case begins each
row and `ended SITE` behind each site it emits, a row's behind its work: the row begun and not
ended is where it was. No row of the two files may leave out a function constant its function reads:
Metal leaves its value undefined, and a kernel that branched on one had no end.

**A pass must declare what it reaches through an argument buffer alone.** Such a resource lies in
memory Metal holds for a pass only where the encoder was told of it, by `useResource:usage:` and
its kin or by `useHeap:`; without the call the access is a page fault, which ends every program's
work on that GPU. The runtime reads the resource all the same, so a replay does not show the
mistake. Both sides therefore keep what each argument buffer names, by the buffers it names in turn
too, and end the run before a pass that may reach a resource nobody declared is encoded
(`src/residency.rs`). An address the case writes as plain words, and what the commands of an
indirect command buffer bind, are not seen.

`record` takes the validated leg in a **child process** of the command, under `MTL_DEBUG_LAYER=1`
with `MTL_DEBUG_LAYER_ERROR_MODE=nslog`. Two reasons, both measured rather than assumed:

- Metal reads `MTL_DEBUG_LAYER` as it initialises, so one process cannot run both legs.
- Metal's validation reports by assertion, and its **default** error mode ends the process.
  `nslog` is the one mode that reports every check and lets the call run, so the suite's own
  process never has the layer on and no assertion of Apple's can end a record run.

The child announces each call it makes on its standard error, so Metal's own output and those
markers interleave in order and each complaint is attributed to the call that provoked it. Nothing
is matched against Apple's wording, so a check in a release the suite has not seen is still
recorded. `NSLog`'s timestamp and process prefix are stripped, because a recording holds nothing
host-specific.

A Metal-less host reads the validated fact out of the recording like everything else, so the axis
is as portable as the rest of a case.
