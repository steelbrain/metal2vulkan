# metal2vulkan-conformance

The Metal conformance suite. It makes one sentence executable:

> We are a Metal implementation. Any difference from Metal is a bug, unless we announced it.

A case is written once, against one vocabulary, and run by either side: native Metal on macOS, and
`metal2vulkan-runtime` on whatever Vulkan device the host has. Each run emits a **transcript**: a
tree of named sites holding what a Metal program can observe. Metal's answer is **recorded** on a
Mac, once per case, and **replayed** anywhere — the replay leg needs no Metal at all.

Comparison is exact by default. A loosened field names either a degrade notice's code or an entry of
`docs/API.md`'s accepted differences, and the comparison fails where that entry is gone or the
notice did not fire. A site may name several, since which of them a venue announces is its device's
answer: the difference is justified where any of them holds.

**Every degrade notice our side announces must be one the case names**, or the case is divergent.
Metal announces none, so a notice of ours is always a difference, and the only thing that can
account for it is the case naming its code. The codes a case names are a set and the notices its run
announced must be a subset of it: declaring one code never excuses another's. A code the case names
whose notice this run did not announce is the other direction, and is reported as an unfired
allowance rather than failed: a note of what a device lacks is announced on that device alone.

**The one set of notices no case names is the device's own arithmetic.** The owner's rule
(AGENTS.md, rule 1) makes the GPU's native arithmetic and value answers the contract — `float` and
`half` maths, NaN bits, denormals, minimum and maximum, rounding, texel, vertex and colour
conversions, sampling and filtering, resolves. Where the device has a native form it is the only form the
runtime builds, and the note that says so fires in nearly every case that computes, converts or
samples. So the suite declares those notes itself, at the notices site, for every case:
`replay::NATIVE_NOTES` lists them, chosen from the notes' own documentation (the translator's
`PrecisionNote`, under the suite's own `Degradation` codes), with the rule for what is in it and what is not.
They are held to a case declaration's rules — the notices site alone, justified only where the code
was announced — and they never count among the allowances a case named, so a native note a run did
not announce is not an allowance that never fired. A note of what the device **lacks**, of an
emulation's own precision, or of a Metal form not measured or not built is not in the set, and a
case that provokes one still names it.

**They declare nothing about a value.** Every value still compares field by field, and comparison
is never widened for the whole suite. A value the device's native answer moves is a divergence at
its own site. Nearly every note of the set says in its own documentation that validation derives no
tolerance from it, and the suite loosens no value by such a note either: that would be the suite
overruling the product's stated contract. So the site is a `known-gaps-rt.tsv` row, scoped to the
venue whose device answers so, that says what differs, whose answer it is, and whether the note's
recorded bound covers it. A tolerance justified by a note is for a note whose documentation gives a
bound validation may hold, and is never wider than that bound.

A tolerance may name one element of a byte region rather than the whole site: the element's path is
the site's and its byte offset in the region, `case/pass-0/words/24`; every other element of the
region still compares exactly.

The replay's report says what each row used of its case's allowances, a line a row
(`allowed: CASE on DEVICE: ...`): for each bound and its justification, how many of the case's sites
needed it, and the largest difference it let through. A bound no venue needs goes, and one that is
wider than its documented bound comes down to it, never to the number one run gave.

A site where plain Metal answered a call and we returned a typed error is a **refusal**, and no
allowance can make it anything else: it counts in its own verdict and is never compliant.

That holds **wherever in a case** the refusal happened and **whatever shape Metal's answer** at the
site has. Our side's answer has one shape — a typed error, which a `Failure` can only record as an
`Err` — and Metal's has every other shape there is: a value, a tree of facts whose own value is
absent, a digest with no value beside it, a fact about what did not happen, or the answer of one
`Work` program whose many steps are a single call. Only two of Metal's answers are not a refusal of
ours: its **own** error, where the difference is between the errors, and the one fact that says
Metal never came back from the call, which is its own verdict. A refusal that arrives as a shape
mismatch instead is a bug of the suite's rather than a finding about Metal; it went unseen four
ways in this round, and each way lost both the refused count and the ledger row.

A refusal the **venue** honestly cannot answer is not a gap of ours and reads `lacks-feature`
instead. That fact rides in the failure's own recorded value, beside the typed error, so it reaches
the comparison wherever in a case the refusal happened: a case whose site is one node but whose rows
are many names the row in its abort and pushes the node at the site, and filing the fact under a
path the case states twice is how one run came to score the same missing extension `refused` in one
family and `lacks-feature` in another. A getter whose answer is the device's limit reads the same
way where the device refused the work of Metal's size as its gap: a tile state whose descriptor
states no limit answers the device's `maxTotalThreadsPerThreadgroup`, below Metal's 1024 where the
device holds fewer threads of the pipeline, and its tile dispatch of Metal's threadgroup is refused.

A replay names each case on the standard error stream before it starts (`replaying CASE`): where a
case hangs the device or ends the process, the last such line names it. The report itself is
printed when the last case has ended.

`--part K/N` replays every N-th case from the K-th on, so N processes replay the suite at once and
each reports its part: `scripts/lavapipe-image/lavapipe-image replay` runs four.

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
loses a colour write now and then (RADV on RDNA3; the runtime's README, Known gaps of textures). Where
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

## This crate is not the validation suite

The harvested corpus, the stored observations, the corpus index, the censuses and audits and the
executors all belong to `metal2vulkan-validation`. None of it is this crate's business, and this
crate depends on none of it. What it uses from outside is `metal2vulkan-runtime`, the translator's
public API, `metal2vulkan-devtools` for fixture paths and `llvm_assemble`, and, on macOS,
`objc2-metal`.

The suite's own cases are its **case set** (`src/cases/`). Its recordings are its own, in
`recordings/`, in its own format; they are not observations and they enter no census.

One family reads the validation crate's **authored cases** as data. An authored case over a committed
fixture states every byte its shader reads, and which bytes are its answer, so `programs` dispatches
it and compares with a recording of its own. `programs.tsv`, which
`scripts/conformance-programs/programs.py` writes, lists every such case and says which the suite
runs, what another waits for, or why it is left out. 139 rows compute what the specifications state a
bound for and no one answer, such as `sin(x)`, a decoded sRGB texel or a bicubic sample:
`program-columns.tsv` says which function each element of their answers is and of which operands, and
`float_columns` compares each element under the sum of Metal's bound and Vulkan's, or under the bound
`docs/API.md` records for the note the access announces, or counts it as left out where nothing states
one answer. 75 rows the family can run still wait for such a bound, on the device's linear filter or
the coordinate it picks a texel at for the most part. A row that differs is rerun by its case's name alone
(`conformance replay program-NAME`, one case a fixture); its site is the authored case's name, and
`src/cases/programs.rs` says where its inputs and its shader's source stand.
The kernels that only Rust tests ran have rows of the suite's own instead, `fixture-kernels.jsonl`,
in the authored cases' terms, with their values written as numbers; `src/cases/fixture_programs.rs`
states the form. `fixture-draws.jsonl` holds the render passes of their vertex, fragment and tile
functions the same way, for `src/cases/fixture_draws.rs`.

A case may read committed Metal measurement files under `fixtures/public/` (`measured`). Those are
our own measurements over our own fixtures, which is what the boundary allows; a case never edits
one.

## Layout

| Module | What it is |
|---|---|
| `transcript` | The record shape: a tree of sites, each a value, its shape and an optional digest |
| `allowance` | The justification a loosened field must name, checked against the degrade catalogue and `docs/API.md` |
| `float_columns` | The bounds the two specifications state for a shader's arithmetic, by the function each element of an answer is |
| `compare`, `diff` | Field-by-field comparison, and the diff that names the leaf that moved |
| `verdict` | Exact, announced, divergent, refused, unrecorded, and per venue "lacks the device feature" |
| `recording` | A case's Metal answer, keyed by chip, macOS build and the release whose Metal it is, with its runs and its outcome set |
| `case` | The case API and the vocabulary both sides answer in |
| `rt_side` | `metal2vulkan-runtime` as a side |
| `metal_side` | Native Metal as a side (macOS only), which record mode runs |
| `validated` | The second oracle: the same case under Metal's API validation layer, in a child process |
| `residency` | What each argument buffer of a case names, and the check that a pass declares it before anything is encoded |
| `cut_work` | Every case replayed with its work cut into more command buffers than it made |
| `moved_blocks` | Every case replayed with its Shared buffers' memory moved ahead of each commit |
| `second_process` | Every case replayed in a second process, over the first one's cache directory |
| `part` | What the replays of those three come to beside the recordings and the known gaps |
| `late` | The translations the host held up past the translator's deadline, and the one more run their case gets |
| `lost_writes` | The colour writes a driver loses now and then, and which difference passes for one |
| `record`, `replay` | Taking Metal's answer, and comparing a run against it |
| `report` | Verdict counts and the matrix of case against venue |
| `work`, `rt_side::work`, `metal_work` | The copy-and-fill vocabulary a case states as data, and the two sides that run it |
| `measured` | The committed Metal measurements a case reads, under the public fixtures |
| `argument_encoders` | The argument-encoder vocabulary: what a case asks an `MTLArgumentEncoder` to do, and the layout facts it can observe without a host's own addresses in them |
| `function_bindings` | What a function's reflection says its arguments are: `MTLBinding` and the type tree under it |
| `reflected_programs` | The pipelines a case reflects whole, by their functions, constant values and vertex or stage input descriptor, and a library's own reflection of a function |
| `opencl_arguments` | A dispatch of a pipeline of OpenCL mode, its arguments in the kernel's order |
| `api_probes` | The probes of Metal's own objects, one a case, and the names their answers go under |
| `consumers_calls` | The programs over calls the runtime does not have, one a case, the refusal each answers on the runtime's side, and the Metal source of their functions |
| `memory_probes` | The probes of memory the host and the GPU both reach, one a case, and where each reads and writes |
| `handler_probes` | The probes of a queue's handlers, one a case: the command buffers around one that blocks, the log their handlers keep, and the calls made inside one |
| `resource_probes` | The probes of heaps, argument buffers and a compute encoder's state, one a case, and the numbers they run with |
| `order_probes` | The probes of queues, events, buffer textures and indirect commands, one a case, and the commands they encode |
| `program_probes` | The probes of whole programs over queues, heaps, argument buffers and SIMD groups, one a case, and the numbers they run with |
| `chain_probes` | The probes of what one part of a program leaves to the next, one a case: a parallel render encoder's children, events, an error between command buffers, a heap's place, threads; and the numbers they run with |
| `indirect_commands` | The indirect-command-buffer vocabulary: the descriptor a case states whole, and each command as the list of setter calls the host makes on it |
| `known_gaps` | The ledger of open gaps — a refusal or a divergence, per venue — held in both directions; it sets the exit status, never a verdict |
| `shader_programs` | A case as rows of compute passes: each row's kernels, buffers, argument-buffer words, textures and grid, and what it compares |
| `cases` | The case set itself, one module per family |

## The case set

| Family | What it compares | Metal's answer |
|---|---|---|
| `pass_bytes` | The words a compute pass wrote, exhaustively over a small input space | run on Metal |
| `math_routines` | The words `frexp` and `ilogb` write, scalar and per lane, over both widths | run on Metal |
| `nan_integer_conversions` | The words a kernel and a fragment function write for MSL's conversions of NaNs and of other values from `float` and `half` to every integer width, signed and unsigned, compiled with fast math off and on | run on Metal |
| `stage_in_regions` | How a stage-in region clamps a dispatch's indices, which elements a dispatch fetches where none was set, what `[[grid_origin]]` and `[[grid_size]]` read, and a region the GPU wrote into its buffer | run on Metal |
| `refused_constants` | Whether Metal makes a kernel that reads a program-scope constant copied whole from another, chosen by a function constant, worked out by a library function or a loop, or read across members (it does not); constants converted from other types, saturated sums, turned words and absolute values written out, halves of the lanes of one, a table cleared and then filled beside others, constants that hold the addresses of others, and those of a library built without optimization, which it does; structs of pointers of any space that a function returns and that a word chooses, and such pointers compared and made integers | run on Metal |
| `extended_range_planes` | A two-plane extended-range texture joined into one and split back again | run on Metal |
| `extended_range_slices` | What a kernel reads back of each of three slices of an `RGB10A8_2P_XR10` array and of its sRGB twin, written in another order | run on Metal |
| `rgb10a2_srgb` | What a kernel reads, writes and samples of Apple's padded 10-bit sRGB format, and what a full-screen draw stores into it | run on Metal |
| `texture_buffer_fills` | Which bytes a fill changed over a texture made on a buffer | carried; `fillTexture:` is Apple SPI |
| `texture_fills`, `sample_fills` | Which bytes a texture fill, and a multisample sample fill, changed | carried; the per-format digests are the probes' own truncating formatter's, on an Apple M4 |
| `texture_fills`' heap runs | Every byte of the heap one two-plane fill changed, where the per-format digest elided the run | run on Metal, through the fill's SPI selector |
| `two_plane_heap_blits` | What a blit moved between two-plane textures placed in a heap | run on Metal |
| `heap_plane_targets` | What a fragment function reads, through programmable blending, of an `RGB10A8_2P_XR10` target placed in a heap over a texture rendered just before it, twice in one command buffer | run on Metal |
| `heap_first_uses` | What a pass draws where one of its draws is the first use of a heap texture over the bytes an earlier draw reads, by slot, by `useHeap:` and beside a target of the same heap; and what a copy behind such a pass changes | run on Metal |
| `resolve_read_only` | Every byte of the buffer under a shader-read-only texture that a pass resolved four samples into, directly and through a view of it, and a blit's read of the texture in the same command buffer | run on Metal |
| `two_plane_copies` | What a blit or a fill moved across a two-plane surface's rows | run on Metal where the case fills nothing; carried where it does (`fillTexture:` is Apple SPI) |
| `mesh_draws` | The texels each mesh threadgroup's primitive drew, and the grids Metal draws nothing for | run on Metal |
| `mesh_object_lengths` | What an object function finds in the threadgroup memory its encoder gives it, between draws that change its lengths and in an indirect draw | run on Metal |
| `mesh_barriers` | Whether a reader draw sees a writer draw's words across a memory barrier | run on Metal |
| `mesh_commands` | What an indirect command buffer's own-state mesh commands drew, and what two commands with no barrier between them determine | run on Metal |
| `surface_fills` | Which bytes one private texture fill changed over a surface's plane or a buffer | carried; `fillTexture:` is Apple SPI |
| `surface_textures` | What a texture of an ordinary format over a `'BGRA'`, `'RGhA'`, `'420v'` or `'x420'` surface's plane reads back, by `getBytes:` and by a blit, after `replaceRegion:` wrote it | run on Metal |
| `surface_views` | What a kernel reads of such a texture through views in other formats of its texels' bytes | run on Metal |
| `surface_turns` | What the CPU, under a lock, and the GPU, by a kernel, read of one surface they write in turn: by draws, blits and locks, through one texture and through two, on two queues, with textures made after the writes and let go behind them, and of two surfaces by turns | run on Metal |
| `texture_view_casts` | A cube viewed as a 2D array (every level and face, and some) and as a 2D texture, a 2D texture as a 2D array, and six slices of a square 2D array as a cube: the view rendered into and the parent sampled, then the parent rendered into and the view sampled, and the view's type, levels and array length | run on Metal |
| `indirect_private_types` | An indirect render command's read-back for each primitive type | carried; the getters are private |
| `pixel_samplers` | A pixel-coordinate sampler's samples, through a slot, an argument buffer, a normalized control and a constexpr sampler | run on Metal |
| `programs` | What 142 of the fixtures' kernels compute, over the inputs 499 authored cases state: integer and packing functions, conversions and comparisons, half division of every pair of values, reads, samples, gathers and level queries of every texture shape, texture and buffer atomics, SIMD-group and quad-group functions, function constants, argument buffers, stage inputs and cooperative tensors | run on Metal |
| `fixture_programs` | What 991 kernels of 186 fixtures that no authored case dispatches compute, over the inputs `fixture-kernels.jsonl` states: thread and threadgroup positions, SIMD-group and quad-group functions beside branches and loops whose threads part, threadgroup memory of 32 KiB and as numbers of two types, loops and accesses behind comparisons, constant and argument buffers at offsets, vectors and matrices in memory, words a dispatch stores and loads again beside buffers it only reads, texture reads, writes and samples by every argument form, and program-scope constants | run on Metal |
| `fixture_draws` | What the vertex, fragment and tile functions of 199 fixtures that no authored case draws leave, over the passes `fixture-draws.jsonl` states: outputs of every form and format, blends and write masks, depth and stencil tests, partly covered and helper fragments, discards, sample masks and each sample of a multisampled target, buffers and textures the stages write, and reads of the attachment; stage inputs linked by lot and post-tessellation functions over control points drawn by lot (`scripts/drawn-programs/stage_links.py`, `patch_points.py`); and tile functions, fragment imageblocks, post-depth coverage, vertex amplification and rate maps, which the runtime refuses | run on Metal |
| `slot_argument_samplers` | A bound texture sampled and gathered, and one of two bound textures sampled, through the sampler an argument buffer holds | run on Metal |
| `quad_handles` | The texel a sample with an implicit level reads, and the levels `calculate_clamped_lod` and `calculate_unclamped_lod` answer, where the pixels of a quad each choose their own texture, of an argument buffer and of an array of bound ones, of one size and of four | run on Metal |
| `shader_handles` | What a kernel reads, samples and writes through textures, samplers and pointers it finds at run time: at constant and picked places of argument buffers in an array, in its own arrays and structs, by a choice between an argument buffer's and a bound one or between two bound arrays, and in the merged members of two argument buffers; the atomics, reads and level counts of an argument buffer's textures; and run-time offsets at a pixel sampler | run on Metal |
| `shader_calls` | What kernels answer through visible functions of another library, one that calls itself and one given an argument buffer as plain memory, and one whose calls reach a dynamic library's functions by name and through an address the thread picks; a thread-local global's words, and a loop whose back edge is an inner loop's too, in the forms of compilers other than Metal's front end; the texels read beside a sample that never runs, whose sampler is `undef` in the AIR | run on Metal |
| `drawn_objects` | What draws read of the objects a program binds: each object of a draw let go of after its encoding and before the commit (the vertex and index buffers, indirect arguments, the texture, and the sampler, pipeline and depth/stencil states); a shared and a managed texture written with `replaceRegion:` between two draws, whole, in part, before the second draw's commit, and after a pass or a blit wrote the rest, and the same of a texture over a shared and over a managed buffer; and an anisotropic sampler's levels, finer than an isotropic one's, over a texture seen 16 to 1 | run on Metal |
| `reads_by_format` | What a fragment function reads of the colour it draws over, `[[color(0)]]`, in targets of four formats one after the other in one program, whose pipelines and targets live on or are let go of in between | run on Metal |
| `plane_textures` | Three textures of one, two and four bytes a texel over one plane of a surface, each reading what a blit or a pass wrote through another; a pass of four samples resolved into a texture over a surface and into one of its own memory; and which bindings the reflection of a post-tessellation vertex function's pipeline names | run on Metal |
| `host_texels` | What `replaceRegion:` and `getBytes:` reach: a shared and a managed texture written by the host, whole and in part, between command buffers of two queues, each of which reads the write; and three textures of one, two and four bytes a texel over one plane of a surface, each written by the host and read by it and by a blit through all three | run on Metal |
| `surface_targets` | What render passes leave in textures over a surface's planes: a clear, a load and draws inside a scissor into a surface of each format a compositor draws into (8-bit and its sRGB twin, 10-bit, extended-range 10-bit and half float), and the luma and chroma planes of a 4:2:0 surface of 8 and of 10 bits, one alone and both in one command buffer; and a kernel's and a fragment function's writes into surfaces of one plane and into the planes of a 4:2:0 one, whole and in part | run on Metal |
| `surface_composites` | What a pass that draws a surface reads of it: three frames over one kept surface, each redrawing what changed inside a scissor; a surface that a pass, a blit or a kernel writes, a draw reads and the next write replaces, in one command buffer; and surfaces one queue draws and another composites behind the values of a shared event, committed in either order | run on Metal |
| `pipeline_reflection` | What a render pipeline's reflection says of its functions' arguments: a vertex descriptor's buffers, a struct's members, an argument buffer's textures, samplers, a written texture and a texture buffer, in both stages | run on Metal |
| `unset_descriptors` | Pipelines whose vertex or stage input descriptor lays out a buffer and sets no attribute, at strides and steps Metal refuses beside an attribute: what vertex functions with and without a buffer of their own draw, a kernel writes and the reflection lists, beside a descriptor whose attribute the function never reads | run on Metal |
| `drawn_words` | What a post-tessellation function reads of its patch, instance, base instance and attributes (a `Constant` layout's, one stepped by several instances, and 8- and 16-bit integer ones), and `[[primitive_id]]` behind it; the words a fragment function's float atomics count beside helpers and discarded pixels, and those a SIMD-group barrier orders; the vertex and fragment forms of a converter; and whether pipelines of the packed 10-bit colour formats are made | run on Metal |
| `mesh_resources` | What an object function and a mesh function read of the buffers, inline bytes, textures and samplers bound at their own slots, by the setters of one slot and by those of a range, with an offset moved and with LOD clamps | run on Metal |
| `mesh_simd_groups` | What SIMD-group and quad-group functions answer each thread of an object and a mesh function, at threadgroups of one SIMD group, two, and one and a part | run on Metal |
| `shader_words` | The words a kernel makes of the program's own constant tables (past 16 KiB, walked, picked, beside a loaded pointer) and of constants divided by, or left without, a function constant's value; of SIMD-group operations beside 32 KiB of threadgroup memory and over NaN lanes; of bytes moved and pointers kept around a bound address; of packed pixels stored to a buffer and OpenCL C's `mad`; of 16-bit integers an imageblock slice writes to 8-bit channels; in the forms of AIR 1.8, 2.1, 2.4 and 2.9 and with debug info; of structures passed by value without optimization; and of each integer function and operator of each integer type, some 2,800 expressions, with one operand a literal; and of a thousand expressions a compiler's pattern tables look for, with every operand computed | run on Metal |
| `pixel_downscales` | A linear downscale by eight through a pixel-coordinate sampler, at seven texture sizes | run on Metal |
| `chroma_pairs` | What a copy of a 4:2:2 chroma-pair texture moved, and what a kernel's `read()` of one answers | run on Metal |
| `ycbcr_textures` | What Metal says about every two-plane YCbCr format's descriptors, and its `read()` of a `420v` surface's texels | the descriptors run on Metal; the texels carried, a YCbCr texture needs an IOSurface |
| `ycbcr_bytes` | What a kernel reads through a view of a `420f`, an `xf20` and a `444f` surface's texture in the sRGB twin of its format, and through one as a 2D array of its slice; and the copies of such a texture's bytes: `getBytes:`, `replaceRegion:`, blits with a buffer, which move the luma plane, and blits between two such textures | run on Metal; a surface's texture needs an IOSurface |
| `ycbcr_minify` | Where a minified 10-bit YCbCr texture's linear footprint puts the switch, along each axis | carried; a YCbCr texture needs an IOSurface |
| `ycbcr_plane_samples` | What a kernel's `read()` of each texel and its `sample()` under six sampler states answer of an `RGB8_420_2P` texture over a `420f` surface and of `RGB8_444_2P` and `YCBCR8_444_2P` ones over `444f` surfaces, the formats the runtime holds as their planes, over noise codes, and a linear sample's over a smooth gradient; the same of `YCBCR10_420_2P` over an `xf20` and an `x420` surface and of `YCBCR8_420_2P` over a `420v` and a `420f` surface; a linear and a nearest sample under mirrored repeat and under mirror clamp to edge over each of those surface sets, from three texels before the texture to three past it; their gathers of each component; and a gather of an ordinary texture through an argument buffer while such a texture lives | run on Metal |
| `ycbcr_layouts` | What a kernel's and a draw's `read()` of each texel and nearest and linear `sample()`, and a kernel's `gather()`, answer of `YCBCR10_422_2P`, `YCBCR8_422_2P` and `YCBCR10_444_2P` textures and of their `_sRGB` twins, over surfaces of noise codes of even and odd sizes, the 10-bit formats under each range and matrix; and a kernel's samples past the edges under each address mode | run on Metal |
| `ycbcr_plane_targets` | What a render pass leaves in the two planes of an `RGB8_420_2P` texture over a `420f` surface and of an `RGB8_444_2P` texture over a `444f` surface, made for rendering: a clear and a load, with and without a solid draw through a scissor, a draw of a colour past `[0, 1]`, beside a smaller attachment and beside none, past one 32-pixel step and inside it, every byte of the surface read back after the pass; a sweep of 2 x 2 groups drawn one texel at a time, whose chroma means land on chosen fractions of a code; and whether Metal makes such a texture of an odd size, of each usage | run on Metal |
| `two_plane_usages` | Whether Metal makes an `RGB8_420_2P` and a `YCBCR8_420_2P` texture over a `420f` surface, and an `RGB8_444_2P` and a `YCBCR8_444_2P` one over a `444f` surface, for shader read, write and render target together, for write and render target, for render target alone and for write alone, and the ten-bit 4:2:0 ones over an `xf20` surface for shader read and write; the usage each answers; and what a kernel's `read()`, a kernel's `write()` and a pass's draw leave in it | run on Metal |
| `extended_range_multiply` | What a multiply blend (`DestinationColor` and `Zero`) leaves in both planes of an `RGB10A8_2P_XR10` target over three clears, for masks inside `[0, 1]`, at its ends and past them, with alpha multiplied, with alpha kept, and under a write mask | run on Metal |
| `compressed_render_targets` | What a kernel's `read()` and a nearest `sample()` answer of every texel of an `ASTC_4x4_LDR` texture made for `ShaderRead`, for `ShaderRead` and `RenderTarget`, and for `Unknown` usage, and the usage each answers. A pass that attaches such a texture is outside Metal's contract and no case runs it (the probe `compressed_render_targets.m`) | run on Metal |
| `compute_threadgroups` | What the threads of a 32-, 64- and 1024-thread threadgroup wrote through a simdgroup shuffle | run on Metal; the over-limit row carried from an Apple M4 |
| `compute_orders` | What a grid's threads see and in which order one encoder's dispatches run: grids that are not whole threadgroups, 70,000 threadgroups along an axis, a grid with an empty axis, an indirect grid the dispatch before wrote (in a serial encoder, and behind a barrier of a concurrent one), a read through an argument buffer's pointer before the next dispatch writes there, two heap buffers that share bytes, and `setBytes:` of 16 KiB | run on Metal |
| `self_pointing_structs` | What kernels read through structs that point to their own type (a list, a pair in turn, a tree, an array of branches, a list of constants, a struct held by value that points back to its holder, an argument buffer of lists), and what a pipeline's reflection says of each | run on Metal |
| `linked_functions` | What a kernel computes through the functions its pipeline links: by name, defined with other types than declared, under a specialized name, compiled to a binary, added to the made state, through tables whose resource IDs an argument buffer holds, through a pointer and a table returned in a struct, through ones passed on as arguments, and through pointers chosen at run time; what a kernel reads of a function constant without a value; and which of these creations Metal refuses: two arguments a constant puts at overlapping indices of one table among them, of every kind of argument | run on Metal |
| `table_draws` | What draws write through a visible function table of the vertex stage and one of the fragment stage, where tables, unset entries and the pipeline change between the draws of a pass and between passes, and through functions added to a made pipeline | run on Metal |
| `shader_linked` | What kernels compute through linked functions that recurse in frames of 8 to 64 words, through callbacks of two libraries over a table of buffers in thread memory, out of a thread's array of 256 KiB, and that name buffers, a texture, a sampler and threadgroup memory at program scope | run on Metal |
| `command_pipelines` | Which pipeline states Metal makes with `supportIndirectCommandBuffers` where a linked function reads or only declares a texture or a sampler argument: render, mesh and compute states, over the attachments, write masks and fragment functions that keep or drop the value read | run on Metal |
| `kernel_encoded_commands` | What the commands a kernel or a vertex function encodes into an indirect command buffer draw and compute: draws, indexed draws, patches and dispatches, over buffers, indices, factors, counts, primitive types, pipeline states and argument buffers the function reads itself; what its resets leave; and the dispatch regions a kernel's inputs report | run on Metal |
| `encoded_command_forms` | What points, lines, 32-bit indexed triangles and mesh draws a kernel encodes leave, each command with buffers, object threadgroup memory or a pipeline state of its own; the sizes a kernel reads of two command buffers, and dispatches copied from one to another; buffers bound by the addresses in an argument buffer; and whether Metal makes a state whose fragment function reads what its mesh function does not write | run on Metal |
| `shader_command_encoders` | What commands a shader sets in part leave, the host or the executing encoder having set the rest: dispatches whose kernel sets every state, only the buffers, only the dispatch, an imageblock size or a stage-in region, copies of commands and a reset; draws whose kernel or vertex function sets only the buffers, the draw, an indexed draw or a patch draw; indexed draws of each primitive type; mesh draws; and what a kernel writes beside commands nothing runs | run on Metal |
| `shader_patches` | What patch draws hand a post-tessellation vertex function: a patch's control point count, its patch, instance and base instance IDs, and the control points an index buffer names | run on Metal |
| `shader_meshes` | What a fragment function reads of a mesh function's members under a function constant, of the amplification's inputs, slices and viewports, and of data of one to four lanes, `bool`s among them; what object and mesh functions compute over their simdgroups and quads, read of the threadgroup their draw states and ask of a texture; and the vertex a mesh primitive's flat inputs are read from | run on Metal |
| `mesh_primitives` | The order a mesh draw's primitives reach a pixel in and the ids they carry, under an object function and without one, some culled and fewer counted than written; the positions, the grid and the threads an object function reads; and what mesh and object functions made with constant values draw | run on Metal |
| `stitched_functions` | What two functions the device stitches of a library's stitchable ones say of themselves, and what kernels that call them compute | run on Metal |
| `written_arguments` | What kernels read through an argument buffer another kernel wrote a texture into, and through a pointer one argument buffer holds to an array of others | run on Metal |
| `debug_info_library` | What a kernel of a library compiled with full debug info computes | run on Metal |
| `queue_orders` | The order of two command buffers enqueued in one order and committed in the other, which waits answer while a completed handler runs, what the next command buffer's status is meanwhile, GPU signals and waits of event values 2^32 and more apart, which times a command buffer tells while an event holds it, in its scheduled handler and while the GPU runs it, and that its GPU times span all its encoders and none of the host's encoding | run on Metal |
| `refusals` | A kernel made with a constant's value of another type, or for a constant it does not read, and the kernel made right after; textures over a buffer and a texture buffer in a placement heap that end at the memory's last byte and past it; host waits for an event that end with their value not reached, beside those that are met | run on Metal |
| `memory_probes` | A no-copy buffer over the program's own pages: what a kernel, a blit, a pass and an indirect dispatch read of bytes written before the commit, what the program reads of the GPU's writes in the completed handler and after it, what holds the buffer until its deallocator runs (an uncommitted command buffer, command buffers of two queues, a texture of it), what the host reads and writes at two shared events inside one command buffer, two buffers over one range used in turn, and pages mapped anew at one address; `replaceRegion:` ahead of command buffers of two queues and `getBytes:` while a command buffer waits; and a Managed texture the host and the GPU write in turn | run on Metal |
| `handler_probes` | While a completed or a scheduled handler blocks: whether the command buffers committed behind it, on its queue and on another, run, what status each reads, which of their handlers run and whether a wait returns; and the order, and how many at once, in which one queue's handlers run; and what a commit, a wait, an upload and a readback answer inside a scheduled handler, a completed one and a shared event listener's block | run on Metal |
| `memory_probes` | A no-copy buffer over the program's own pages: what a kernel, a blit, a pass and an indirect dispatch read of bytes written before the commit, what the program reads of the GPU's writes in the completed handler and after it, what holds the buffer until its deallocator runs (an uncommitted command buffer, command buffers of two queues, a texture of it), what the host reads and writes at two shared events inside one command buffer, two buffers over one range used in turn, and pages mapped anew at one address; `replaceRegion:` ahead of command buffers of two queues and `getBytes:` while a command buffer waits; a Managed texture the host and the GPU write in turn; and a texture over a Shared buffer the host and a blit write at events inside the command buffer that reads it | run on Metal |
| `api_probes` | Fences and queue-stage barriers over compute, render and blit encoders on untracked resources, compute passes of each dispatch type, a queue made from a descriptor and the command buffers of unretained references, shared-event listeners and the value each is handed, the reflection's `MTLArgument` lists, a library function's reflection, `threadExecutionWidth`, device queries that hold on every GPU, functions made through completion handlers, work a completed handler commits, and the ranges `didModifyRange:` names | run on Metal |
| `consumers_calls` | Metal's answers of calls the runtime does not have, whose side is a refusal in the ledger: a device's families, feature queries, limits and list held against each other, a residency set's bookkeeping and the reads it makes resident, the domains and codes of refused creations' errors, the options a library's source is compiled with, the URLs a library's file is opened by, a purged resource taken back, the purgeable states of what shares another's memory, a function stitched of a graph, the timestamps two passes sample, a queue's submission, its finish and the queue its handlers run on (private), a queue's priorities and a pipeline's texture write rounding (private), a depth-stencil state as an argument buffer's member, a stitched library in an archive, a compute descriptor's progress and relief, and, private, what a drawable's texture answers, a 2D array over a buffer, a library of given functions, a device's architecture, and a surface one queue writes and another reads; which textures an Apple GPU makes over a surface, and of two planes in memory of their own, what a texture says of the memory it lies in, command buffers and blit passes of a descriptor, libraries made with a handler, of a file and of a bundle, an argument encoder of a reflected binding, the drawables of a layer in no window, and samples stored with their positions; and, private, which resources of a heap share bytes, a queue told to run nothing or to skip its passes, a held commit, a wait with a time limit, an event by its port, a view at a resource index, a rate map set again, and what a function says of itself | run on Metal |
| `resource_probes` | Textures and buffers of a placement heap apart and over the same bytes, resources released while a command buffer uses them, argument buffers a kernel and a blit wrote, constants and threadgroup lengths changed within an encoder, ragged SIMD groups, a threadgroup 1,024 deep, barriers over a texture, unbound textures, a no-copy buffer's deallocator, a Managed buffer written by both sides in turn, and creations that answer nil | run on Metal |
| `order_probes` | Command buffers one thread enqueued and others committed, handlers in order, waits a host set passes, a signal in the middle of a command buffer, a listener that commits, command buffers of events alone, textures over one buffer used in turn, and an indirect command buffer of several kinds of draw | run on Metal |
| `program_probes` | Command buffers several threads enqueued in turn, one enqueued and dropped, an event several queues wait for, a heap's resources reached through an argument buffer, two buffers over one heap range, an execution range a draw wrote, barriers inside a SIMD group, atomics on a texture an argument buffer names, descriptors reset and replaced, a state made for indirect commands dispatched directly, and a heap range under an array, a target and a buffer in turn | run on Metal |
| `chain_probes` | Six children of one parallel render encoder in three orders of encoding, and its store actions, which the replay joins into one render encoder; three queues that hand a buffer on by an event; an event signalled twice in a command buffer and set by its handler; an error between two command buffers of a queue; a buffer in the place of one made aliasable; functions, pipelines, buffers and command buffers made on eight threads at once | run on Metal |
| `buffer_blits` | Where a blit encoder's buffer fills and copies landed, overlapping ones and short fills from a 64 KiB boundary included | run on Metal |
| `simdgroup_lockstep` | The threadgroup words two loops only a simdgroup's lockstep orders came to | run on Metal |
| `color_write_masks` | Which channels of a texel a draw changes under a write mask of none, some and all of them, and the alpha a blend of factors `Zero` and `One` stores again, with the alpha channel in the mask and out of it and into an sRGB format | run on Metal |
| `blend_sweeps` | Every settable `MTLBlendFactor` in each of the four slots, every `MTLBlendOperation` against six factor pairs and against each other, all sixteen write masks with the blend on and off, blending enabled against disabled, the blend colour at and outside its range, and the `Source1` factors through a second fragment output | run on Metal |
| `fresh_contents` | What a new buffer or texture reads before anything writes it, and after memory that was written was released | run on Metal |
| `command_buffer_errors` | What a command buffer a memoryless texture's blit ended with an error reports, beside the queue's next command buffer, which completes: each one's status and error, the bytes its fills wrote, whether a shared event it signals rises, and whether its `GPUStartTime` and `GPUEndTime` are positive, ordered and one time | run on Metal |
| `managed_draws` | What a draw reads of a managed vertex or index buffer an earlier draw read and that was written since: by the host with `didModifyRange:`, between the draws' command buffers, between the second's encoding and its commit, in part, and in part after a GPU's copy; and by a blit copy, `fillBuffer:` and a kernel, in the draws' command buffer and in others, with no `synchronizeResource:` | run on Metal |
| `managed_first_bytes` | The bytes a blit reads from a new Managed buffer that the program wrote after another command buffer's commit, with no `didModifyRange:` | run on Metal |
| `managed_naming` | Which commit takes a Managed buffer's named range to a second copy: a compute slot, `useResource:`, a vertex slot, a blit source and a reach through the address alone, each against a write after the name, and that last reach on a device that keeps one copy | carried; an AMD Radeon Pro 5300M's table, as the oracle keeps one copy, and an Intel UHD Graphics 630's for the reach over one copy |
| `tiled_textures` | When a texture of a buffer's tiled form takes the buffer's bytes (a blit into the buffer in the first use's command buffer or before it, a use encoded before `didModifyData`, an event wait after or before a blit), what reaches it (a CPU write, `didModifyData`, its own blit, kernel and render writes, which stay in it), what a texture of two and of three levels holds past the first at each take (in `RGBA8Uint` and `RGB9E5Float` too, whose levels each GPU makes its own way), what `getBytes:` reads at every level, and over a Shared, a Private and a Managed buffer whether it is made and of which storage mode | carried; the probe `linear_texture_pitches.m` on an AMD Radeon Pro 5300M and an Intel UHD Graphics 630, as the oracle's buffers do not answer the tiled form |
| `argument_encoders` | What an argument encoder says of a layout, which word of an argument buffer each argument landed in, and what the kernel then sampled through it | run on Metal |
| `function_bindings` | What a kernel's reflection says each argument is: the binding, its subprotocol's fields, and an argument buffer's struct type member by member | run on Metal |
| `reflection_answers` | What Metal reflects of each reflection fixture's functions and pipelines: a function's attributes, patch and constants, as made and specialized; the library's reflection of it; and a pipeline's bindings under vertex and stage input descriptors, tessellation and constants that leave arguments unread; every texture type, integer and `half` texels, raster order groups and a structure five pointers deep | run on Metal |
| `metadata_answers` | What Metal reflects of functions whose arguments' metadata takes a less usual form (`fixtures/public/metadata/`), each source compiled for the deployment targets that write it differently: arguments no instruction uses, ones a constant leaves out or places, structs four deep, members held by reference and by a pointer of no type, outputs that are gated or shared by the views, a tile's memory, buffers at program scope, and a program in the form Apple's OpenGL front end gives one | run on Metal |
| `metadata_draws` | What patches and mesh draws of the same fixtures' functions leave, with and without what a constant gates, and what the draws and the kernel of the OpenGL one leave | run on Metal |
| `indirect_commands` | What an indirect command buffer's CPU-encoded compute and render commands ran: both dispatch kinds, ordinary and indexed draws, the resets, the barriers, an attribute stride, a stage-in region, and the descriptor properties no execution needs | run on Metal |
| `indirect_command_states` | What an indirect command buffer's draws write where the encoder changes its state between executions: cull mode and winding, stencil references, the blend colour, viewports, scissors, depth/stencil states over depths commands laid, the depth bias, and the buffers or the pipeline the commands inherit | run on Metal |
| `color_attachment_maps` | What `setColorAttachmentMap:` changes of a draw through a pipeline the device made, by the map, its time and the pass's property: nothing | run on Metal |
| `cube_reads` | What a kernel's read of a cube and of a cube array answers by face, cube and level, at every texel and outside the texture: floats, words, sRGB codes and depths | run on Metal |
| `long_threadgroups` | What the threads of threadgroups longer than 64 along one axis see: places, threadgroups, what a thread before left in threadgroup memory, and the simdgroups' sums | run on Metal |
| `triangle_layers` | What one draw writes whose vertex function reads each triangle's slice and viewport from a buffer, in a layered pass and in one of one slice | run on Metal |
| `texel_words` | The words kernels write and read in two texture buffers of one heap, and the bytes of textures of unknown usage read through views of unsigned integers | run on Metal |
| `opencl_arguments` | What each buffer-indexed argument of an OpenCL kernel of 25 to 100 of them held for the kernel, and what the kernel wrote through each pointer, in a pipeline of OpenCL mode; and what kernels that read 200, 499 and 901 buffers in one order wrote; each side binds an argument where its own reflection puts it | run on Metal, the mode reached by its selector |
| `opencl_functions` | What a function of OpenCL C that MSL has not answers: `shuffle` and `shuffle2`, the work-group copies, and the maths functions from `acospi` to `tgamma`, each compared within twice OpenCL C's bound | run on Metal, the mode reached by its selector |
| `opencl_kernels` | What a kernel of our own OpenCL C, which Metal's compiler builds, reads of each kind of argument in a pipeline of OpenCL mode, and what the pipeline reflects of it: images read without a sampler, through constant samplers and through an argument's, and written, of one, two and three dimensions and arrays, with their sizes and formats; arguments passed by value, a structure and a union among them; `__local` memory under a barrier and an atomic; a required work-group size; every work-item function of a range at an offset; and conversions that state their rounding or a saturation | run on Metal, the compiler and the mode reached by their selectors |
| `opencl_types` | What a pipeline of OpenCL mode reflects of an argument whose type OpenCL C has and MSL has not (a vector of 8 or 16, a `double`) | run on Metal, the mode reached by its selector |
| `reconvergence` | The nearest and trilinear samples at the implicit level of detail and a fine derivative pair, after each construct a fragment reconverges from and through a texture a ternary on two handles chooses; the trilinear sample is a site of its own, since its bits are the device's filter | run on Metal |
| `quad_helpers` | What a fragment's quad votes, ballot, `is_first` and active mask, and its simdgroup sums, minimum, maximum, bitwise reductions, votes and lane counts answer over quads a triangle covers in part, each before a derivative its helpers still compute; the simdgroup functions over one partly covered quad alone | run on Metal |
| `unmatched_varyings` | Whether a render pipeline links whose fragment input reads a varying at another numeric class, bit width or component count than its vertex function writes it, or at a key no output writes, and the bits such an input reads where it links | run on Metal |
| `shared_exponent_draws` | The `RGB9E5Float` word a draw stores for a `half4` output converted from a `float4`, a `half4` output loaded as it is (every bit pattern), and a `float4` output, with and without fast math | run on Metal |
| `storage_alias_writes` | The bytes a kernel's and a fragment function's `access::write` store into a `BGRA8Unorm`, `A8Unorm`, `BGR10A2Unorm`, `RGBX8Unorm`, `RGBX16Float`, `BGR10_XR` and `BGRA10_XR` texture, the formats the runtime writes through a storage alias where the device does not store them | run on Metal |
| `handle_writes_by_commands` | What a kernel an indirect command buffer's command dispatches stores into a texture it reaches through an argument buffer, in each format of `storage_alias_writes` and in a level that is not its first: where both commands of the range dispatch, and where the second holds nothing |
| `late_aspect_stores` | The depth and the stencil a pass keeps or resolves whose attachments state `MTLStoreActionUnknown`, their store actions given after the last draw, one aspect's unlike the other's | run on Metal |
| `descriptor_array_writes` | What a draw fetches and blends under a render pipeline whose attribute, layout and colour attachment arrays were written by assignment: copied, put back by nil, and after the vertex descriptor's `reset` | run on Metal |
| `multisample_reads` | What a kernel reads of each sample of a multisampled texture and of a layer of a multisampled array, of every type of texel and of depth, at 32-bit and at 16-bit coordinates | run on Metal |
| `pull_model_reads` | What the pull-model `interpolant`'s four methods read at one and four samples, perspective and not, and from a branch and a loop | run on Metal |
| `interpolant_types` | What the same four methods read of an `interpolant` of every type, `float` and `half`, alone and in vectors, perspective and not | run on Metal |
| `nil_texture_slots` | What a vertex and a fragment function answer beside a texture slot nothing was ever bound at | run on Metal |
| `attribute_classes` | Whether Metal makes a pipeline state of each format for an attribute declared as each of eight types, read by a vertex function, a kernel's `[[stage_in]]`, a patch's control point and a patch, and what a vertex function reads of a 32-bit integer cast to a float and of an integer cast to a narrower one, in a library built for macOS 26 and in one for macOS 11; integer formats of the other sign than an integer attribute's are left out | run on Metal |
| `vertex_unread_attributes` | What a vertex function fetches under a vertex descriptor of more attributes than it declares, and whether a state is made of one that lacks its own | run on Metal |
| `whole_copy_pairs` | Which levels and slices `copyFromTexture:toTexture:` moves between textures of unlike sizes, level counts, slice counts and types | run on Metal |
| `target_views` | What passes and copies reach through views of some slices of a multisample and of a 1D array | run on Metal |
| `bicubic_formats` | Metal's bicubic filter by the texture's format: ordinary, sRGB, packed, extended-range, compressed and depth ones, and textures over the two planes of a surface | run on Metal |
| `bicubic_samples` | Metal's bicubic filter by each form of a sample, over a 2D array, a 1D and a 3D texture and textures an argument buffer holds, and in a fragment and a vertex function, and a 4:2:2 texture | run on Metal |
| `drawn_textures` | A mip chain, a cube and a depth array that passes drew a part at a time, multisampled integer words, and a texture buffer read in another format | run on Metal |
| `encoder_defaults` | The state a render encoder begins with after another encoder of the command buffer set its own | run on Metal |
| `buffer_hand_overs` | A buffer or a texture one render pass writes and the next pass's vertex function, vertex fetch, index fetch or indirect draw reads, with no barrier stated | run on Metal |
| `usage_flags` | What a render pass leaves in a private texture made without `RenderTarget` usage (`ShaderRead`, `ShaderWrite` and `PixelFormatView` alone, in `BGRA8Unorm`, `RGBA16Float` and `R32Float`, and a slice of a 2D array and a face of a cube): a clear and a draw, then a load and a draw; and what a fragment function and a kernel read of a texture of `RenderTarget` usage alone, at a texture slot and through an argument buffer, after each of two passes into it, and a fragment function's reads of one of `BGR10_XR`, `BGR10_XR_sRGB`, `BGRA10_XR` and `RGB10A8_2P_XR10`, alpha included; and one sampled through an argument buffer that `MTLResourceUsageSample` alone made resident | run on Metal |
| `texture_programs` | What copies, clears and the host's calls read back of textures that share memory or stand behind a view: colour, depth, stencil, a mip chain and an array packed in one heap by the size query's answers; a Shared heap's textures, reached by the host and by copies; two textures over the same heap bytes, the older read until the newer is written, the two written in turn by two queues an event orders, and the host's write into the one the other was written over; memoryless textures in a heap, past its end too; two textures over one range of a Shared, Managed and Private buffer at two pitches, beside copies, fills and `synchronizeResource:`; `replaceRegion:` between two copies' writes; one row handed in and taken out by the host's calls at a `bytesPerRow` of 0; copies of texture buffers, multisample textures, and 3D, 1D array and cube array slices; and copies through an sRGB view, an `A8Unorm` view of `R8Unorm`, a 1D view of a slice and views of a cube array | run on Metal |
| `texture_regions` | Copies of a part of a texture and uploads into parts of one among the draws of one command buffer: a target's part copied aside and added back elsewhere in it, over a private texture and a surface; rows and columns copied from one place of a texture to another, no two regions sharing a texel; and an atlas of one byte a texel whose slots are uploaded, some twice, between the passes that draw them | run on Metal |
| `frame_steps` | What a frame does in steps, each reading or testing what the one before it left: samples resolved and the picture drawn, a clip nested in the stencil and lifted, depth laid and then drawn at its own value, a shadow map drawn and compared by turns, offsets moved through a ring of uniforms, a kernel's vertices, indices and arguments drawn, levels reduced one from another, and two targets fed back by turns | run on Metal |
| `frame_targets` | What a frame keeps in its targets and several passes write, copy, count and read by turns: three targets of three kinds behind one depth, a draw's instances from an occlusion count, shadow volumes in the stencil, targets in turn at one place of a heap, a depth texture's slices, sums past 1, a picture read back and uploaded again, samples kept between passes, and a depth copied aside | run on Metal |
| `frame_rounds` | What a frame makes again behind the draws that read what it held: an indirect draw's count, vertices copied over, passes that only clear or load, levels drawn one from another, one picture by a pass, a kernel, a blit and a fragment function, forty passes over two targets, a depth wiped inside a pass, channels drawn apart, and samples' depths read by a kernel | run on Metal |
| `target_rounds` | A rectangle blended over what a clear or a draw of the whole target just left, in four rounds, the host waiting for each: behind another blend, one that does not blend, or none; three formats, three sizes. And in one pass behind another blend and a draw in one colour that does not blend, one triangle that covers the target or two on the other diagonal than the rectangles' | run on Metal |
| `pass_company` | What a pass answers where its features meet in one draw: a read of a colour it draws into beside other targets, samples, discards, returned depths and overlapping rectangles; eight targets of three types under masks and blends of their own; counts of samples beside discards and masks, taken by a kernel and by indirect draws; and a stencil of two faces and of the shader's own values over samples | run on Metal |
| `place_actions` | A pass's load and store actions at a slice, a plane, a face, a level and a level of a slice, and samples resolved into each | run on Metal |
| `drawn_mipmaps` | `generateMipmapsForTexture:` in turn with the passes that draw level 0 and the draws that read the levels: eleven formats, sides that are no power of two, and slices, faces and planes, those of `RGB9E5Float` too; and passes over textures of one level made to be read alone, of the formats few devices render | run on Metal |
| `sampled_shapes` | Address modes, borders, gradients, gathers and comparisons over a 3D texture, an array, a cube and an array of cubes | run on Metal |
| `level_queries` | A level query before a branch that alone uses its answer, with its coordinate used again after it or not, beside the same query used by every pixel | run on Metal |
| `side_by_side` | Two kernels of one concurrent encoder: one reads a `coherent(device)` word or a `memory_coherence_device` texel it never writes, the other writes it, and the first reads it again behind an acquire fence; every wait gives up after 65,536 looks | run on Metal |
| `mip_chains` | Every form of a sample, a comparison, a gather and a read of textures of five levels, each level's texels their own: at named levels, biases, least levels, gradients and offsets, in kernels and fragment functions, of each shape and type of texel; and the level queries of each shape | run on Metal |
| `depth_pyramids` | What a pyramid of depths of four levels holds, drawn down and up, each pass writing one level and sampling others through the whole texture at a level a uniform names: 32-bit and 16-bit depths, and depths beside an attached stencil; a level loaded by a pass that reads the others through views | run on Metal |
| `depth_hand_overs` | What a depth or a stencil holds for the draws behind the blit, kernel, copy, draw or clear that wrote it, whole or in part, in the same command buffer or the one before, and copied behind a pass over another slice or level of the texture: tested early, late or where the GPU likes, read by a fragment function, and loaded by a second pass | run on Metal |
| `texture_forms` | Textures of forms Metal makes that the runtime builds in part, a form a row: 4:2:2, two-plane and YCbCr textures swizzled, viewed and of other usages; formats a device writes through another's view, written through an argument buffer; BC4, BC5 and BC6H textures and the views of them in the other sign's form; blits between a 1D and a 2D texture, past a small level's edge, of the mip levels of views and of extended-range formats, and of multisample textures' bytes | run on Metal |
| `texture_hand_overs` | What a managed or a shared texture hands from each writer (`replaceRegion:`, a blit, a kernel, a copy, a draw, a clear, a resolve) to each reader (a fragment function, a kernel, a blit, a copy, a pass that loads it, `getBytes:`): in one command buffer, in the next, on another queue, over a part, by turns with the host, and level by level and slice by slice | run on Metal |
| `many_draws` | Two thousand draws in one pass, each behind a binding of its own: bytes of three lengths, a buffer's offset, one of sixty-four textures, one slot of thirty-two textures or of fourteen buffers; bytes set by eight command buffers in flight; and a thousand dispatches of twenty-four buffers | run on Metal |
| `frame_queues` | What a frame hands from one queue to another in an event's order, the second queue's command buffers committed in turn or all first: vertices, uploaded parts, a shadow map, one target drawn by both, a target changed and drawn back, resolved samples and reduced levels; and two queues with no event | run on Metal |
| `less_used_forms` | Forms of Metal that need no query and fewer programs use: textures, samplers, a texture buffer and threadgroup memory named at program scope; the depth and stencil of four samples resolved into textures made for shader reads alone; a ragged grid of a kernel with 32 KiB of threadgroup memory and barriers in a loop; a kernel of 36 KiB a thread whose counts lie in a buffer; and interpolants read at an offset from a buffer in a branch, behind a discard and in a loop | run on Metal |
| `written_buffers` | What a draw takes from a Shared or Private buffer a blit, a kernel, a copy out of a texture or a fill wrote just before it: vertices at a slot and through a vertex descriptor, constants, indices of 16 and 32 bits, and the arguments of an indirect and an indexed indirect draw; the buffer new, written again behind the draw that read it, written in part, and written by the command buffers before and behind the draw's, with none waited for | run on Metal |
| `argument_turns` | A buffer and a texture that kernels, draws and copies write and read in turn, one of each pair at least through an argument buffer or through one another names, with the `useResource:` declarations Metal asks for and no fence: in one serial or concurrent encoder, between the encoders of a command buffer, and between command buffers; words and a texture over the bytes behind them, all one buffer of a heap, read under `useHeap:` alone; and a texture over a shared buffer that no command names, or over a managed one declared with it, which a kernel or a draw writes through an argument buffer; and a texture of a heap that kernels write in turn, or that a pass cleared, declared with another over the same bytes that no command uses |
| `words_beside_texels` | What a kernel writes into a buffer through its address while its encoder declares a texture over the same buffer written too: a kernel that writes no texel, by a dispatch or by an indirect command buffer's command |
| `reading_passes` | A pass that clears and draws into a texture over the first half of a buffer's rows while its draws read a texture over the second half, at a slot or through an argument buffer, the buffer itself behind the rows, or words of another buffer through an argument buffer, or write some there; over shared, managed and private memory and over pages of the host's; and what the next command buffer, of the same queue or of another, then copies out of the buffer and of a texture over all of it; and the same target behind draws of its pass that rasterize nothing and read the buffer behind the rows |
| `pipelines_made_or_not` | Which render and compute pipeline states Metal makes of functions and a descriptor that do not match in every point, and which it answers nil for |
| `color_hand_overs` | What a colour texture holds for the command behind the one that wrote it: a clear, a draw, a resolve, a blit, a copy or a kernel, and then a draw's read, a kernel's, a blend over it, a copy and a copy out, in five formats; in the next command buffer; over a texture a draw had read; a part of it, one level and one slice written over; eleven uses by turns of one texture, in one command buffer and in a command buffer each; and targets from one texel to 256 by 128 | run on Metal |
| `sample_turns` | Four samples of colour and of depth cleared, drawn, drawn and resolved, or copied, and then resolved (depth by each filter), read a sample at a time, drawn over, copied and tested, and all of it by turns on one texture; and one half of a `Depth32Float_Stencil8` texture cleared, drawn or uploaded, the other attached or not, and then both tested, copied out and read | run on Metal |
| `heap_places` | What one place of an untracked heap holds for the colour target, depth target, stored or uploaded texture and kernel's or blit's buffer that lie there by turns, in the order of the program's fence: between encoders, command buffers and two queues; behind a target over a buffer of the heap; and within one compute encoder, behind its barriers | run on Metal |
| `depth_past_unit` | The bits copies keep of a 32-bit depth below 0, above 1, infinite or NaN, and, of those from 0 up, what a pass that loads and stores keeps and how each compare function takes them | run on Metal |
| `textures_not_made` | Which textures Metal answers nil for and goes on: one of a block compressed format over a shared buffer, which a private one gives, and one over a plane past a surface's planes | run on Metal |
| `compositor_frames` | Frames as a window system, a page and a video player put them together: three screens by turns redrawn where the last frames changed, a window over a reduced copy of what lies under it, a cursor saved under and put back, scrolled tiles used again, two-plane pictures from a pool, and rows woven from two pictures | run on Metal |
| `renderer_frames` | What a renderer does between the draws of one picture: vertices replaced by a copy, the screen copied aside and drawn again, a texel that becomes the next colour, levels uploaded one by one while drawn, and two pictures behind one depth | run on Metal |
| `compositor_layers` | What a window system does with a picture between drawing and showing it: groups of layers drawn into one texture by turns and laid over, a group multiplied by a mask, a shadow summed along its rows and columns under its window, a window let go of for one of another size while its frame is in flight, and parts drawn two, three and four times as large | run on Metal |
| `renderer_passes` | What a game's renderer does over more than one pass: indices streamed through one buffer, a texture replaced by a larger one, samples resolved and shown larger, a scene drawn upside down into a texture that lies under it, and a picture the host reads between draws | run on Metal |
| `video_frames` | What a video player and a screen recorder do with pictures of two planes: shown a plane at a time under captions, held in ten bits, turned by quarters, traded for pictures of another size while the last are still drawn, and copied into another pool and out to a buffer | run on Metal |
| `gpu_frames` | What a kernel hands to the draws of its own command buffer, for several frames over the same few resources: positions moved through three buffers and drawn an instance each, a list of boxes and its count for an indirect draw, a picture's levels made smaller and larger again, and a cube of colours a draw looks a picture up in | run on Metal |
| `drawn_shapes` | A path of four loops filled through the stencil by its winding and by its parity, a window drawn an instance a row and bent, and letters blended through a second source colour from an atlas uploaded a letter a frame | run on Metal |
| `scene_frames` | Frames as a small game and a picture editor build them: a scene of restarted strips, cut-out leaves, sky and mist in two viewports, a second scene seen through a gate the stencil marks, pieces sorted by fifteen dispatches and painted in that order, a picture drawn through the curve of its own counted codes, and a window's frame drawn in nine parts | run on Metal |
| `screen_sized` | What targets of 1600 by 900 pixels hold, folded into a word a tile: a screen loaded and redrawn inside a scissor, two layers laid over it, one target written by a pass, a copy, an upload and a kernel by turns, a depth tested behind a draw and a copy, and four samples kept from pass to pass | run on Metal |
| `nil_layers` | What a kernel and a fragment function make of a structure of textures whose second member a function constant leaves null, and whose reads a count keeps from running, beside the same functions made with it | run on Metal |
| `argument_slices` | Integer members of an imageblock's cells written as slices into the textures an argument buffer names, in formats of 8, 16 and 32 bits, and into another texture of a list by each threadgroup | run on Metal |
| `extended_range_offsets` | Samples of `BGR10_XR_sRGB` and `BGR10_XR` that six texel offsets move, under each address mode without a border, nearest, linear and between two levels, by kernels and a fragment function | run on Metal |
| `own_color_types` | Which types Metal makes a pipeline for whose fragment function reads its own attachment, of four extended-range formats and `RGBA8Unorm`, and what `half4` and `float4` read of a clear and of the draws before | run on Metal |
| `once_set_bindings` | Private: a fragment texture and a sampler bound by one call at indices of their own, beside a pair another call bound, and which triangles past the depth range `setDepthClipModeSPI:` drops and draws | run on Metal |
| `screen_kinds` | What targets of 1600 by 900 pixels of other kinds hold: each format of more than eight bits a screen is drawn in, a texture of slices and levels drawn, copied and read by turns, a stencil that counts boxes, and the samples a depth lets pass | run on Metal |
| `screen_memory` | What the memory of a target of 1600 by 900 pixels does to it: a colour, a wider one, a depth and four samples by turns in one place of a heap, a surface each kind of command writes in turn, a picture the host writes parts of between passes, a target drawn and read as itself and as a view with other channels, and clears read by a kernel, a draw and a copy | run on Metal |
| `decoder_outputs` | A decoder's pictures, each two planes of a surface, written into outputs the last frames still show: one output for six pictures, a pool of two with new textures for each, pictures made from two others and shown out of their order in a pool of three, and a picture shown again while the next is written; on one queue, and on two with an event between them | run on Metal |
| `host_rings` | One buffer, shared and managed, that the host fills part by part for the next command buffer while the ones before still read its other parts: corners, colours, indices and arguments of a frame's draws, the rows of a texture over it, texels copied out of it, and words a kernel adds to in place; each twice round | run on Metal |
| `stage_frames` | What the stages of one draw leave in memory for the next, over five frames in flight: vertices a vertex function that returns nothing keeps, drawn by the next pass and behind a barrier in the same one; fragments counted a tile each, by a function that asks for early depth tests and by one that does not, copied out and drawn as bars; and a second, mirrored picture a fragment function writes | run on Metal |
| `fresh_pipelines` | Pipelines a program makes as it encodes, ahead of the pass or the dispatch that uses them first, alone or four at once on a thread each, and lets go of behind the commit: drawn with by three passes of a frame, on one queue and on two, by the next three frames, over targets of four kinds, and as kernels whose picture a pipeline of the same frame reads | run on Metal |
| `long_command_buffers` | What a command buffer of thousands of draws, or of four hundred passes, shows of what the program does behind its encoding: a buffer and a texture the host writes before the commit, the running command buffer before it whose picture it reads first, objects let go of; and a buffer drawn unchanged for ten command buffers and then written by the host, a copy and a fill | run on Metal |
| `objects_let_go` | What frames show whose buffers and textures the program lets go of, and makes others in place of, while they run: eight frames of two thousand rectangles from a buffer each, eight of a picture and a target each, and four shared or managed textures by turns that the host fills beside the frames that draw the others | run on Metal |
| `table_frames` | Frames whose draws find sixteen pictures, a list of pieces and the target's size through a table in memory: a table a frame, one a kernel deals the pictures' IDs to, one that copies change a slot at a time, pictures drawn into and then read through it, and pictures of a heap; each picture uploaded again between frames in flight | run on Metal |
| `linked_frames` | Lists one stage links in memory and another walks, over five frames in flight: the boxes over each pixel, linked by a fragment function and folded from the farthest to the nearest; the lamps over each tile, listed by a kernel; and shapes found by addresses a kernel writes | run on Metal |
| `screen_video` | Pictures of 1600 by 896 in two planes of a surface each, folded into a word a tile: six by turns into a pool of two that a frame still shows, of 8 bits a code and of 16, on one queue and on two; and planes drawn into, copied from one surface to another, drawn over and copied back | run on Metal |
| `volume_frames` | Cubes and volumes that a frame draws into and the next reads: faces of a cube's two levels drawn again two at a time, read by texel and sampled along each texel's direction, a face copied from one cube to another, and a volume's planes drawn, moved whole by a kernel, loaded and cleared side by side and copied out | run on Metal |
| `many_command_buffers` | Hundreds of small command buffers over what the last one left: four hundred of a rectangle each, empty ones among them; a kernel, an upload and a draw by turns; two queues in a hundred turns; and words the host writes, a kernel adds to and the host reads, each command buffer waited for | run on Metal |
| `command_frames` | Frames drawn from an indirect command buffer that changes while the last frames run: its commands written again by a kernel, kept and counted into the range a frame runs, run by a depth pass and two passes after it, copied in, taken back and optimized by blits, run in parts between plain draws, and run over other buffers and another pipeline in each frame | run on Metal |
| `commands_behind_draws` | Lists an indirect command buffer draws at the start of a command buffer, committed together with the one before it, which ends with a strip of plain vertices, of 16-bit or of 32-bit indices, with a list, or with a command's strip: lists of either index type, one that begins at index 0 and one that names 0xffff, and the same draws made with no indirect command buffer between them | run on Metal |
| `fold_frames` | Draws whose fragments read what the target holds under them (`[[color(n)]]`): five hundred boxes folded into whole numbers and into the codes of a colour, folds between plain and blended draws, a renderer's planes drawn and lit from in one pass, stored and memoryless, folds behind a copy and a draw of it, and folds over 1600 by 900 pixels | run on Metal |
| `mesh_frames` | Frames whose boxes mesh functions build, sixteen a mesh: those an object function keeps of a list under a window that moves, and those that begin in a tile the last pass drew; meshes and vertices by turns in one pass over a list copied anew; and three hundred mesh draws a pass, each under a view of its own | run on Metal |
| `patch_frames` | Frames of sixty-four tessellated patches whose factors a kernel writes for each, 0 for those not shown: from one factor buffer and from two by turns, laid in depth and then drawn where that depth is met, and between plain draws | run on Metal |
| `streamed_textures` | Pictures that arrive in parts while frames draw what is there: a compressed picture's levels one a frame, shown through a sampler's lowest level or a view of the levels there; a picture moved with its levels into a texture twice as large; pages dealt the slices of an array by a table; and four hundred textures and eight samplers in one argument buffer, some uploaded again for each frame | run on Metal |
| `astc_pictures` | Pictures of ASTC blocks, LDR and sRGB, of three footprints: one of 768 by 768 texels loaded by the host and by a blit, sampled at an eighth of its size and read by a kernel; levels and slices that end inside a block, moved by the host, from buffers, from textures and through views, whole and in part, read back as blocks and drawn; levels that arrive one a frame; and writes, copies and draws by turns in one command buffer | run on Metal |
| `translated_frames` | Frames as a program makes them that runs another graphics interface's calls on Metal: pictures of three bytes a texel unpacked by a kernel, textures of one and two channels seen through swizzles, fans written out as lists, a query over two passes added into a draw's instances, and a part's channels, depth or stencil cleared by rectangles | run on Metal |
| `asked_once` | Questions of `probes/` as programs: colour formats of 16 bits, `R8Unorm_sRGB` and `RGB9E5Float` filled and read back in one pass, loaded, blended and resolved; a kernel that reads the next row's word behind a barrier; which fragment outputs Metal makes a pipeline of for twelve formats; the bytes between the rows of a texture over a buffer behind each writer; a target read through a swizzled view between draws; and integer samples drawn, copied and read one at a time | run on Metal |
| `draw_offsets` | Indexed triangle strips behind a restart index with a base vertex on either side of 0, a base instance, a start in the index buffer and an attribute stepped by one, two, three or no instances, drawn with their numbers and from an argument buffer | run on Metal |
| `split_passes` | Draws that blend over and test against what the draws before them left, behind a memory barrier, an indirect command buffer's draw, a visibility count or a draw that writes memory in the same pass, with attachments that are kept, not kept or memoryless, of one sample and of four | run on Metal |
| `texture_routes` | One kernel's reads, samples and gathers of a texture at a slot and through an argument buffer: three extended-range formats, the 4:2:2 ones, `R8Unorm` and `RG8Unorm` past their edges, two-plane textures over a video-range and a full-range surface, and a view through a swizzle, with samplers that clamp to the edge and to a border; texture buffers of the packed formats, read past their last texel too; and the converted two-plane formats over surfaces of each matrix | run on Metal |
| `texture_uses` | A texture made with a swizzle, copied as stored, read swizzled, and read through views with and without a swizzle of their own; the nil of each view of a memoryless texture, and the error of a command buffer whose draw or dispatch reads one; a copy into a multisample stencil texture between two draws of one pipeline; a texture over a no-copy buffer's pages, read, drawn into and its rows' gaps kept; a texture over a managed buffer sampled through an argument buffer after each copy into the buffer; two textures over one range of a managed buffer, written in turn with it in one command buffer and in two; a stencil and a depth texture of four samples copied in and out between no-copy buffers, their rows 8 KiB long; and a cube array's second cube, sampled in the array and through a cube view | run on Metal |
| `vertex_attachment_reads` | What a vertex function reads of the texture its own pass renders at colour 0, at the level and slice the pass renders, handed to the fragment stage and written to colour 1: beside the pass's earlier draws, a barrier over the render targets after the fragment stage and before the vertex stage, a clear, the fragment function reading the same texels, the reading pipeline's colour 0 write mask none, a level the pass does not render, and an `RGBA8Unorm` target of managed storage and shader-write and pixel-format-view usage read through vertex texture slot 4 and fragment slot 0 in a draw of 16-bit indices; and the target's texels after the pass | run on Metal |
| `visibility_counts` | Which samples a counting visibility result counts: of draws cut by a scissor or a viewport, culled, discarded, clipped by depth, failing the stencil test, of several instances and slices, writing no colour, without a fragment function and without an attachment; one mode's sum over draws of several pipelines and forms; 32 results of one pass, 257 at words that follow each other and those at both ends of a 64 KiB buffer; and a result read in the command buffer that counted it, by a blit, a kernel and an indirect draw that takes it as its instance count; and what the words hold behind a pass that says `Disabled` at one of them, once or twice, with a draw behind it or none | run on Metal |
| `visibility_targets` | What a counting visibility result counts of one draw and of two where the fragment function writes two, five and seven colours, with all of them attached, one attached, one written under the masks, four samples, a depth attachment tested and written, a depth and a sample mask of its own, and a buffer | run on Metal |
| `write_after_read` | Whether a draw that reads colour 0 at its own pixels and stores what it read anywhere but there reads what lay there before the next draw's colour, by its early tests and what it writes | run on Metal |
| `kernel_words` | The words kernels write through pointers of no named space, of one space or of two or three as the run decides, atomics through them, pointers a thread's own memory holds, a thread pointer whose bits went through device memory, a table of constexpr samplers and a program-scope constant made from function constants; the sign of a zero that `0 - x`, `-x`, `x * 0` and `x + 0` make without fast math, stored and, of `float`s and of `half`s, taken by a product, a quotient or a sum; sums and splits of 64-bit integers about each word's boundary, and 8 and 16-bit integers as `float`s, compared with constants between two whole numbers; a load and a store of the last bytes of a buffer whose length is no multiple of 4; and a kernel's own arrays, past 16 KiB in a thread's memory and in threadgroup memory of its own with the state's `staticThreadgroupMemoryLength` | run on Metal |
| `stage_words` | Which stores, atomics and texture writes of a fragment stand after its discard, where a quad holds kept and discarded pixels; and with a function constant false and true, which pipelines Metal makes and what they draw where a vertex attribute, a color input, a raster order group or an unattached color input is declared, and `bool` varyings; and what a fragment function compiled without optimization reads back of its thread objects: of twelve of 32 KiB, of a struct chosen from a buffer member by member, and of fields written several times in a block, in arms, in a loop, whole and by member, at a computed index and by a called function | run on Metal |
| `mesh_members` | What a fragment function reads of a mesh function's vertex and primitive data where a function constant takes members away, and where it does not | run on Metal |
| `rate_map_decoders` | What a kernel's `rasterization_rate_map_decoder` answers for whole pixels, both ways, on a map of two layers | run on Metal |
| `imageblock_cells` | What an explicit imageblock's cells hold where a kernel stores past the layout's data size | run on Metal |
| `private_render_state` | What AppKit's and OpenGL's private render state draws: `setLineWidth:`'s pixels at whole, fractional, zero and non-finite widths, on lines and on triangles filled as lines; where indexed strips restart after `setPrimitiveRestartEnabled:index:` and `setPrimitiveRestartEnabled:`, direct, indirect and as commands; where lists of triangles, lines and points restart too, in a pass whose descriptor has `setOpenGLModeEnabled:`, and that pass's line strips, instances, indirect commands and settings held between draws and dropped between encoders; `setSampleMask:`'s samples; the samples of a pixel quad `setSampleCoverage:` keeps, at one, two and four samples; the private setters that change nothing (`setDepthStencilWriteDisabled:`, `setClipDistanceEnableMask:`, `setPointCoordLowerLeft:`, `setPointSizeOutputVS:`, `setTwoSideEnabled:`); the depth comparisons whose reference `setFragmentDepthCompareClampMask:` holds to [0, 1]; the alpha test at each comparison against the encoder's reference; the logic operations' codes; the states `setOpenGLModeEnabled:` makes; and the vertex flat inputs are read from, and `[[barycentric_coord]]` weighs first, under each `setProvokingVertexMode:`, in every kind of draw; and the vertices a triangle draws as points under the fill mode of raw value 2 | run on Metal, through the private setters |
| `open_gl_passes` | Where a pass whose descriptor has `setOpenGLModeEnabled:` clips triangles, lines and points and the depth it stores, in both depth clip modes, through whole, partial, reversed and single depth ranges and ranges that reach past `[0, 1]`; by which of the pass and the pipeline state has the flag; beside a pass that has not; and without a depth attachment | run on Metal |
| `render_passes` | What a pass keeps and draws at the edges of its descriptor: memoryless samples resolved and the errors of their other uses, passes without attachments, states without rasterization, viewports of a depth range past `[0, 1]` and chosen by the vertex function, what a draw reads of an `A8Unorm` target and of one over a buffer, the codes of the packed 16-bit, `R8Unorm_sRGB` and `RGB9E5Float` targets, and the blends of a `BGR10_XR_sRGB` target by the source's color and the destination's | run on Metal |
| `draw_facts` | What one draw's fragments and results hold: the facing of points and lines, and of triangles' edges under the fill mode `Lines`; what a vertex function's two `[[clip_distance]]`s keep of triangles, lines and points; `[[point_coord]]` over points of one to eight pixels, cut by the target's edge and by a scissor, and without a size; the amplification count, the barycentric weights, the coverage of a sample-rate function, visibility counts across a memory barrier and of an indirect execution, patches' primitive IDs, a mesh function's layers, raster-ordered writes, float atomics beside helpers, a multisampled line covering by its alpha, and indirect commands of each primitive type, of restarting strips and of nothing | run on Metal |
| `pass_nil_attachments` | A pass whose colour 0 is nil beside colour 1, for a pipeline that states colour 1 alone, by itself and before a pass that attaches both | run on Metal |
| `asked_again` | More questions of `probes/` as programs: float targets summed and compared with infinities; commands encoded by kernels of one queue and run by another; and samples resolved into a texture whose usage names no render target | run on Metal |
| `made_patches` | Patch draws, direct, indirect and indexed, whose tessellation factors, arguments and control point indices a kernel or a blit writes in the same command buffer, and writes again for the next pass | run on Metal |
| `stored_fragments` | Fragment functions that discard, store, return a depth or a mask or declare early tests, beside each outcome of the depth and stencil tests: the runs, the samples that passed, the colour, the depth and the stencil | run on Metal |
| `depth_layers` | A depth in the levels of a chain or the slices of an array, one of them written again by a blit, a clear or a draw, and each then loaded and tested: 16 bits, 32 bits and beside a stencil; and a stencil of its own in each, cleared or drawn, then tested and read | run on Metal |
| `depth_level_writes` | What each level of a `Depth32Float` texture holds right behind the copy that wrote it, a blit from a buffer or `replaceRegion:`, one level at a time: textures of 16, 64 and 256 texels a side with 3, 7 and 9 levels | run on Metal |
| `buffer_texture_turns` | A texture over a Shared, Private or Managed buffer, written and read by turns as the texture and as the buffer, the bytes between its rows included; and texels drawn, stored or copied that the next draw binds as its vertices; two textures over one buffer; and a texture let go of between its writes and the buffer's reads | run on Metal |
| `large_overs` | How many texels of a gradient, one colour and noise a kernel reads other than another wrote them, and a sum of their words, written through a buffer of 48,771,072 bytes and read through the texture over it, and the other way round, and over a small buffer: Shared, Private and Managed | run on Metal |
| `beside_writes` | What the host wrote to two rows of a texture over a Shared buffer while a command buffer blitted into a small region of it, or cleared one in a pass of that render area: the rows keep the host's bytes | run on Metal |
| `asked_more` | What a `float` and a `uint` fragment input read whose AIR states both `air.center` and `air.flat`, in either order, behind a list, a strip and an indexed draw | run on Metal |
| `one_pass_limits` | What one Vulkan pass or pipeline does not hold as Metal states it: a viewport's depth range past 1, two ranges a vertex function chooses from, a depth tested and a varying interpolated at custom sample positions, colours fetched past the first level, slice or plane and from a cube's face, attachments read beside their draws, eight colours of which one takes two planes, an extended-range sRGB target, and states of two views or of factors by instance for indirect commands | run on Metal |
| `attribute_choices` | Which vertex formats an attribute of each declared type takes, every format of the table under six types; and each integer format read by an attribute of its sign and another width; and attributes stepped once in one to three instances at strides past what many devices fetch at, or from a buffer the function reads too | run on Metal |
| `heap_pointers` | Words and texels of two heaps that a kernel writes and reads, and a draw's vertex and fragment functions read, through an address and a texture handle alone, under each `useHeap` form and under `useResources` | run on Metal |
| `sampler_turns` | A texture of extended range sampled in one encoder under one sampler state after another, by a kernel and by a fragment function | run on Metal |
| `seldom_words` | Volatile loads and stores of each kind of memory, a buffer, a texture and a counter written behind a discard, the high halves of 64-bit products, and pointers kept beside numbers in arrays of structures or read at chosen places, and pointers that are null in every run | run on Metal |
| `stencils_and_reads` | The samples a visibility result counts of draws that write `[[stencil]]` among others, and a target of render target usage alone read by dispatches and draws | run on Metal |
| `stencils_beside_colours` | Which of one draw's overlapping fragments the stencil holds where the function writes `[[stencil]]` alone or beside colours, under write masks, depth tests, blends, returned depths, alpha to coverage and two slices, across passes and before a draw that tests it, and how often the function ran; the stencils of functions that run once a sample; and faces that do other things to the stencil | run on Metal |
| `extended_range_depths` | An array of an extended-range format sampled at each slice, and a 3D texture of a two-plane one written, read, sampled and asked its size | run on Metal |
| `worked_words` | Words worked out of function constants alone, second results stored through a chosen pointer, a switch whose arms each hold a barrier, and words beside a pipeline state's place in a struct | run on Metal |
| `imageblock_slices` | Two slices of an imageblock that every thread filled, written by one thread chosen by its index or its position | run on Metal |
| `view_pairs` | What a pass's clear, a draw, a kernel or a copy writes through one view of a texture, read through every other by a read, a sample, gathers and a copy: thirteen formats of 32 bits a texel by one another, and six shapes of an array and of a cube by one another | run on Metal |
| `repeated_work` | One long function that a kernel or a fragment function applies five times in a row: with a constant each, each to the one before's result, to a lane of a vector each, with an array of its own, to a texel and a word at a stride behind a branch, and at a sampling offset of its own | run on Metal |
| `counted_limits` | Programs past a count we bound and Metal does not: functions that call the next one twice, a million calls in a kernel and sixteen thousand in a fragment function; a kernel of more than 131,072 instructions whose functions take its buffers from an object; a texture's address chosen 70 times, and an interpolant ten structs deep; threadgroups of no whole SIMD groups beside 32 KiB of threadgroup memory; 24 nested loops left by 200 ways; a sampler bound with 4,096 pairs of clamps in a pass; and 4,100 textures each written at a level its kernel computes | run on Metal |
| `words_and_slots` | Program-scope constants worked out from function constants, by branches and tables too, and read as other types, 64-bit lanes read as narrow ones, pointers stepped as numbers, turned round, kept in tables and behind volatile pointers, a switch whose arms wait ahead of another wait, structs that hold pointers of any space, and threadgroup memory a function constant leaves out | run on Metal |
| `seldom_loads` | A field of an element behind a chosen pointer, a bias beside a sampler's own, and a store that an arm of a branch repeats | run on Metal |
| `drawn_by_lot` | Kernels drawn by lot from what MSL holds, each a dozen statements whose every float is exact, with one hash a thread of what it holds at its end: scalars and vectors of each type, structures by value, reference and pointer, packed vectors, matrices, tables, threadgroup memory, atomics, textures sampled, read and written, function constants; at both of the compiler's settings. `scripts/drawn-programs/drawn_programs.py` draws them, and another lot at each other seed | run on Metal |
| `encoders_by_lot` | Forty encoders in a chance order that is the same each time, twelve times over: dispatches of serial and concurrent encoders, copies, fills and passes over the same four buffers and four textures, with indirect counts a dispatch writes, each word made of the one that lay there; the same over two queues that one shared event orders; and the same rows over an untracked heap that fences alone order | run on Metal |
| `mixed_encoders_by_lot` | Command buffers of encoders of every kind in a chance order that is the same each time, thirty-two times over: passes of up to three targets with drawn load and store actions, blends and masks, kernels, copies of parts, fills, mipmap generation and writes of the host's, over textures of three levels and two slices, bound whole or through views, a texture over a buffer, and shared, private and managed buffers; every byte beside what the case works out itself, and a wrong answer shrinks to the commands it needs, at `smallest`. Eight more of the kind: with depth and stencil attachments, their tests, copies and reads; with draws that read a target of their own pass; with BC1, BC3 and BC7 textures of levels smaller than a block; with the children of a parallel render encoder; with vertex functions that store what later draws of the pass read behind a memory barrier; over three queues, ordered by shared events alone; and with resources that take places of an untracked heap by turns, ordered by fences alone; with what each step reads and writes in a table in memory; and a draw that reads a buffer's words behind one of its pass that read the same bytes through a texture over it | run on Metal |
| `copies_by_lot` | Copies, fills and clears in a chance order that is the same each time, over three buffers and six textures of every shape, storage and copyable format: any box, offset and distance between rows; and one copy into the last blocks of a compressed level that ends inside them; a wrong answer shrinks to the copies it needs, at `smallest` | run on Metal |
| `views_by_lot` | The same with every move through a view of another format, shape, part or order of channels, and over resources that lie over one another in a tracked heap | run on Metal |
| `attachments_by_lot` | Passes whose attachments load, clear, store and resolve by chance: three colours, a depth and a stencil, one sample and four, levels, slices and memoryless textures, whose draws read other levels, slices, samples and depths; what Metal leaves undefined is known sample by sample and never shown | run on Metal |
| `primitives_by_lot` | Triangles, strips and points sent to layers and viewports by chance, indexed or not, from calls and buffers, culled, wound, cut by planes and scissored, each vertex with a w of its own: which primitive drew each texel, and what its fragment was told | run on Metal |
| `imageblock_lanes` | Lanes the run picks of packed vectors of 8- and 16-bit numbers in an imageblock, written in a thread's cell and read by its neighbour behind a barrier | run on Metal |
| `layouts_by_lot` | Draws whose vertex descriptors take each format a type reads, with gaps, slots, steps, rates and strides by chance, from a base vertex and a base instance, by indices or not | run on Metal |
| `textures_by_lot` | Kernels drawn by lot that sample, gather, compare and read fourteen textures of every shape through samplers of every addressing mode, border, coordinate space and level filter, at both of the compiler's settings. `scripts/drawn-programs/sampled_textures.py` draws them | run on Metal |
| `stages_by_lot` | The programs of `textures_by_lot`, `argument_graphs`, `drawn_by_lot` and `textures_written_by_lot` as the vertex and fragment functions of draws, and passes that count in buffers by every atomic: textures sampled, gathered, compared and read, argument buffers walked, texels one draw writes and the next reads or counts in, by one stage or by the three in turns. A thread is a vertex of a draw of points or a pixel two triangles cover, whose shared edge brings helper threads. A family's rows run once more from a library compiled for an older macOS, 10.13 to 14. Nearest filters and whole numbers, so every word has one answer | run on Metal |
| `stage_fences` | What a vertex or a fragment reads of its own words behind an `atomic_thread_fence` of the threadgroup's scope, naming a buffer's memory or the threadgroup's | run on Metal |
| `functions_specialized_by_lot` | Kernels drawn by lot over function constants of every type, each made with three sets of values, some left without one: as counts, conditions, indices, operands, in program-scope constants worked out from them, and declaring a buffer or a texture, at both of the compiler's settings. `scripts/drawn-programs/specialized_functions.py` draws them | run on Metal |
| `functions_linked_by_lot` | Kernels drawn by lot and the visible functions they link of a library of their own: arguments and returned values of every type, structures by value, pointers and references into the four kinds of memory and textures, functions that call others, at both of the compiler's settings. `scripts/drawn-programs/linked_functions.py` draws them | run on Metal |
| `argument_graphs` | Kernels drawn by lot that read their way through argument buffers, over drawn structures of numbers of every width, textures, samplers, pointers in both address spaces, lists and arrays of these, at both of the compiler's settings. `scripts/drawn-programs/argument_graphs.py` draws them and the buffers in `argument-graphs.tsv` | run on Metal |
| `textures_written_by_lot` | Kernels drawn by lot that write, read back and count in twenty-three storage textures of every type and nineteen formats, at any level, beside one another in slots, arrays and an argument buffer, and a second kernel that reads every texel, at both of the compiler's settings. `scripts/drawn-programs/written_textures.py` draws them | run on Metal |
| `short_arms` | Twenty-nine functions of a SIMD group and of a quad in the short arms of a branch: alone, as a choice, beside a store, in both arms, behind one another, setting a variable, in arms of arms, of loops, behind a loop's break, of three to 36 instructions, beside a call and in visible functions, each in libraries built with the compiler's own optimization, for size and without | run on Metal |
| `threads_by_lot` | Kernels drawn by lot whose threads work together through threadgroup and device memory, barriers, atomics and SIMD groups, and whose SIMD groups part at branches and loops and meet again around their functions, at both of the compiler's settings. `scripts/drawn-programs/threads_together.py` and `simd_flow.py` draw them | run on Metal |
| `functions_by_lot` | Kernels drawn by lot whose functions stay calls and hand each other pointers into every memory, structures of them, textures and samplers, and a pointer or none. `scripts/drawn-programs/functions_handed.py` draws them | run on Metal |
| `passes_by_lot` | Passes of eight draws in a chance order that is the same each time, thirty-two times over, at one sample and at four: before each draw some of the state is set anew (pipeline, blend, write masks, alpha to coverage, depth and stencil state and references, cull, winding, clip, bias, viewports, scissors, blend colour, offsets) and the rest stands; every target hashed behind each draw, so the first difference names the draw and its state, and a wrong answer shrinks itself to the draws and setters it needs; and the same with tessellated patches among the draws | run on Metal |
| `bindings_by_lot` | Rows of sixteen draws, and of sixteen dispatches, in a chance order that is the same each time: before each, up to four setters touch some slots of a stage (buffers and offsets, copied bytes, textures and views, samplers with and without levels of the call's own, one at a time and by range), the pipeline changes between functions that take every slot and functions that take some, and each draw writes a word read through every slot it takes; a wrong answer shrinks to the setters it needs, at `smallest` | run on Metal |
| `bindings_by_lot::commands` | The same rows with four indirect command buffers among the draws and dispatches: commands that bring a pipeline, buffers or both, and commands that inherit them, encoded twice with a reset between, left empty, copied and optimized by a blit, and executed in parts by a stated range or by one in a buffer | run on Metal |
| `command_edits_by_lot` | Two indirect command buffers whose commands change between ten executions in a chance order that is the same each time: encoded whole or in part and reset by the host and by a kernel, copied by a kernel, copied, reset and optimized over ranges by blits, with the words, indices and ranges they read written by blits too; draws and dispatches, with pipelines and buffers of their own or inherited, barriers set and cleared, and commands run again; each texel counts its draws and each dispatch makes the words it finds into new ones, and a wrong answer shrinks to the edits it needs, at `smallest`; and rows whose kernels choose the commands' pipelines too, by the states' resource IDs, and copy commands of several | run on Metal |
| `command_state_orders` | The order an execution's draws keep where a kernel gave each command its pipeline: 1,024 commands over one target, whose pipelines add to it, subtract from it or replace some of its channels, in turn, in runs of chance lengths with commands reset between them, in two ranges with a draw of the encoder's between, with pipelines a second kernel changes between two passes, under a visibility mode that counts an execution with the draws around it, and behind a draw that reads the pass's own target | run on Metal |
| `meshes_by_lot` | Rows of twelve draws in a chance order that is the same each time, of mesh functions alone, mesh functions an object function launches, by a list or by the threads it keeps, and vertex functions between them: threadgroups, threads that end in a part of a threadgroup and grids in a buffer, primitives beside the target and those the encoder's cull mode leaves out, and buffers, offsets, copied bytes and threadgroup memory lengths that stand from one draw to the next; each primitive writes a texel of its own, and a wrong answer shrinks to the setters it needs, at `smallest` | run on Metal |
| `payloads_by_lot` | Object, mesh and fragment functions drawn by lot over payloads and outputs of every type, each pixel's words the sums of what they read. `scripts/drawn-programs/mesh_payloads.py` draws them | run on Metal |
| `viewport_ends` | The depth a primitive below a viewport's near plane, past its far one or through both stores, and the one its fragment function reads or writes beside it, over nine depth ranges in both depth clip modes | run on Metal |
| `left_out_samples` | Whether a sample a fragment leaves out by alpha to coverage, by its sample mask or by a discard still takes the stencil and depth tests, plainly, beside a depth output and with early tests, at one sample and at four | run on Metal |
| `second_outputs` | Blends of the first colour by a second output, the alpha the runtime hands Vulkan apart: source-over into `ARGB8Unorm`, `RGBX8Unorm`, `RGBX16Float` and `BGRA10XR`, alone and beside colours the function does not write | run on Metal |
| `whole_programs` | Small programs as people write them, at both of the compiler's settings but for coherent memory, which Metal's compiler takes optimized alone: jumps into loops, tables, rings, lists, trees, arenas, unions and heaps in a thread's own memory, functions picked from a table, pointers to members and lambdas, packed structures, atomics of flags, 64 bits and floats, memory read as other types, volatile and coherent memory, generic pointers, the compiler's own integer functions, products whose bits wrap and what is masked, compared and held by them, structures handed over by value, and a kernel in a library beside one that Metal makes no pipeline of | run on Metal |
| `quiet_words` | Numbers of kernels a program sees only in what it draws or computes from them: constants gathered before a run, packed fields, atomics a word chooses, texels a word names, blends of channels no image holds as Metal does and by a blend color over extended ranges, words handed between stages, offsets a word nudges, values a quadgroup shares and ten-bit codes unpacked | run on Metal |
| `function_blends` | Blends whose equation no Vulkan blend state gives for the attachment: source-over, screen and multiply into `BGRA10_XR` and `BGR10_XR` at attachment 1 and beside another written attachment, and at attachment 0 written alone beside an unwritten one, each by two draws over each other; the two source-overs, addition by the source's alpha and one that keeps no destination into `ARGB8Unorm`, `RGBX8Unorm` and `RGBX16Float` at the same places, and into them the equations by the target's alpha, the saturated source alpha, the encoder's blend color and two operations; and `RGB10A8_2P_XR10` under equations that weigh by the destination alpha, by either color or by the encoder's blend color, or subtract the source | not yet recorded |
| `seldom_forms` | Forms a program may ask for and seldom does: functions and generic pointers kept in an array, a structure of two names, a linked function's buffer of program scope, a `switch` over 64 bits, two planes viewed as sRGB and texels viewed in each other format of 32 bits | run on Metal |
| `copies_between_draws` | Buffers copied or filled between two render encoders of one target, whose bytes earlier draws, later draws or another copy read | run on Metal |
| `copies_past_an_edge` | What a copy between two textures leaves of a destination whose edge its region ends past: below the two planes of a display that macOS puts together from strips, to the right, both ways, behind the images of a 3D texture, in a smaller level of an array's slice, images of a 3D texture into a 2D slice, and rows that move down in one texture | run on Metal |
| `own_target_reads` | A draw that reads its own target at texels no draw of the pass writes, each level of a texture rendered from the last through the whole texture, an indirect command buffer's draws that read their target by a range in a buffer, and one kernel at eighty threadgroup sizes | run on Metal |
| `device_counts` | Programs within Metal's limits and past one of a Vulkan device's: twelve layers of a mesh function and 1,100 of a vertex one, 4,200 samplers, a texture buffer past 2^27 texels, 120 varying components, 20 KiB of a mesh or object thread's memory and an indirect command of fourteen buffers | run on Metal |
| `forms_some_devices_refuse` | An indirect command that binds forty buffers, a surface a pass renders and reads, and SIMD groups that end short beside 32 KiB of threadgroup memory | run on Metal |
| `updated_texels` | The texels a threadgroup writes, reads, updates by an atomic or stores again, and reads once more behind `threadgroup_barrier(mem_flags::mem_texture)`, of an argument buffer's texture of three levels, the first named by a number the run finds, by the constant 0, or by both | run on Metal |
| `word_texels` | `atomic_min` and `atomic_max` of `ulong` textures: a depth and a number in one word, raced for by up to 65,536 threads and read by a later kernel and a later draw as `uint2`, of a 2D texture, a level and slice of an array through a view, and an array's slices; updated between a function's own writes and reads, of a texture and a texture buffer; and through an argument buffer, one of whose textures is made for no atomic |
| `failed_stencil_tests` | Two draws of one pass over two targets, the second failing its stencil test where the first stands, with a fetch of the first target, a write of a buffer, four samples or lines: each sample of both targets and of the stencil | run on Metal |
| `freed_targets` | A stencil target cleared where a device may hand it the memory of a stencil target and of a white colour target of three formats, both let go of before it, and where it lies on a colour target of two formats in a placement heap, let go of or alive: every value it holds | run on Metal |
| `option_pairs` | Each two options a program sets together in one render pass, one dispatch or one copy: 24, 17 and 16 dimensions of what a program sets by itself (a target's format, memory, place, view and samples; how it is drawn, blended, tested, counted and read; what stands before it and behind it, in which encoder, command buffer or queue), and 242 rows in which every two values of two dimensions meet. `option-pairs-render.tsv`, `option-pairs-compute.tsv` and `option-pairs-transfer.tsv` name the values, the pairs no program can ask for with the reason, and the rows | run on Metal |

A carried answer is our own measurement of this chip, stated in the shape the case emits, and its
case forbids re-recording with the reason why. Record mode refuses such a case rather than
pretending it can ask Metal again.

**Apple SPI is not the same thing as absent.** `fillTexture:level:slice:region:bytes:length:` has
no public header, so `objc2-metal` binds nothing for it and the copy-and-fill vocabulary's pattern
fill was carried from `probes/`. `metal_work` reaches it by its selector after
`respondsToSelector:`, so a case built on it can be **run** rather than carried; the heap-run cases
above are the first. Two consequences worth stating plainly, because a stale reason in this table is
how `two_plane_copies` lost its Metal leg in the first place:

- `texture_fills`' per-format digests stay carried for a different reason than they used to. Not
  because the fill cannot be reached, but because each is a digest of twenty per-case answers of
  which only the outer digest was ever written down, and that one was taken on an Apple M4. Making
  those rows `MetalSource::Run` and recording per-case values on this chip is a packet of its own.
- `texture_buffer_fills`, and `two_plane_copies`' filling cases, say "`fillTexture:` is Apple SPI".
  That is still true of the words and no longer the whole reason: nothing has moved them yet. The
  colour fills (`fillTexture:...:color:` and `...:color:pixelFormat:`) have no arm in `metal_work`
  at all, so a case built on one is carried outright.

## `probes/`

Where a carried answer came from a call record mode cannot make — Apple SPI, a private getter —
the Objective-C probe that measured it is committed here, with the command that builds it in its
header comment, so a carried measurement can be taken again. A probe that re-measures rows already
carried, as a control, says whether its new rows can be trusted.
