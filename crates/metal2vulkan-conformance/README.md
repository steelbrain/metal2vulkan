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

## `probes/`

Where a carried answer came from a call record mode cannot make — Apple SPI, a private getter —
the Objective-C probe that measured it is committed here, with the command that builds it in its
header comment, so a carried measurement can be taken again. A probe that re-measures rows already
carried, as a control, says whether its new rows can be trusted.

## More

- [The conformance suite](../../docs/CONFORMANCE.md): repeated runs, other Macs, the known-gaps
  ledger, replaying elsewhere and the two Metal oracles.
- [The case set](../../docs/CONFORMANCE-CASES.md): what each family of cases compares.
